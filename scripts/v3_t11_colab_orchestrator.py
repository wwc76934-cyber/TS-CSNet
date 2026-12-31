"""Zero-Loss Persistent-Kernel Delta-Sync Colab Orchestrator for TS-T11 Full-DEV Dual-Track GPU Production.

Features:
  * Delta-Sync Architecture: Uploads ONLY `done_ids.json` (~60 KB) on resume and downloads ONLY each
    ~320 KB slice delta (`delta_slice.jsonl`), completely eliminating Colab proxy >3 MB SSL EOF download failures!
  * Chunked upload AND chunked download (`<= 2.5 MB` parts) for large data bundles & embedding matrices!
  * Holds `vllm.LLM` in persistent remote IPython kernel global `_T11_LLM` (ZERO reload overhead across slices!).
  * Processes 200 MD&A / 160 IR docs per slice (~15-18 min, timeout 2700s), immediately appending to local Windows SSD!
  * Auto-recycles VM cleanly every 5.0 hours (and between Track 1 and Track 2) to NEVER hit Colab's 12h wall!
  * Auto-recovers from transient Colab disconnects (up to 5 retries) by re-provisioning & uploading `done_ids.json`!
  * Hard live CU floor guard (`MIN_BALANCE_CU = 20.0`) and guaranteed `colab stop --all` in `finally:`!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t11_colab_imported_dir, t11_colab_upload_dev_dir

SESSION = "t11run"
MIN_BALANCE_CU = 20.0  # Reserve >= 20.0 CU intact for future 2022-2025 TEXT_CONFIRM!
MAX_SESSION_SEC = 5.0 * 3600  # Cleanly recycle VM after 5h so we NEVER hit Colab's 12h wall!
EXEC_SLICE_TIMEOUT = 2700  # 45 min generous ceiling for ~16-18 min slices!


def _run(cmd: List[str], check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr="TIMEOUT")


def _run_live(cmd: List[str], timeout: int = 180) -> int:
    try:
        return subprocess.run(cmd, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        print(f"  [TIMEOUT {timeout}s] {' '.join(cmd)}", flush=True)
        return 124


def _get_balance(fallback: float = -1.0) -> Tuple[float, int]:
    for _ in range(3):
        r = _run(["colab", "usage"], check=False, timeout=60)
        m = re.search(r"Current balance:\s*([0-9\.]+)", r.stdout)
        m2 = re.search(r"Active assignments:\s*(\d+)", r.stdout)
        if m:
            return float(m.group(1)), int(m2.group(1)) if m2 else 0
        time.sleep(3)
    return fallback, 0


def _exec_code(session: str, code: str, timeout: int = 900) -> int:
    fd = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8")
    fd.write(code)
    fd.close()
    p = Path(fd.name)
    try:
        proc = subprocess.Popen(
            ["colab", "exec", "-s", session, "-f", str(p), "--timeout", str(timeout)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        timed_out = [False]

        def _kill_stuck():
            timed_out[0] = True
            try:
                proc.kill()
            except Exception:
                pass

        timer = threading.Timer(timeout + 180, _kill_stuck)
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdout is not None
            for ln in proc.stdout:
                print(ln, end="", flush=True)
            rc = proc.wait(timeout=60)
            return 124 if timed_out[0] else rc
        finally:
            timer.cancel()
    finally:
        try:
            p.unlink()
        except Exception:
            pass


def _chunk_upload(session: str, local_file: Path, remote_final: str, chunk_bytes: int = 2_800_000) -> None:
    """Upload arbitrary file reliably via <=2.8MB chunks and reassemble on Colab."""
    raw = local_file.read_bytes()
    if len(raw) <= chunk_bytes:
        for _ in range(4):
            if _run_live(["colab", "upload", "-s", session, str(local_file), remote_final], timeout=120) == 0:
                return
            time.sleep(3)
        raise RuntimeError(f"Upload failed: {local_file}")

    td = Path(tempfile.mkdtemp())
    part_names = []
    for i in range(0, len(raw), chunk_bytes):
        pn = f"{local_file.name}.p{i//chunk_bytes:02d}"
        lp = td / pn
        lp.write_bytes(raw[i : i + chunk_bytes])
        ok = False
        for _ in range(4):
            if _run_live(["colab", "upload", "-s", session, str(lp), f"/content/{pn}"], timeout=120) == 0:
                ok = True
                break
            time.sleep(3)
        if not ok:
            raise RuntimeError(f"Chunk upload failed: {pn}")
        part_names.append(pn)

    reasm_code = (
        f"from pathlib import Path\n"
        f"out = Path({remote_final!r}); out.parent.mkdir(parents=True, exist_ok=True)\n"
        f"with out.open('wb') as f:\n"
        f"    for pn in {part_names!r}:\n"
        f"        p = Path('/content') / pn; f.write(p.read_bytes()); p.unlink()\n"
        f"print('Reassembled', out, out.stat().st_size, flush=True)\n"
    )
    assert _exec_code(session, reasm_code, timeout=180) == 0


def _chunk_download(session: str, remote_path: str, local_final: Path, chunk_bytes: int = 2_200_000) -> None:
    """Download arbitrary remote file reliably via <=2.2MB chunks (zero SSL EOF on large tars!)."""
    split_code = f"""
import json
from pathlib import Path
p = Path({remote_path!r})
raw = p.read_bytes()
parts = []
cb = {chunk_bytes}
for i in range(0, len(raw), cb):
    pn = f'/content/_dl_part_{{i//cb:03d}}.bin'
    Path(pn).write_bytes(raw[i:i+cb])
    parts.append(pn)
Path('/content/_dl_manifest.json').write_text(json.dumps({{'size': len(raw), 'parts': parts}}))
print(f'Split {{p}} ({{len(raw)}} bytes) into {{len(parts)}} parts', flush=True)
"""
    assert _exec_code(session, split_code, timeout=180) == 0
    td = Path(tempfile.mkdtemp())
    man_loc = td / "_dl_manifest.json"
    ok_m = False
    for _ in range(4):
        if _run_live(["colab", "download", "-s", session, "/content/_dl_manifest.json", str(man_loc)], timeout=90) == 0 and man_loc.exists():
            ok_m = True
            break
        time.sleep(3)
    if not ok_m:
        raise RuntimeError(f"Failed downloading split manifest for {remote_path}")
    man = json.loads(man_loc.read_text(encoding="utf-8"))
    local_final.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = local_final.with_suffix(local_final.suffix + ".part")
    with tmp_out.open("wb") as fout:
        for idx, rp in enumerate(man["parts"]):
            lp = td / f"p{idx:03d}.bin"
            ok_p = False
            for _ in range(5):
                if _run_live(["colab", "download", "-s", session, rp, str(lp)], timeout=120) == 0 and lp.exists():
                    ok_p = True
                    break
                time.sleep(3)
            if not ok_p:
                raise RuntimeError(f"Failed downloading chunk {rp} of {remote_path}")
            fout.write(lp.read_bytes())
    assert tmp_out.stat().st_size == int(man["size"]), f"Size mismatch: {tmp_out.stat().st_size} vs {man['size']}"
    tmp_out.replace(local_final)
    _exec_code(session, "from pathlib import Path\nfor f in Path('/content').glob('_dl_*'): f.unlink()\n", timeout=60)


def _load_done_ids_and_valid(jsonl_path: Path, id_key: str) -> Tuple[Set[str], int]:
    if not jsonl_path.exists():
        return set(), 0
    seen: Dict[str, bool] = {}
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                o = json.loads(ln)
                seen[str(o[id_key])] = bool(o.get("json_valid", False))
            except Exception:
                pass
    return set(seen.keys()), sum(1 for v in seen.values() if v)


def _provision_gpu(prefer_l4: bool = False) -> Tuple[str, str, float]:
    _run(["colab", "stop", "--all"], check=False, timeout=60)
    time.sleep(2)
    gpu_order = ["L4", "T4"] if prefer_l4 else ["T4"]
    for att in range(3):
        for g in gpu_order:
            print(f"\n[ORCH] Provisioning Colab GPU session '{SESSION}' (trying {g}, att={att+1}/3)...", flush=True)
            rc = _run_live(["colab", "new", "-s", SESSION, "--gpu", g], timeout=180)
            if rc == 0:
                print(f"[ORCH] Provisioned {g} successfully!", flush=True)
                return SESSION, g, time.time()
            print(f"[ORCH] {g} unavailable (rc={rc}); retrying...", flush=True)
        time.sleep(10)
    raise RuntimeError("Failed to provision GPU Colab runtime!")


def _bootstrap_remote(session: str, up_dir: Path, track_file: str, done_ids: Set[str]) -> None:
    """Upload slim data bundle + tiny `done_ids.json` (~60 KB) for instant zero-loss resume!"""
    print(f"[ORCH] Packing & chunk-uploading slim DEV bundle ({track_file}, done_ids={len(done_ids)})...", flush=True)
    td = Path(tempfile.mkdtemp())
    tar_p = td / "t11_slim_bundle.tar.gz"
    done_p = td / "done_ids.json"
    done_p.write_text(json.dumps(sorted(done_ids)), encoding="utf-8")
    with tarfile.open(tar_p, "w:gz") as tf:
        tf.add(up_dir / track_file, arcname=f"data/{track_file}")
        tf.add(done_p, arcname="out/llm/done_ids.json")
        for cf in ("pilot_schemas.py", "run_t10_embeddings.py"):
            tf.add(up_dir / "code" / cf, arcname=f"code/{cf}")
    _chunk_upload(session, tar_p, "/content/t11_slim_bundle.tar.gz")

    setup_code = """
import tarfile, torch
from pathlib import Path
work = Path('/content/t11_work')
work.mkdir(parents=True, exist_ok=True)
(work / 'out' / 'llm').mkdir(parents=True, exist_ok=True)
(work / 'out' / 'embeddings').mkdir(parents=True, exist_ok=True)
with tarfile.open('/content/t11_slim_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall(work)
gname = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_GPU'
print(f'Unpacked T11 slim bundle OK! GPU={gname}', flush=True)
"""
    assert _exec_code(session, setup_code, timeout=180) == 0


def _run_embedding_if_missing(
    session: str, imp_dir: Path, mkey: str, remote_in: str, text_field: str, id_field: str
) -> None:
    loc_dir = imp_dir / "embeddings" / mkey
    if (loc_dir / "embeddings.npy").exists() and (loc_dir / "doc_ids.json").exists():
        print(f"  [EMB CACHE HIT] {mkey} already on local SSD!", flush=True)
        return
    print(f"\n[ORCH] Running BAAI/bge-m3 embedding: {mkey}...", flush=True)
    code = f"""
import subprocess, sys, tarfile
from pathlib import Path
cmd = [
    sys.executable, '-u', '/content/t11_work/code/run_t10_embeddings.py',
    '--model-id', 'BAAI/bge-m3', '--model-key', {mkey!r},
    '--input-jsonl', {remote_in!r}, '--text-field', {text_field!r}, '--id-field', {id_field!r},
    '--out-dir', '/content/t11_work/out/embeddings/{mkey}', '--pooling', 'cls', '--batch-size', '32'
]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for l in p.stdout: print(l, end='', flush=True)
assert p.wait() == 0
tar_p = Path('/content/{mkey}.tar.gz')
with tarfile.open(tar_p, 'w:gz') as tf:
    for f in Path('/content/t11_work/out/embeddings/{mkey}').glob('*'):
        tf.add(f, arcname=f.name)
print('Packed emb tar:', tar_p.stat().st_size, flush=True)
"""
    assert _exec_code(session, code, timeout=1500) == 0
    loc_dir.mkdir(parents=True, exist_ok=True)
    loc_tar = loc_dir / f"{mkey}.tar.gz"
    _chunk_download(session, f"/content/{mkey}.tar.gz", loc_tar)
    with tarfile.open(loc_tar, "r:gz") as tf:
        tf.extractall(loc_dir)
    loc_tar.unlink()
    print(f"  [EMB SAVED LOCALLY] {loc_dir}", flush=True)


def _install_vllm_and_init_persistent_engine(session: str, max_model_len: int, max_num_seqs: int) -> None:
    init_code = f"""
import gc, os, subprocess, sys, time
import torch
chk = subprocess.run([sys.executable, '-c', 'import vllm'], capture_output=True)
if chk.returncode != 0:
    print('Installing vLLM...', flush=True)
    p = subprocess.Popen([sys.executable, '-m', 'pip', 'install', '-q', 'vllm'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for l in p.stdout: print(l, end='', flush=True)
    assert p.wait() == 0

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from transformers import AutoTokenizer
from vllm import LLM

if '_T11_LLM' in globals() and globals().get('_T11_MAX_LEN') != {max_model_len}:
    del globals()['_T11_LLM']
    gc.collect()
    torch.cuda.empty_cache()

if '_T11_LLM' not in globals():
    t0 = time.time()
    _T11_TOK = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B-AWQ', trust_remote_code=True)
    _T11_LLM = LLM(
        model='Qwen/Qwen3-8B-AWQ',
        quantization='awq',
        dtype='half',
        trust_remote_code=True,
        max_model_len={max_model_len},
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        max_num_seqs={max_num_seqs},
    )
    _T11_MAX_LEN = {max_model_len}
    print(f'Persistent Qwen/Qwen3-8B-AWQ READY in {{time.time()-t0:.1f}}s (max_len={max_model_len}, max_seqs={max_num_seqs})!', flush=True)
else:
    print('Reusing already-loaded persistent _T11_LLM (0.0s reload)!', flush=True)
"""
    assert _exec_code(session, init_code, timeout=900) == 0


def _run_llm_track_full(
    up_dir: Path,
    imp_dir: Path,
    track_file: str,
    emb_key: str,
    emb_text_field: str,
    task: str,
    id_key: str,
    local_out: Path,
    total_n: int,
    slice_size: int,
    max_model_len: int,
    max_new_tokens: int,
    max_num_seqs: int,
    tag: str,
    prefer_l4: bool = False,
) -> None:
    """Self-contained zero-loss track runner using ~320KB delta-slice downloads & 5h VM auto-recycling!"""
    local_out.parent.mkdir(parents=True, exist_ok=True)
    done_ids, ok_n = _load_done_ids_and_valid(local_out, id_key)
    done_n = len(done_ids)
    emb_done = (imp_dir / "embeddings" / emb_key / "embeddings.npy").exists()
    if done_n >= total_n and emb_done:
        print(f"  [TRACK COMPLETE CACHE HIT] {tag}: {done_n}/{total_n} LLM + {emb_key} already saved on local SSD!", flush=True)
        return

    remote_in = f"/content/t11_work/data/{track_file}"
    remote_delta = f"/content/t11_work/out/llm/{tag}_delta.jsonl"
    track_t0 = time.time()
    bal_track_start, _ = _get_balance(fallback=40.0)
    last_bal = bal_track_start
    start_done = done_n
    consecutive_errors = 0
    gpu_kind = "UNKNOWN"
    sess_t0 = 0.0

    def _fresh_vm() -> Tuple[str, str, float]:
        s, g, ts = _provision_gpu(prefer_l4=prefer_l4)
        _bootstrap_remote(s, up_dir, track_file, done_ids)
        return s, g, ts

    try:
        session, gpu_kind, sess_t0 = _fresh_vm()
        _run_embedding_if_missing(session, imp_dir, emb_key, remote_in, emb_text_field, id_key)

        if done_n < total_n:
            eff_slice = slice_size * 2 if gpu_kind == "L4" else slice_size
            eff_seqs = min(48, max_num_seqs * 2) if gpu_kind == "L4" else max_num_seqs
            _install_vllm_and_init_persistent_engine(session, max_model_len=max_model_len, max_num_seqs=eff_seqs)

            while done_n < total_n:
                bal, _ = _get_balance(fallback=last_bal)
                last_bal = bal
                print(
                    f"\n[ORCH {tag} | {gpu_kind}] Progress={done_n}/{total_n} (valid={ok_n}) | "
                    f"Balance={bal:.2f} CU (Floor={MIN_BALANCE_CU:.2f} CU) | SessionAge={(time.time()-sess_t0)/60:.1f}m",
                    flush=True,
                )
                if bal <= MIN_BALANCE_CU:
                    raise RuntimeError(f"STOPPING: Colab balance {bal:.2f} CU hit safety floor {MIN_BALANCE_CU:.2f} CU!")

                # Auto-recycle VM cleanly at 5.0h so we NEVER hit Colab's 12h wall!
                if (time.time() - sess_t0) >= MAX_SESSION_SEC:
                    print(f"[ORCH {tag}] Recycling GPU session cleanly at {(time.time()-sess_t0)/3600:.2f}h...", flush=True)
                    session, gpu_kind, sess_t0 = _fresh_vm()
                    eff_slice = slice_size * 2 if gpu_kind == "L4" else slice_size
                    eff_seqs = min(48, max_num_seqs * 2) if gpu_kind == "L4" else max_num_seqs
                    _install_vllm_and_init_persistent_engine(session, max_model_len=max_model_len, max_num_seqs=eff_seqs)

                slice_code = f"""
import json, sys, time
from pathlib import Path
from vllm import SamplingParams

sys.path.insert(0, '/content/t11_work/code')
from pilot_schemas import SYSTEM_PROMPT_PILOT_B, SYSTEM_PROMPT_PILOT_C, quick_parse_json

in_p = Path({remote_in!r})
done_p = Path('/content/t11_work/out/llm/done_ids.json')
delta_p = Path({remote_delta!r})
delta_p.parent.mkdir(parents=True, exist_ok=True)
id_key = {id_key!r}
task = {task!r}

recs = [json.loads(l) for l in in_p.read_text(encoding='utf-8').splitlines() if l.strip()]
for o in recs:
    assert str(o.get('pub_date','')) <= '2021-12-31', 'DEV GOVERNANCE VIOLATION!'

done_ids = set(json.loads(done_p.read_text(encoding='utf-8'))) if done_p.exists() else set()
todo = [r for r in recs if str(r[id_key]) not in done_ids][:{eff_slice}]
print(f'  [SLICE {tag}] done={{len(done_ids)}}/{{len(recs)}} | running next {{len(todo)}} docs...', flush=True)
delta_p.write_text('', encoding='utf-8')
if todo:
    max_in = _T11_MAX_LEN - {max_new_tokens} - 64
    prompts = []
    for r in todo:
        if task == 'PILOT_C':
            sys_p = SYSTEM_PROMPT_PILOT_C
            usr_p = (
                f"年报报告期：{{r.get('report_year','')}}年度 | 披露日期：{{r.get('pub_date','')}}\\n"
                f"跨期文本Jaccard相似度：{{r.get('jaccard_sim','')}} | 新增句子占比：{{r.get('novel_sent_ratio','')}}\\n\\n"
                f"【相对上一年报 MD&A 的纯新增段落】：\\n{{str(r.get('novel_excerpt',''))[:1800]}}\\n\\n"
                f"【相对上一年报 MD&A 删除的段落】：\\n{{str(r.get('deleted_excerpt',''))[:700]}}\\n\\n"
                f"【本年度未来发展的展望摘录】：\\n{{str(r.get('curr_outlook_text',''))[:1000]}}"
            )
        else:
            sys_p = SYSTEM_PROMPT_PILOT_B
            prior_blk = str(r.get('prior_context_text','')).strip() or '（无历史同期可比调研记录）'
            usr_p = (
                f"当前公告披露日期：{{r.get('pub_date','')}}\\n"
                f"当前调研标题：{{r.get('title','')}}\\n\\n"
                f"【严格PIT历史早期调研摘录（披露早于当前）】：\\n{{prior_blk[:1350]}}\\n\\n"
                f"【当前最新调研记录正文摘录】：\\n{{str(r.get('text_excerpt',''))[:2150]}}"
            )
        msgs = [{{'role':'system','content':sys_p}}, {{'role':'user','content':usr_p}}]
        for sc in (1.0, 0.80, 0.65, 0.50, 0.35):
            mt = msgs if sc == 1.0 else [msgs[0], {{'role':'user','content':usr_p[:int(len(usr_p)*sc)]}}]
            try: ps = _T11_TOK.apply_chat_template(mt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError: ps = _T11_TOK.apply_chat_template(mt, tokenize=False, add_generation_prompt=True)
            if len(_T11_TOK.encode(ps, add_special_tokens=False)) <= max_in or sc == 0.35:
                prompts.append(ps); break

    sp = SamplingParams(temperature=0.0, max_tokens={max_new_tokens})
    t0 = time.time(); n_ok = 0; n_wr = 0; tot_tok = 0
    with delta_p.open('w', encoding='utf-8') as fout:
        for s0 in range(0, len(todo), 40):
            s1 = min(s0 + 40, len(todo))
            outs = _T11_LLM.generate(prompts[s0:s1], sp, use_tqdm=False)
            for rec, req in zip(todo[s0:s1], outs):
                comp = req.outputs[0]
                raw = comp.text.strip()
                nn = len(comp.token_ids); tot_tok += nn
                parsed = quick_parse_json(raw); ok = parsed is not None
                if ok: n_ok += 1
                row = {{
                    id_key: str(rec[id_key]), 'document_id': str(rec.get('document_id', rec[id_key])),
                    'task': task, 'model_id': 'Qwen/Qwen3-8B-AWQ', 'model_tag': {tag!r},
                    'quant': 'awq', 'n_new_tokens': nn, 'json_valid': ok, 'parsed': parsed, 'raw_output': raw,
                }}
                fout.write(json.dumps(row, ensure_ascii=False) + '\\n')
                done_ids.add(str(rec[id_key]))
                n_wr += 1
            fout.flush()
            el = time.time() - t0
            print(f'    [{tag}] slice {{n_wr}}/{{len(todo)}} (cum={{len(done_ids)}}/{{len(recs)}}) | ok={{n_ok}}/{{n_wr}} | {{tot_tok/max(el,1e-6):.1f}} tok/s | {{n_wr/max(el,1e-6):.3f}} docs/s | {{el:.0f}}s', flush=True)
    done_p.write_text(json.dumps(sorted(done_ids)), encoding='utf-8')
"""
                rc = _exec_code(session, slice_code, timeout=EXEC_SLICE_TIMEOUT)
                # Download tiny (~320 KB) delta slice file!
                tmp_delta = local_out.with_suffix(".delta.jsonl")
                tmp_delta.unlink(missing_ok=True)
                ok_dl = False
                for _ in range(5):
                    if _run_live(["colab", "download", "-s", session, remote_delta, str(tmp_delta)], timeout=90) == 0 and tmp_delta.exists():
                        ok_dl = True
                        break
                    time.sleep(3)

                if ok_dl and tmp_delta.stat().st_size > 0:
                    added_lines = []
                    for ln in tmp_delta.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            try:
                                o = json.loads(ln)
                                oid = str(o[id_key])
                                if oid not in done_ids:
                                    done_ids.add(oid)
                                    added_lines.append(json.dumps(o, ensure_ascii=False))
                            except Exception:
                                pass
                    if added_lines:
                        with local_out.open("a", encoding="utf-8") as fout:
                            fout.write("\n".join(added_lines) + "\n")
                    tmp_delta.unlink(missing_ok=True)
                    done_ids, ok_n = _load_done_ids_and_valid(local_out, id_key)
                    done_n = len(done_ids)
                    print(
                        f"  [DELTA SYNCED TO LOCAL SSD] +{len(added_lines)} docs -> {local_out.name}: "
                        f"{done_n}/{total_n} permanently saved (valid={ok_n}/{done_n} = {100*ok_n/max(done_n,1):.2f}%, "
                        f"{local_out.stat().st_size/1024/1024:.2f} MB)!",
                        flush=True,
                    )
                    if rc == 0:
                        consecutive_errors = 0
                        continue

                # If slice or download failed, cleanly auto-recover on a fresh VM!
                consecutive_errors += 1
                print(f"  [WARN {tag}] Slice rc={rc}, ok_dl={ok_dl} (attempt {consecutive_errors}/5). Re-provisioning fresh GPU...", flush=True)
                if consecutive_errors >= 5:
                    raise RuntimeError(f"Aborting {tag} after 5 consecutive failures; local SSD checkpoint safe at {done_n}/{total_n}!")
                time.sleep(15)
                session, gpu_kind, sess_t0 = _fresh_vm()
                eff_slice = slice_size * 2 if gpu_kind == "L4" else slice_size
                eff_seqs = min(48, max_num_seqs * 2) if gpu_kind == "L4" else max_num_seqs
                _install_vllm_and_init_persistent_engine(session, max_model_len=max_model_len, max_num_seqs=eff_seqs)
    finally:
        print(f"\n[ORCH {tag} CLEANUP] Stopping Colab GPU session cleanly...", flush=True)
        _run(["colab", "stop", "--all"], check=False)

    bal_track_end, _ = _get_balance(fallback=last_bal)
    elapsed = max(time.time() - track_t0, 1.0)
    added = max(done_n - start_done, 0)
    cu_used = round(max(bal_track_start - bal_track_end, 0.0), 3)
    man = {
        "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": "Qwen/Qwen3-8B-AWQ",
        "model_revision": "4da05a8edb55c6046cce958586c33b61da07bb79",
        "gpu_last_used": gpu_kind,
        "task": task,
        "input_file": track_file,
        "n_total_target": total_n,
        "n_processed": done_n,
        "n_json_valid": ok_n,
        "json_valid_rate": round(ok_n / max(done_n, 1), 4),
        "added_this_run": added,
        "elapsed_sec_this_run": round(elapsed, 1),
        "effective_docs_per_sec": round(added / elapsed, 4) if added > 0 else None,
        "cu_balance_start": round(bal_track_start, 2),
        "cu_balance_end": round(bal_track_end, 2),
        "cu_spent_this_run": cu_used,
    }
    local_out.with_suffix(".manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ORCH {tag} DONE] {json.dumps(man, ensure_ascii=False)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["all", "mda", "ir"], default="all")
    ap.add_argument("--slice-mda", type=int, default=200)
    ap.add_argument("--slice-ir", type=int, default=160)
    ap.add_argument("--try-l4", action="store_true", help="Try L4 before T4 (default skips L4 503 wait)")
    args = ap.parse_args()

    up_dir = t11_colab_upload_dev_dir()
    imp_dir = t11_colab_imported_dir()
    mda_file = "t11_full_dev_mda.jsonl"
    ir_file = "t11_full_dev_ir_hist_45d.jsonl"

    n_mda = sum(1 for l in (up_dir / mda_file).read_text(encoding="utf-8").splitlines() if l.strip())
    n_ir = sum(1 for l in (up_dir / ir_file).read_text(encoding="utf-8").splitlines() if l.strip())
    bal0, _ = _get_balance(fallback=40.0)
    print(
        f"[ORCH START] track={args.track} | MD&A={n_mda} | IR-45d={n_ir} | "
        f"StartBalance={bal0:.2f} CU | Floor={MIN_BALANCE_CU:.2f} CU",
        flush=True,
    )

    try:
        if args.track in ("all", "mda"):
            _run_llm_track_full(
                up_dir=up_dir, imp_dir=imp_dir,
                track_file=mda_file, emb_key="bge_m3_t11_mda", emb_text_field="combined_diff_text",
                task="PILOT_C", id_key="pair_id",
                local_out=imp_dir / "llm" / "t11_full_dev_mda_qwen3_8b.jsonl",
                total_n=n_mda, slice_size=args.slice_mda,
                max_model_len=3072, max_new_tokens=512, max_num_seqs=20,
                tag="t11_mda", prefer_l4=args.try_l4,
            )

        if args.track in ("all", "ir"):
            _run_llm_track_full(
                up_dir=up_dir, imp_dir=imp_dir,
                track_file=ir_file, emb_key="bge_m3_t11_ir", emb_text_field="text_excerpt",
                task="PILOT_B", id_key="document_id",
                local_out=imp_dir / "llm" / "t11_full_dev_ir_qwen3_8b.jsonl",
                total_n=n_ir, slice_size=args.slice_ir,
                max_model_len=3840, max_new_tokens=700, max_num_seqs=16,
                tag="t11_ir45d", prefer_l4=args.try_l4,
            )
    finally:
        _run(["colab", "stop", "--all"], check=False)
        bal_end, act_end = _get_balance(fallback=-1.0)
        print(
            f"\n[ORCH FINAL] Balance={bal_end:.2f} CU | Active={act_end} | TotalSessionSpend={bal0 - bal_end:.2f} CU",
            flush=True,
        )


if __name__ == "__main__":
    main()
