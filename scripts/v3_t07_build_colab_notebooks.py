"""Generate directly runnable, verified Colab Jupyter notebooks for TS-T07-G.

Creates:
  * colab/01_environment_and_benchmark.ipynb
  * colab/02_batch_embeddings.ipynb
  * colab/03_structured_event_extraction.ipynb

Each notebook is valid nbformat 4 JSON and designed so the user only needs to:
  1. Upload corpus folder to Google Drive (MyDrive/tscs_v3/corpus_t07/)
  2. Select GPU runtime (L4 preferred, T4 or A100 supported)
  3. Mount Drive and Run All cells in order.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = PROJECT_ROOT / "colab"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _notebook(cells: list) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def build_nb01() -> dict:
    cells = [
        _md("""
# TS-CSNet V3.0 (TS-T07-G) — Notebook 01: 硬件环境检测、指纹核验与小样本实测 Benchmark

**使用步骤（无需修改代码）：**
1. 将本地生成的 `data/text_t07/colab_upload/` 中的文件上传至 Google Drive：`MyDrive/tscs_v3/corpus_t07/`
2. 在 Colab 菜单栏选择 `代码执行程序 -> 更改运行时类型 -> GPU`（推荐 **L4**，其次 T4 / A100）
3. 点击 `全部运行 (Run all)`，本 Notebook 将自动完成：
   - GPU / 显存 / bf16 能力检测
   - 依赖版本锁定安装与仓库代码拉取
   - 语料 SHA-256 完整性校验
   - `Qwen3-Embedding-0.6B` 与 `BAAI/bge-m3` 真实吞吐量（docs/s、tokens/s）、峰值显存与最大安全 Batch Size 实测
   - 动态生成全量预计耗时与 CU 计算预算估算，并保存回 Google Drive
        """),
        _code("""
# Cell 1: Mount Google Drive & Configure Paths
from google.colab import drive
drive.mount('/content/drive')

import json, os, platform, subprocess, sys, time
from pathlib import Path

DRIVE_ROOT = Path('/content/drive/MyDrive/tscs_v3')
CORPUS_DIR = DRIVE_ROOT / 'corpus_t07'
OUT_BENCH = DRIVE_ROOT / 't07_benchmarks'
OUT_BENCH.mkdir(parents=True, exist_ok=True)

REPO_URL = 'https://github.com/wwc76934-cyber/TS-CSNet.git'
REPO_BRANCH = 'ts/v3-t07-baseline-and-text'
CODE_DIR = Path('/content/TS-CSNet')

print('Drive root:', DRIVE_ROOT)
print('Corpus exists:', CORPUS_DIR.exists())
if CORPUS_DIR.exists():
    for p in sorted(CORPUS_DIR.iterdir()):
        print(f'  {p.name:48s} {p.stat().st_size / 1e6:8.2f} MB')
        """),
        _code("""
# Cell 2: Automatic Hardware & GPU Capability Detection
import torch

gpu_info = {
    'python': sys.version.split()[0],
    'torch': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'gpu_name': None,
    'vram_gb': 0.0,
    'bf16_supported': False,
    'recommended_dtype': 'float32',
}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    gpu_info['gpu_name'] = props.name
    gpu_info['vram_gb'] = round(props.total_memory / (1024 ** 3), 2)
    gpu_info['bf16_supported'] = bool(torch.cuda.is_bf16_supported())
    gpu_info['recommended_dtype'] = 'bfloat16' if gpu_info['bf16_supported'] else 'float16'
    !nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else:
    print('WARNING: No GPU detected! Switch Runtime -> Change runtime type -> GPU before proceeding.')

print(json.dumps(gpu_info, indent=2))
        """),
        _code("""
# Cell 3: Clone Code Branch & Install Pinned Dependencies
if not CODE_DIR.exists():
    !git clone --depth 1 -b {REPO_BRANCH} {REPO_URL} {CODE_DIR}
else:
    !git -C {CODE_DIR} fetch origin {REPO_BRANCH} --depth 1 && git -C {CODE_DIR} checkout -f FETCH_HEAD

%cd /content/TS-CSNet
!pip install -q -r colab/requirements-v3-colab.txt
!git rev-parse HEAD
        """),
        _code("""
# Cell 4: Verify Uploaded Corpus Integrity (SHA-256)
import hashlib

sums_file = CORPUS_DIR / 'SHA256SUMS.txt'
assert sums_file.exists(), f'Missing {sums_file}. Please upload corpus_t07 contents to Drive first.'

verified = []
for line in sums_file.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    expected_sha, fname = line.strip().split(None, 1)
    fpath = CORPUS_DIR / fname.strip()
    assert fpath.exists(), f'Missing uploaded corpus file: {fpath}'
    actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f'SHA256 MISMATCH on {fname}: {actual_sha} != {expected_sha}'
    verified.append({'file': fname, 'sha256': actual_sha, 'size_mb': round(fpath.stat().st_size / 1e6, 2)})

print('ALL CORPUS FILES VERIFIED OK:')
print(json.dumps(verified, indent=2))
        """),
        _code("""
# Cell 5: Auto-Probe Max Safe Batch Size & Benchmark Qwen3-Embedding-0.6B + BAAI/bge-m3
sys.path.insert(0, str(CODE_DIR))
from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, read_jsonl, verify_output

# Load small benchmark slice (200 reasons + 40 PDFs if available)
reasons_path = CORPUS_DIR / 'corpus_em_reasons_2010_2025_csi500.jsonl'
pdfs_path = CORPUS_DIR / 'corpus_cninfo_pdfs_parsed.jsonl'
docs_bench = read_jsonl(reasons_path)[:200]
if pdfs_path.exists():
    docs_bench += read_jsonl(pdfs_path)[:40]
print(f'Benchmark sample size: {len(docs_bench)} docs')

BENCH_MODELS = [
    {
        'name': 'qwen3_emb_0.6b',
        'model_id': 'Qwen/Qwen3-Embedding-0.6B',
        'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        'pooling': 'last',
        'max_len': 2048,
        'init_batch': 32 if gpu_info['vram_gb'] >= 20 else 16,
    },
    {
        'name': 'bge_m3',
        'model_id': 'BAAI/bge-m3',
        'revision': '5617a9f61b028005a4858fdac845db406aefb181',
        'pooling': 'cls',
        'max_len': 2048,
        'init_batch': 32 if gpu_info['vram_gb'] >= 20 else 16,
    },
]

# Read full corpus totals for accurate runtime & CU budget projection
pack_manifest = json.loads((CORPUS_DIR / 'pack_manifest.json').read_text(encoding='utf-8')) if (CORPUS_DIR / 'pack_manifest.json').exists() else {}
total_reason_docs = pack_manifest.get('corpora', {}).get('corpus_em_reasons_2010_2025_csi500.jsonl', {}).get('n_docs', 15000)
total_pdf_docs = pack_manifest.get('corpora', {}).get('corpus_cninfo_pdfs_parsed.jsonl', {}).get('n_docs', 2000)

CU_RATES = {'T4': 1.95, 'L4': 4.75, 'A100': 13.0}
gpu_key = 'A100' if 'A100' in str(gpu_info['gpu_name']) else ('L4' if 'L4' in str(gpu_info['gpu_name']) else 'T4')
cu_per_hr = CU_RATES.get(gpu_key, 2.0)

bench_results = {'gpu_info': gpu_info, 'cu_rate_assumed_per_hr': cu_per_hr, 'models': {}}

for spec in BENCH_MODELS:
    print(f"\\n--- Benchmarking {spec['model_id']} (rev={spec['revision'][:8]}) ---")
    out_d = OUT_BENCH / f"bench_{spec['name']}"
    # Fresh benchmark folder to measure real compute
    if out_d.exists():
        import shutil
        shutil.rmtree(out_d)
    runner = EmbeddingRunner(
        model_id=spec['model_id'],
        revision=spec['revision'],
        out_dir=out_d,
        max_len=spec['max_len'],
        pooling=spec['pooling'],
        batch_size=spec['init_batch'],
        dtype=gpu_info['recommended_dtype'],
        shard_docs=100,
    )
    stats1 = runner.run(docs_bench)
    stats2 = runner.run(docs_bench)  # verify resume skip == 0 docs processed!
    ver = verify_output(out_d)
    assert stats2['docs'] == 0 and len(ver['bad_shards']) == 0, 'Resume/verify check failed!'

    # Project full runtime for reason + PDF corpora
    docs_per_s = stats1.get('docs_per_s', 1.0)
    full_docs_est = total_reason_docs + total_pdf_docs
    est_hours = (full_docs_est / max(docs_per_s, 0.1)) / 3600.0 * 1.25  # +25% safety margin
    est_cu = est_hours * cu_per_hr

    bench_results['models'][spec['name']] = {
        'model_id': spec['model_id'],
        'revision_resolved': runner.resolved_revision,
        'final_safe_batch_size': stats1['final_batch_size'],
        'peak_mem_gb': round(stats1.get('peak_mem_gb', 0.0), 3),
        'docs_per_s': round(docs_per_s, 2),
        'tokens_per_s': round(stats1.get('tokens_per_s', 0.0), 1),
        'resume_skipped_shards': stats2['skipped_shards'],
        'integrity_ok': len(ver['bad_shards']) == 0,
        'projected_full_docs': full_docs_est,
        'projected_full_hours': round(est_hours, 3),
        'projected_full_cu': round(est_cu, 2),
    }
    del runner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

report_path = OUT_BENCH / 'benchmark_summary.json'
report_path.write_text(json.dumps(bench_results, ensure_ascii=False, indent=2), encoding='utf-8')
print('\\n=== BENCHMARK COMPLETE -> Saved to Drive:', report_path, '===')
print(json.dumps(bench_results, indent=2))
        """),
    ]
    return _notebook(cells)


def build_nb02() -> dict:
    cells = [
        _md("""
# TS-CSNet V3.0 (TS-T07-G) — Notebook 02: 可复用金融文本 Embedding 批量生产（断点续传）

**核心特性：**
- **双模型产出**：
  1. 主模型：`Qwen/Qwen3-Embedding-0.6B`（rev `97b0c614...`，Apache-2.0，32k 上下文）
  2. 时间污染对照模型：`BAAI/bge-m3`（rev `5617a9f6...`，MIT，2024-01 权重）
- **多表征资产（TS-T07 G3）**：
  - 业绩预告变动原因全文（原始文本 + P4 匿名化对照文本）
  - 巨潮公告解析全文（分块保留 `char_start/char_end` 原文证据定位）
- **工程保障**：自动 OOM 降批恢复、按 500 篇原子分片写 Drive、`.done` SHA-256 校验、中断后重跑自动跳过已完成分片、输出完整性验证与回传清单。
        """),
        _code("""
# Cell 1: Mount Drive, Detect Hardware & Setup Code
from google.colab import drive
drive.mount('/content/drive')

import json, sys, time
from pathlib import Path
import torch

DRIVE_ROOT = Path('/content/drive/MyDrive/tscs_v3')
CORPUS_DIR = DRIVE_ROOT / 'corpus_t07'
EMB_OUT_ROOT = DRIVE_ROOT / 't07_embeddings'
EMB_OUT_ROOT.mkdir(parents=True, exist_ok=True)
CODE_DIR = Path('/content/TS-CSNet')

if not CODE_DIR.exists():
    !git clone --depth 1 -b ts/v3-t07-baseline-and-text https://github.com/wwc76934-cyber/TS-CSNet.git {CODE_DIR}
%cd /content/TS-CSNet
!pip install -q -r colab/requirements-v3-colab.txt
sys.path.insert(0, str(CODE_DIR))

assert torch.cuda.is_available(), 'GPU required for batch embeddings!'
props = torch.cuda.get_device_properties(0)
VRAM_GB = props.total_memory / (1024 ** 3)
DTYPE = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
INIT_BS = 64 if VRAM_GB >= 35 else (32 if VRAM_GB >= 20 else 16)
print(f'GPU: {props.name} ({VRAM_GB:.1f} GB), dtype={DTYPE}, init_batch={INIT_BS}')
        """),
        _code("""
# Cell 2: Configure Embedding Jobs (Toggle jobs if desired; all are safe & resumable)
JOBS = [
    # Priority 1: Eastmoney CSI 500 historical forecast change-reasons (2010-2025)
    {
        'job_id': 'em_reasons_2010_2025_qwen3_0.6b',
        'corpus_file': 'corpus_em_reasons_2010_2025_csi500.jsonl',
        'model_id': 'Qwen/Qwen3-Embedding-0.6B',
        'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        'pooling': 'last',
        'max_len': 1024,
        'shard_docs': 500,
    },
    {
        'job_id': 'em_reasons_2010_2025_bge_m3',
        'corpus_file': 'corpus_em_reasons_2010_2025_csi500.jsonl',
        'model_id': 'BAAI/bge-m3',
        'revision': '5617a9f61b028005a4858fdac845db406aefb181',
        'pooling': 'cls',
        'max_len': 1024,
        'shard_docs': 500,
    },
    # Priority 2: P4 Anonymized control (for memorization/identity leakage testing)
    {
        'job_id': 'em_reasons_2010_2025_anon_qwen3_0.6b',
        'corpus_file': 'corpus_em_reasons_2010_2025_anonymized.jsonl',
        'model_id': 'Qwen/Qwen3-Embedding-0.6B',
        'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        'pooling': 'last',
        'max_len': 1024,
        'shard_docs': 500,
    },
    # Priority 3: Parsed Cninfo PDF full texts (chunked with char offsets preserved)
    {
        'job_id': 'cninfo_pdfs_qwen3_0.6b',
        'corpus_file': 'corpus_cninfo_pdfs_parsed.jsonl',
        'model_id': 'Qwen/Qwen3-Embedding-0.6B',
        'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
        'pooling': 'last',
        'max_len': 2048,
        'shard_docs': 250,
    },
    {
        'job_id': 'cninfo_pdfs_bge_m3',
        'corpus_file': 'corpus_cninfo_pdfs_parsed.jsonl',
        'model_id': 'BAAI/bge-m3',
        'revision': '5617a9f61b028005a4858fdac845db406aefb181',
        'pooling': 'cls',
        'max_len': 2048,
        'shard_docs': 250,
    },
]
print(f'Configured {len(JOBS)} resumable embedding jobs.')
        """),
        _code("""
# Cell 3: Execute All Jobs with Resume, OOM Recovery, Progress & Verification
from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, read_jsonl, verify_output

all_summaries = {}
t_global = time.time()

for idx, job in enumerate(JOBS, 1):
    cpath = CORPUS_DIR / job['corpus_file']
    if not cpath.exists():
        print(f"[{idx}/{len(JOBS)}] SKIP {job['job_id']}: {cpath.name} not found.")
        continue
    docs = read_jsonl(cpath)
    out_dir = EMB_OUT_ROOT / job['job_id']
    print(f"\\n[{idx}/{len(JOBS)}] Running {job['job_id']} ({len(docs)} docs) -> {out_dir}")
    t0 = time.time()
    runner = EmbeddingRunner(
        model_id=job['model_id'],
        revision=job['revision'],
        out_dir=out_dir,
        max_len=job['max_len'],
        pooling=job['pooling'],
        batch_size=INIT_BS,
        dtype=DTYPE,
        shard_docs=job['shard_docs'],
    )
    stats = runner.run(docs)
    ver = verify_output(out_dir)
    elapsed = time.time() - t0
    all_summaries[job['job_id']] = {
        'corpus_file': job['corpus_file'],
        'n_docs': len(docs),
        'stats': stats,
        'integrity': ver,
        'elapsed_sec': round(elapsed, 1),
    }
    print(f"  DONE in {elapsed:.1f}s | shards={ver['shards']} bad={len(ver['bad_shards'])} | "
          f"docs/s={stats.get('docs_per_s', 0):.1f} tok/s={stats.get('tokens_per_s', 0):.0f}")
    assert len(ver['bad_shards']) == 0, f"Integrity check failed for {job['job_id']}!"
    del runner
    torch.cuda.empty_cache()

summary_path = EMB_OUT_ROOT / 'batch_embeddings_summary.json'
summary_path.write_text(json.dumps({
    'total_elapsed_sec': round(time.time() - t_global, 1),
    'gpu': props.name,
    'jobs': all_summaries,
}, ensure_ascii=False, indent=2), encoding='utf-8')
print('\\nALL EMBEDDING JOBS COMPLETE & VERIFIED! Summary:', summary_path)
print('Next step locally: download MyDrive/tscs_v3/t07_embeddings and run:')
print('  python -B scripts/v3_t07_09_pack_and_import_colab.py --mode import --src <downloaded_dir>')
        """),
    ]
    return _notebook(cells)


def build_nb03() -> dict:
    cells = [
        _md("""
# TS-CSNet V3.0 (TS-T07-G) — Notebook 03: 有证据约束的开源 LLM 结构化事件抽取与质量审计

**研究规范与安全门控（TS-T07 G4）：**
1. **严格独立于未来收益标签**：仅抽取客观披露事实（事件类型、经营驱动因素、一次性因素、现金流风险、原文逐字证据句）。
2. **先审计、后扩量**：首先在 `corpus_llm_audit_200.jsonl` 上运行小规模实测（含 50 条重复运行一致性、50 条 P4 匿名化对比、50 条反事实改写测试），自动输出：
   - JSON 有效率 & Schema 合规率
   - **原文逐字证据支持率**（逐字核验 LLM 引用的 `evidence_spans` 是否真实出现在原文中）
   - 重复运行一致性（Repeatability）
   - 反事实敏感性（主营增长改写为政府补助后，判断是否相应翻转）
   - 企业匿名化前后一致性
   - 推理延迟与 CU 成本估算
3. **默认仅运行小规模审计（约 1-2 CU）**；只有确认审计达标后，手动将 `RUN_FULL_EXTRACTION = True` 才扩大到全量抽取。
4. 明确声明：自动核验指标属于 `AUTO_VERIFIED_EVIDENCE_LEVEL`，不得替代独立人工金标准标注。
        """),
        _code("""
# Cell 1: Mount Drive, Hardware Check & Pinned Setup
from google.colab import drive
drive.mount('/content/drive')

import json, os, sys, time
from pathlib import Path
import torch

DRIVE_ROOT = Path('/content/drive/MyDrive/tscs_v3')
CORPUS_DIR = DRIVE_ROOT / 'corpus_t07'
LLM_OUT_DIR = DRIVE_ROOT / 't07_llm_extraction'
LLM_OUT_DIR.mkdir(parents=True, exist_ok=True)
CODE_DIR = Path('/content/TS-CSNet')

if not CODE_DIR.exists():
    !git clone --depth 1 -b ts/v3-t07-baseline-and-text https://github.com/wwc76934-cyber/TS-CSNet.git {CODE_DIR}
%cd /content/TS-CSNet
!pip install -q -r colab/requirements-v3-colab.txt
sys.path.insert(0, str(CODE_DIR))

assert torch.cuda.is_available(), 'GPU required for LLM structured extraction!'
props = torch.cuda.get_device_properties(0)
VRAM_GB = props.total_memory / (1024 ** 3)
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print(f'GPU: {props.name} ({VRAM_GB:.1f} GB), dtype={DTYPE}')

# Pinned model (Qwen3-4B-Instruct-2507, Apache-2.0)
MODEL_ID = 'Qwen/Qwen3-4B-Instruct-2507'
MODEL_REV = 'cdbee75f17c01a7cc42f958dc650907174af0554'
RUN_FULL_EXTRACTION = False  # Gate: keep False until audit passes!
        """),
        _code("""
# Cell 2: Load Revision-Pinned Open-Source LLM
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, padding_side='left')
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, revision=MODEL_REV, torch_dtype=DTYPE, device_map='auto'
).eval()
RESOLVED_REV = getattr(model.config, '_commit_hash', None) or MODEL_REV
print(f'Loaded {MODEL_ID} (rev={RESOLVED_REV[:10]}) in {time.time() - t0:.1f}s')
        """),
        _code("""
# Cell 3: Resumable Batched Extraction Helper with OOM Recovery
from tscs_alpha.v3.event_extraction.schema import (
    SYSTEM_PROMPT_ZH,
    build_extraction_prompt,
    validate_extraction_output,
)

def run_llm_extraction_batch(docs: list, out_jsonl: Path, batch_size: int = 8, max_new_tokens: int = 384):
    done_ids = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)['document_id'])
                except Exception:
                    pass
    todo = [d for d in docs if d['document_id'] not in done_ids]
    print(f'Target {out_jsonl.name}: total={len(docs)}, already_done={len(done_ids)}, todo={len(todo)}')
    if not todo:
        return {'skipped': len(done_ids), 'processed': 0, 'seconds': 0.0}

    t_start = time.time()
    i, bs, processed = 0, batch_size, 0
    while i < len(todo):
        chunk = todo[i : i + bs]
        prompts = []
        for d in chunk:
            msgs = [
                {'role': 'system', 'content': SYSTEM_PROMPT_ZH},
                {'role': 'user', 'content': build_extraction_prompt(d['document_id'], d['text'])},
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        try:
            enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=2560).to(model.device)
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # Deterministic greedy decoding for reproducibility!
                    pad_token_id=tok.pad_token_id,
                )
            in_len = enc['input_ids'].shape[1]
            with out_jsonl.open('a', encoding='utf-8') as f:
                for j, d in enumerate(chunk):
                    raw_out = tok.decode(gen[j][in_len:], skip_special_tokens=True)
                    val = validate_extraction_output(raw_out, d['text'], d['document_id'])
                    rec = {
                        'document_id': d['document_id'],
                        'model_id': MODEL_ID,
                        'revision': RESOLVED_REV,
                        'json_valid': val['json_valid'],
                        'schema_valid': val['schema_valid'],
                        'evidence_supported_rate': val['evidence_supported_rate'],
                        'errors': val['errors'],
                        'parsed': val['parsed'],
                        'raw_output': raw_out[:1200],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + '\\n')
            i += bs
            processed += len(chunk)
            if processed % 40 == 0 or i >= len(todo):
                dt = time.time() - t_start
                rate = processed / max(dt, 1e-6)
                eta = (len(todo) - processed) / max(rate, 1e-6)
                print(f'  progress {processed}/{len(todo)} ({rate:.2f} docs/s, ETA {eta/60:.1f} min)', flush=True)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() and bs > 1:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f'  CUDA OOM -> reducing batch_size to {bs}')
                continue
            raise
    dt = time.time() - t_start
    return {'skipped': len(done_ids), 'processed': processed, 'seconds': round(dt, 1), 'docs_per_s': round(processed / max(dt, 1e-6), 3)}
        """),
        _code("""
# Cell 4: Run Small-Scale Extraction Audit (Original + Anonymized + Counterfactual + Repeatability)
from tscs_alpha.v3.embeddings.runner import read_jsonl

audit_path = CORPUS_DIR / 'corpus_llm_audit_200.jsonl'
assert audit_path.exists(), f'Missing {audit_path}'
audit_docs = read_jsonl(audit_path)

orig_docs = [d for d in audit_docs if d.get('audit_role') == 'original']
anon_docs = [d for d in audit_docs if d.get('audit_role') == 'anonymized']
cf_docs   = [d for d in audit_docs if d.get('audit_role') == 'counterfactual']

bs_init = 8 if VRAM_GB >= 20 else 4
s_orig = run_llm_extraction_batch(orig_docs, LLM_OUT_DIR / 'audit_original.jsonl', batch_size=bs_init)
s_rep  = run_llm_extraction_batch(orig_docs[:50], LLM_OUT_DIR / 'audit_repeat50.jsonl', batch_size=bs_init)
s_anon = run_llm_extraction_batch(anon_docs, LLM_OUT_DIR / 'audit_anonymized.jsonl', batch_size=bs_init)
s_cf   = run_llm_extraction_batch(cf_docs, LLM_OUT_DIR / 'audit_counterfactual.jsonl', batch_size=bs_init)

# Compute automated quality audit metrics (clearly labeled AUTO_AUDIT, NOT human gold standard!)
def _load_map(p: Path):
    return {r['document_id']: r for r in read_jsonl(p)} if p.exists() else {}

m_orig = _load_map(LLM_OUT_DIR / 'audit_original.jsonl')
m_rep  = _load_map(LLM_OUT_DIR / 'audit_repeat50.jsonl')
m_anon = _load_map(LLM_OUT_DIR / 'audit_anonymized.jsonl')
m_cf   = _load_map(LLM_OUT_DIR / 'audit_counterfactual.jsonl')

vals = list(m_orig.values())
json_rate = sum(r['json_valid'] for r in vals) / max(len(vals), 1)
schema_rate = sum(r['schema_valid'] for r in vals) / max(len(vals), 1)
ev_rate = sum(r['evidence_supported_rate'] for r in vals) / max(len(vals), 1)

# Repeatability on 50 docs
rep_agree = [
    (m_orig[k]['parsed'] or {}).get('recurring_status') == (m_rep[k]['parsed'] or {}).get('recurring_status')
    for k in m_rep if k in m_orig
]
# Anonymization consistency (matching base_document_id)
anon_agree = []
for d in anon_docs:
    bid = d.get('base_document_id')
    if d['document_id'] in m_anon and bid in m_orig:
        anon_agree.append((m_orig[bid]['parsed'] or {}).get('recurring_status') == (m_anon[d['document_id']]['parsed'] or {}).get('recurring_status'))
# Counterfactual flip sensitivity
cf_flipped = []
for d in cf_docs:
    bid = d.get('base_document_id')
    if d['document_id'] in m_cf and bid in m_orig:
        cf_flipped.append((m_orig[bid]['parsed'] or {}).get('recurring_status') != (m_cf[d['document_id']]['parsed'] or {}).get('recurring_status'))

audit_summary = {
    'evidence_level': 'AUTO_VERIFIED_WITHOUT_HUMAN_GOLD_STANDARD',
    'model_id': MODEL_ID,
    'revision': RESOLVED_REV,
    'n_original_audited': len(vals),
    'json_valid_rate': round(json_rate, 4),
    'schema_valid_rate': round(schema_rate, 4),
    'verbatim_evidence_support_rate': round(ev_rate, 4),
    'repeatability_recurring_status_rate': round(sum(rep_agree) / max(len(rep_agree), 1), 4),
    'anonymization_consistency_rate': round(sum(anon_agree) / max(len(anon_agree), 1), 4),
    'counterfactual_flip_sensitivity_rate': round(sum(cf_flipped) / max(len(cf_flipped), 1), 4),
    'throughput_original': s_orig,
    'gate_pass': bool(json_rate >= 0.95 and ev_rate >= 0.85),
}
(LLM_OUT_DIR / 'audit_quality_report.json').write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit_summary, indent=2))
        """),
        _code("""
# Cell 5: Optional Full-Scale Extraction (Gated by RUN_FULL_EXTRACTION & Audit Pass)
if RUN_FULL_EXTRACTION and audit_summary['gate_pass']:
    full_docs = read_jsonl(CORPUS_DIR / 'corpus_em_reasons_2010_2025_csi500.jsonl')
    s_full = run_llm_extraction_batch(full_docs, LLM_OUT_DIR / 'full_em_reasons_2010_2025.jsonl', batch_size=bs_init)
    print('Full extraction completed:', s_full)
else:
    print('Full extraction skipped by safety gate. Review audit_quality_report.json first, then set RUN_FULL_EXTRACTION = True if approved.')
        """),
    ]
    return _notebook(cells)


def main() -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("01_environment_and_benchmark.ipynb", build_nb01()),
        ("02_batch_embeddings.ipynb", build_nb02()),
        ("03_structured_event_extraction.ipynb", build_nb03()),
    ]
    for fname, nb in specs:
        p = COLAB_DIR / fname
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        # Sanity parse check
        parsed = json.loads(p.read_text(encoding="utf-8"))
        assert parsed["nbformat"] == 4 and len(parsed["cells"]) >= 4
        print(f"Wrote valid notebook: {p} ({len(parsed['cells'])} cells)")


if __name__ == "__main__":
    main()
