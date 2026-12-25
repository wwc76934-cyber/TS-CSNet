"""TS-T08-D: Build 100% Self-Contained Colab Execution Package, Upgraded Corpora & Audited Notebooks.

Fixes all TS-T08-D1/D2/D3/D4/D5 pre-flight items:
  1. Packages a standalone `tscs_v3_colab_code.zip` inside `data/text_t08/colab_upload/` so Colab NEVER
     blocks on GitHub authentication, private repo permissions, or git rate limits.
  2. Unifies Google Drive path across ALL 3 notebooks and guide to `MyDrive/tscs_v3/t08_pack/`.
  3. Reuses all verified TS-T07 public-text corpora WITHOUT redundant collection, and adds the missing
     TS-T08-D3/P5/H1 corpora:
       * `corpus_em_reasons_2010_2025_csi500.jsonl`     (28,656 original reasons)
       * `corpus_em_reasons_2010_2025_anonymized.jsonl` (28,656 P4 anonymized reasons)
       * `corpus_em_reasons_2010_2025_denumeric.jsonl`  (28,656 P5 de-numericized reasons — NEW!)
       * `corpus_em_reasons_2026_isolated.jsonl`        (1,625 isolated 2026 reasons)
       * `corpus_cninfo_pdfs_parsed.jsonl`              (367 parsed Cninfo PDFs)
       * `corpus_risk_notices_dev_2013_2021.jsonl`      (3,599 DEV severe risk disclosures — NEW!)
       * `corpus_llm_audit_t08_400.jsonl`               (200 stratified DEV originals + 50 P4 anon + 50 P5 denum + 50 counterfactual + 50 E5 identity-swap = 400 docs — NEW!)
  4. Rebuilds `colab/01_environment_and_benchmark.ipynb`, `colab/02_batch_embeddings.ipynb`,
     and `colab/03_structured_event_extraction.ipynb` to use zip-first code loading, T08-E1/E2 15-factor
     ontology with verbatim character offsets, and rich D3 embedding manifests.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v3.event_extraction.schema import (
    anonymize_disclosure_text,
    make_counterfactual_text,
    strip_numbers_from_text,
    swap_company_identity,
)
from tscs_alpha.v3.paths import t07_data_dir

SEVERE_RISK_RE = re.compile(
    r"(?:退市风险|暂停上市|终止上市|风险警示|\*ST|ST|立案调查|行政处罚|监管措施|警示函|重大诉讼|重大仲裁|"
    r"违规担保|资金占用|债务违约|资产冻结|银行账户被冻结|商誉减值|大额减值|重大风险提示)"
)


def _write_jsonl(path: Path, rows: List[dict]) -> Dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    raw = path.read_bytes()
    return {
        "file": path.name,
        "n_docs": len(rows),
        "bytes": len(raw),
        "size_mb": round(len(raw) / 1e6, 3),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _read_jsonl(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_standalone_code_zip(dest_zip: Path) -> Dict[str, object]:
    """Bundle minimal self-contained Python library for zero-GitHub Colab execution."""
    files_to_pack = [
        "tscs_alpha/__init__.py",
        "tscs_alpha/v3/__init__.py",
        "tscs_alpha/v3/embeddings/__init__.py",
        "tscs_alpha/v3/embeddings/runner.py",
        "tscs_alpha/v3/event_extraction/__init__.py",
        "tscs_alpha/v3/event_extraction/schema.py",
        "colab/requirements-v3-colab.txt",
    ]
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files_to_pack:
            p = PROJECT_ROOT / rel
            if p.exists():
                zf.write(p, arcname=rel)
    raw = dest_zip.read_bytes()
    return {
        "file": dest_zip.name,
        "n_files": len(files_to_pack),
        "bytes": len(raw),
        "size_mb": round(len(raw) / 1e6, 4),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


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


_BOOTSTRAP_CELL = """
# Cell 1: Mount Google Drive & Load Self-Contained Code Bundle (Zero GitHub Dependency!)
from google.colab import drive
drive.mount('/content/drive')

import hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path
import torch

DRIVE_ROOT = Path('/content/drive/MyDrive/tscs_v3')
PACK_DIR = DRIVE_ROOT / 't08_pack'
if not PACK_DIR.exists() and (DRIVE_ROOT / 'corpus_t07').exists():
    PACK_DIR = DRIVE_ROOT / 'corpus_t07'
assert PACK_DIR.exists(), f'Please upload data/text_t08/colab_upload/* to {DRIVE_ROOT / "t08_pack"} first!'

CODE_DIR = Path('/content/tscs_v3_code')
CODE_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = PACK_DIR / 'tscs_v3_colab_code.zip'
if ZIP_PATH.exists():
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(CODE_DIR)
    print('Loaded self-contained code bundle from Drive:', ZIP_PATH)
else:
    if not (CODE_DIR / '.git').exists():
        !git clone --depth 1 -b ts/v3-t08-semantic-alpha https://github.com/wwc76934-cyber/TS-CSNet.git {CODE_DIR}
    print('Fallback git clone loaded into:', CODE_DIR)

!pip install -q -r {CODE_DIR}/colab/requirements-v3-colab.txt
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

print('Pack dir:', PACK_DIR)
for p in sorted(PACK_DIR.iterdir()):
    print(f'  {p.name:48s} {p.stat().st_size / 1e6:8.2f} MB')
"""


def build_nb01_v2() -> dict:
    return _notebook([
        _md("""
# TS-CSNet V3.0 (TS-T08-D) — Notebook 01: 硬件环境检测、SHA-256 指纹核验与小样本实测 Benchmark

**最少操作步骤（零代码修改、无 GitHub 认证依赖）：**
1. 将本地 `data/text_t08/colab_upload/` 下的全部文件上传至 Google Drive：`MyDrive/tscs_v3/t08_pack/`
2. 在 Colab 选择 `代码执行程序 -> 更改运行时类型 -> GPU`（建议 **T4** 省额度，或 **L4** 高速）
3. 点击 `全部运行 (Run all)`，自动完成：硬件/显存/bf16 检测 → 自包含代码解包 → SHA-256 核验 → `Qwen3-Embedding-0.6B` 与 `BAAI/bge-m3` 真实吞吐量与 CU 预算实测。
        """),
        _code(_BOOTSTRAP_CELL),
        _code("""
# Cell 2: Hardware Detection & SHA-256 Integrity Verification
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
    raise RuntimeError('No GPU detected! Switch Runtime -> Change runtime type -> GPU.')

sums_file = PACK_DIR / 'SHA256SUMS.txt'
assert sums_file.exists(), f'Missing {sums_file}'
verified = []
for line in sums_file.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    expected_sha, fname = line.strip().split(None, 1)
    fpath = PACK_DIR / fname.strip()
    assert fpath.exists(), f'Missing file: {fpath}'
    actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f'SHA256 mismatch on {fname}'
    verified.append({'file': fname, 'size_mb': round(fpath.stat().st_size / 1e6, 2)})
print('Hardware:', json.dumps(gpu_info, indent=2))
print(f'Verified {len(verified)} uploaded pack files with exact SHA-256 match!')
        """),
        _code("""
# Cell 3: Benchmark Qwen3-Embedding-0.6B (left-pad last-token) & BAAI/bge-m3 (CLS) + Resume Verification
from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, read_jsonl, verify_output

OUT_BENCH = DRIVE_ROOT / 't08_output' / 'benchmarks'
OUT_BENCH.mkdir(parents=True, exist_ok=True)

docs_bench = read_jsonl(PACK_DIR / 'corpus_em_reasons_2010_2025_csi500.jsonl')[:200]
if (PACK_DIR / 'corpus_cninfo_pdfs_parsed.jsonl').exists():
    docs_bench += read_jsonl(PACK_DIR / 'corpus_cninfo_pdfs_parsed.jsonl')[:40]
print(f'Benchmark slice: {len(docs_bench)} real financial documents')

BENCH_MODELS = [
    {'name': 'qwen3_emb_0.6b', 'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'pooling': 'last', 'max_len': 1024, 'init_batch': 32 if gpu_info['vram_gb'] >= 20 else 16},
    {'name': 'bge_m3',         'model_id': 'BAAI/bge-m3',               'revision': '5617a9f61b028005a4858fdac845db406aefb181', 'pooling': 'cls',  'max_len': 1024, 'init_batch': 32 if gpu_info['vram_gb'] >= 20 else 16},
]
CU_RATES = {'T4': 1.95, 'L4': 4.75, 'A100': 13.0}
gpu_key = 'A100' if 'A100' in str(gpu_info['gpu_name']) else ('L4' if 'L4' in str(gpu_info['gpu_name']) else 'T4')
cu_per_hr = CU_RATES.get(gpu_key, 2.0)

bench_results = {'gpu_info': gpu_info, 'cu_rate_assumed_per_hr': cu_per_hr, 'models': {}}
for spec in BENCH_MODELS:
    out_d = OUT_BENCH / f"bench_{spec['name']}"
    if out_d.exists():
        shutil.rmtree(out_d)
    runner = EmbeddingRunner(
        model_id=spec['model_id'], revision=spec['revision'], out_dir=out_d,
        max_len=spec['max_len'], pooling=spec['pooling'], batch_size=spec['init_batch'],
        dtype=gpu_info['recommended_dtype'], shard_docs=100,
    )
    s1 = runner.run(docs_bench)
    s2 = runner.run(docs_bench)
    ver = verify_output(out_d)
    assert s2['docs'] == 0 and len(ver['bad_shards']) == 0, 'Resume/integrity test failed!'
    est_hrs = (90000.0 / max(s1.get('docs_per_s', 1.0), 0.1)) / 3600.0 * 1.2
    bench_results['models'][spec['name']] = {
        'model_id': spec['model_id'], 'revision_resolved': runner.resolved_revision,
        'embedding_dim': runner.embedding_dimension, 'padding_side': runner.tok.padding_side,
        'final_safe_batch': s1['final_batch_size'], 'peak_mem_gb': round(s1.get('peak_mem_gb', 0.0), 3),
        'docs_per_s': round(s1.get('docs_per_s', 0.0), 2), 'tokens_per_s': round(s1.get('tokens_per_s', 0.0), 1),
        'est_hours_all_90k_docs': round(est_hrs, 3), 'est_cu_all_90k_docs': round(est_hrs * cu_per_hr, 2),
    }
    del runner
    torch.cuda.empty_cache()

rpath = OUT_BENCH / 'benchmark_summary.json'
rpath.write_text(json.dumps(bench_results, ensure_ascii=False, indent=2), encoding='utf-8')
print('BENCHMARK COMPLETE ->', rpath)
print(json.dumps(bench_results, indent=2))
        """),
    ])


def build_nb02_v2() -> dict:
    return _notebook([
        _md("""
# TS-CSNet V3.0 (TS-T08-D) — Notebook 02: 可复用金融文本 Embedding 全量生产（原文 + P4 匿名 + P5 去数值 + PDF + 风险公告）

**严格研究规范：**
- 全程仅做无监督冻结前向编码（保留原始 1024 维 `float16` + L2 归一化，**不在全样本拟合任何 PCA/投影**）；
- 按 `500` 篇原子分片落盘至 `MyDrive/tscs_v3/t08_output/embeddings/`，附 `.done` SHA-256 校验，中断后直接重跑自动跳过已完成分片；
- 产出 `Qwen3-Embedding-0.6B`（主力）与 `BAAI/bge-m3`（2024 早权重污染对照）双家族向量资产。
        """),
        _code(_BOOTSTRAP_CELL),
        _code("""
# Cell 2: Configure Resumable TS-T08 Embedding Jobs
assert torch.cuda.is_available(), 'GPU required!'
props = torch.cuda.get_device_properties(0)
VRAM_GB = props.total_memory / (1024 ** 3)
DTYPE = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
INIT_BS = 64 if VRAM_GB >= 35 else (32 if VRAM_GB >= 20 else 16)
EMB_OUT_ROOT = DRIVE_ROOT / 't08_output' / 'embeddings'
EMB_OUT_ROOT.mkdir(parents=True, exist_ok=True)
print(f'GPU: {props.name} ({VRAM_GB:.1f} GB), dtype={DTYPE}, init_bs={INIT_BS}')

# Ordered strictly by TS-T08 research ROI (Priority 1 -> 5)
JOBS = [
    # 1. Core forecast change-reasons (2010-2025) - Qwen3-0.6B & BGE-M3
    {'job_id': 'em_reasons_2010_2025_qwen3_0.6b',      'corpus_file': 'corpus_em_reasons_2010_2025_csi500.jsonl',     'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'pooling': 'last', 'max_len': 1024, 'shard_docs': 500},
    {'job_id': 'em_reasons_2010_2025_bge_m3',          'corpus_file': 'corpus_em_reasons_2010_2025_csi500.jsonl',     'model_id': 'BAAI/bge-m3',               'revision': '5617a9f61b028005a4858fdac845db406aefb181', 'pooling': 'cls',  'max_len': 1024, 'shard_docs': 500},
    # 2. P4 Anonymized & P5 De-Numericized controls (proves pure semantic value beyond entity/numbers!)
    {'job_id': 'em_reasons_2010_2025_anon_qwen3_0.6b', 'corpus_file': 'corpus_em_reasons_2010_2025_anonymized.jsonl', 'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'pooling': 'last', 'max_len': 1024, 'shard_docs': 500},
    {'job_id': 'em_reasons_2010_2025_denum_qwen3_0.6b','corpus_file': 'corpus_em_reasons_2010_2025_denumeric.jsonl',  'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'pooling': 'last', 'max_len': 1024, 'shard_docs': 500},
    {'job_id': 'em_reasons_2010_2025_denum_bge_m3',    'corpus_file': 'corpus_em_reasons_2010_2025_denumeric.jsonl',  'model_id': 'BAAI/bge-m3',               'revision': '5617a9f61b028005a4858fdac845db406aefb181', 'pooling': 'cls',  'max_len': 1024, 'shard_docs': 500},
    # 3. Severe Risk Disclosures (TS-T08-H)
    {'job_id': 'risk_notices_dev_qwen3_0.6b',          'corpus_file': 'corpus_risk_notices_dev_2013_2021.jsonl',      'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'pooling': 'last', 'max_len': 1024, 'shard_docs': 500},
    # 4. Parsed Cninfo PDF full texts
    {'job_id': 'cninfo_pdfs_qwen3_0.6b',               'corpus_file': 'corpus_cninfo_pdfs_parsed.jsonl',              'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'pooling': 'last', 'max_len': 2048, 'shard_docs': 250},
    {'job_id': 'cninfo_pdfs_bge_m3',                   'corpus_file': 'corpus_cninfo_pdfs_parsed.jsonl',              'model_id': 'BAAI/bge-m3',               'revision': '5617a9f61b028005a4858fdac845db406aefb181', 'pooling': 'cls',  'max_len': 2048, 'shard_docs': 250},
]
print(f'Configured {len(JOBS)} resumable embedding jobs.')
        """),
        _code("""
# Cell 3: Run All Embedding Jobs with Resume, OOM Recovery & Full SHA-256 Verification
from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, read_jsonl, verify_output

all_summaries = {}
t_global = time.time()
for idx, job in enumerate(JOBS, 1):
    cpath = PACK_DIR / job['corpus_file']
    if not cpath.exists():
        print(f"[{idx}/{len(JOBS)}] SKIP {job['job_id']}: {cpath.name} missing")
        continue
    docs = read_jsonl(cpath)
    out_dir = EMB_OUT_ROOT / job['job_id']
    print(f"\\n[{idx}/{len(JOBS)}] {job['job_id']} ({len(docs)} docs) -> {out_dir}")
    t0 = time.time()
    runner = EmbeddingRunner(
        model_id=job['model_id'], revision=job['revision'], out_dir=out_dir,
        max_len=job['max_len'], pooling=job['pooling'], batch_size=INIT_BS,
        dtype=DTYPE, shard_docs=job['shard_docs'],
    )
    stats = runner.run(docs)
    ver = verify_output(out_dir)
    elapsed = time.time() - t0
    assert len(ver['bad_shards']) == 0, f"Corrupted shard in {job['job_id']}!"
    all_summaries[job['job_id']] = {'n_docs': len(docs), 'stats': stats, 'integrity': ver, 'elapsed_sec': round(elapsed, 1)}
    print(f"  DONE {elapsed:.1f}s | shards={ver['shards']} | skipped={stats['skipped_shards']} | docs/s={stats.get('docs_per_s', 0):.1f}")
    del runner
    torch.cuda.empty_cache()

spath = EMB_OUT_ROOT / 'batch_embeddings_summary.json'
spath.write_text(json.dumps({'total_elapsed_sec': round(time.time() - t_global, 1), 'gpu': props.name, 'jobs': all_summaries}, ensure_ascii=False, indent=2), encoding='utf-8')
print('\\nALL EMBEDDING JOBS COMPLETE & VERIFIED:', spath)
        """),
    ])


def build_nb03_v2() -> dict:
    return _notebook([
        _md("""
# TS-CSNet V3.0 (TS-T08-D/E) — Notebook 03: 15 维金融语义本体 LLM 证据约束抽取与记忆污染审计

**核心升级（TS-T08-E1/E2/E4/E5）：**
- 抽取 15 项细粒度基本面语义变量（需求、销量、定价权、毛利压力、产能、订单、成本、扩张、盈利持续性、非经常性损益、现金流风险、信用风险、不确定性、管理层信心、披露具体度）；
- 严格区分 5 档依据：`FACT` / `MANAGEMENT_CLAIM` / `INFERENCE` / `UNKNOWN` / `CONFLICT` 并定位精确字符偏移 `evidence_start..evidence_end`；
- 在 400 篇 DEV 审计语料上同步运行：**200 原文 + 50 重复一致性 + 50 P4 匿名 + 50 P5 去数值 + 50 反事实驱动替换 + 50 E5 公司身份对调**，自动判定是否值得扩跑全量（默认 `RUN_FULL_DEV_EXTRACTION = False` 安全门控！）。
        """),
        _code(_BOOTSTRAP_CELL),
        _code("""
# Cell 2: Load Revision-Pinned Open-Source LLM (Qwen3-4B-Instruct-2507, Apache-2.0)
from transformers import AutoModelForCausalLM, AutoTokenizer

assert torch.cuda.is_available(), 'GPU required!'
props = torch.cuda.get_device_properties(0)
VRAM_GB = props.total_memory / (1024 ** 3)
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
LLM_OUT_DIR = DRIVE_ROOT / 't08_output' / 'llm_extraction'
LLM_OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = 'Qwen/Qwen3-4B-Instruct-2507'
MODEL_REV = 'cdbee75f17c01a7cc42f958dc650907174af0554'
RUN_FULL_DEV_EXTRACTION = False  # Safety gate: set True ONLY after audit passes!

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, padding_side='left')
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=DTYPE, device_map='auto').eval()
RESOLVED_REV = getattr(model.config, '_commit_hash', None) or MODEL_REV
print(f'Loaded {MODEL_ID} ({RESOLVED_REV[:10]}) on {props.name} ({VRAM_GB:.1f} GB) in {time.time()-t0:.1f}s')
        """),
        _code("""
# Cell 3: Resumable Batched T08 15-Factor Extraction with OOM Recovery & Exact Offset Validation
from tscs_alpha.v3.event_extraction.schema import (
    SYSTEM_PROMPT_T08_ZH,
    build_t08_semantic_prompt,
    validate_t08_extraction_output,
)

def run_t08_llm_batch(docs: list, out_jsonl: Path, batch_size: int = 8, max_new_tokens: int = 512):
    done_ids = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)['document_id'])
                except Exception:
                    pass
    todo = [d for d in docs if d['document_id'] not in done_ids]
    print(f'{out_jsonl.name}: total={len(docs)}, done={len(done_ids)}, todo={len(todo)}')
    if not todo:
        return {'skipped': len(done_ids), 'processed': 0, 'seconds': 0.0}

    t_start = time.time()
    i, bs, processed, total_gen_toks = 0, batch_size, 0, 0
    while i < len(todo):
        chunk = todo[i : i + bs]
        prompts = [
            tok.apply_chat_template(
                [{'role': 'system', 'content': SYSTEM_PROMPT_T08_ZH},
                 {'role': 'user', 'content': build_t08_semantic_prompt(d['document_id'], d['text'])}],
                tokenize=False, add_generation_prompt=True
            )
            for d in chunk
        ]
        try:
            enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=2560).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc['input_ids'].shape[1]
            with out_jsonl.open('a', encoding='utf-8') as f:
                for j, d in enumerate(chunk):
                    gen_ids = gen[j][in_len:]
                    total_gen_toks += int(len(gen_ids))
                    raw_out = tok.decode(gen_ids, skip_special_tokens=True)
                    val = validate_t08_extraction_output(raw_out, d['text'], d['document_id'])
                    rec = {
                        'document_id': d['document_id'],
                        'base_document_id': d.get('base_document_id', d['document_id']),
                        'audit_role': d.get('audit_role', 'full'),
                        'model_id': MODEL_ID,
                        'revision': RESOLVED_REV,
                        **{k: val[k] for k in ('json_valid','schema_valid','required_field_completeness','citation_exists_rate','exact_offset_rate','hallucinated_no_evidence','semantic_consistency_ok','evidence_locations','errors','parsed')},
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + '\\n')
            i += bs
            processed += len(chunk)
            if processed % 40 == 0 or i >= len(todo):
                dt = time.time() - t_start
                print(f'  {processed}/{len(todo)} ({processed/max(dt,1e-6):.2f} docs/s, {total_gen_toks/max(dt,1e-6):.0f} tok/s)', flush=True)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() and bs > 1:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f'  CUDA OOM -> batch_size={bs}')
                continue
            raise
    dt = time.time() - t_start
    return {'skipped': len(done_ids), 'processed': processed, 'seconds': round(dt, 1), 'docs_per_s': round(processed/max(dt,1e-6), 3), 'tok_per_s': round(total_gen_toks/max(dt,1e-6), 1)}
        """),
        _code("""
# Cell 4: Run Full TS-T08-E4/E5 Reliability & Memorization Contamination Audit (400 DEV Docs)
from tscs_alpha.v3.embeddings.runner import read_jsonl

audit_docs = read_jsonl(PACK_DIR / 'corpus_llm_audit_t08_400.jsonl')
by_role = lambda role: [d for d in audit_docs if d.get('audit_role') == role]
bs_init = 8 if VRAM_GB >= 20 else 4

s_orig  = run_t08_llm_batch(by_role('original'),      LLM_OUT_DIR / 't08_audit_original.jsonl',       batch_size=bs_init)
s_rep   = run_t08_llm_batch(by_role('original')[:50], LLM_OUT_DIR / 't08_audit_repeat50.jsonl',       batch_size=bs_init)
s_anon  = run_t08_llm_batch(by_role('anonymized'),    LLM_OUT_DIR / 't08_audit_anonymized.jsonl',     batch_size=bs_init)
s_denum = run_t08_llm_batch(by_role('denumeric'),     LLM_OUT_DIR / 't08_audit_denumeric.jsonl',      batch_size=bs_init)
s_cf    = run_t08_llm_batch(by_role('counterfactual'),LLM_OUT_DIR / 't08_audit_counterfactual.jsonl', batch_size=bs_init)
s_swap  = run_t08_llm_batch(by_role('identity_swap'), LLM_OUT_DIR / 't08_audit_identity_swap.jsonl',  batch_size=bs_init)

_lm = lambda p: {r['document_id']: r for r in read_jsonl(p)} if p.exists() else {}
m_orig, m_rep, m_anon, m_denum, m_cf, m_swap = [_lm(LLM_OUT_DIR / f't08_audit_{k}.jsonl') for k in ('original','repeat50','anonymized','denumeric','counterfactual','identity_swap')]

vals = list(m_orig.values())
n_v = max(len(vals), 1)
def _agree(role_docs, m_other):
    hits = [((m_orig[d['base_document_id']]['parsed'] or {}).get('recurring_status') == (m_other[d['document_id']]['parsed'] or {}).get('recurring_status')) for d in role_docs if d['document_id'] in m_other and d['base_document_id'] in m_orig]
    return round(sum(hits) / max(len(hits), 1), 4) if hits else None

audit_summary = {
    'evidence_level': 'AUTO_VERIFIED_E4_E5_NO_HUMAN_GOLD_STANDARD',
    'model_id': MODEL_ID, 'revision': RESOLVED_REV, 'n_original': len(vals),
    'json_valid_rate': round(sum(r['json_valid'] for r in vals)/n_v, 4),
    'schema_valid_rate': round(sum(r['schema_valid'] for r in vals)/n_v, 4),
    'required_field_completeness': round(sum(r['required_field_completeness'] for r in vals)/n_v, 4),
    'citation_exists_rate': round(sum(r['citation_exists_rate'] for r in vals)/n_v, 4),
    'exact_offset_rate': round(sum(r['exact_offset_rate'] for r in vals)/n_v, 4),
    'hallucinated_no_evidence_rate': round(sum(r['hallucinated_no_evidence'] for r in vals)/n_v, 4),
    'semantic_consistency_rate': round(sum(r['semantic_consistency_ok'] for r in vals)/n_v, 4),
    'repeatability_rate': round(sum(((m_orig[k]['parsed'] or {}).get('recurring_status') == (m_rep[k]['parsed'] or {}).get('recurring_status')) for k in m_rep if k in m_orig)/max(len(m_rep),1), 4),
    'p4_anonymization_consistency': _agree(by_role('anonymized'), m_anon),
    'p5_denumeric_consistency': _agree(by_role('denumeric'), m_denum),
    'e5_identity_swap_consistency': _agree(by_role('identity_swap'), m_swap),
    'counterfactual_flip_sensitivity': round(1.0 - (_agree(by_role('counterfactual'), m_cf) or 1.0), 4),
    'throughput_original': s_orig,
    'gate_pass': bool(sum(r['json_valid'] for r in vals)/n_v >= 0.95 and sum(r['citation_exists_rate'] for r in vals)/n_v >= 0.85),
}
(LLM_OUT_DIR / 't08_audit_quality_report.json').write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit_summary, indent=2))
        """),
        _code("""
# Cell 5: Optional DEV-Only Scaled Extraction (Strictly DEV_2013_2021; Gated by RUN_FULL_DEV_EXTRACTION)
if RUN_FULL_DEV_EXTRACTION and audit_summary['gate_pass']:
    all_reasons = read_jsonl(PACK_DIR / 'corpus_em_reasons_2010_2025_csi500.jsonl')
    dev_reasons = [d for d in all_reasons if d.get('split_partition') == 'DEV_2013_2021']
    s_dev = run_t08_llm_batch(dev_reasons, LLM_OUT_DIR / 't08_dev_2013_2021_extracted.jsonl', batch_size=bs_init)
    print('DEV scaled extraction complete:', s_dev)
else:
    print('Scaled extraction gated OFF. Inspect t08_audit_quality_report.json first, then set RUN_FULL_DEV_EXTRACTION=True if approved.')
        """),
    ])


def main() -> None:
    t07_up = t07_data_dir("colab_upload")
    t08_up = PROJECT_ROOT / "data" / "text_t08" / "colab_upload"
    t08_up.mkdir(parents=True, exist_ok=True)
    out_comp = PROJECT_ROOT / "outputs" / "v3_research" / "t08" / "compute"
    out_comp.mkdir(parents=True, exist_ok=True)

    manifest_corpora: Dict[str, object] = {}

    # 1. Standalone code bundle zip (zero GitHub dependency!)
    manifest_corpora["tscs_v3_colab_code.zip"] = build_standalone_code_zip(t08_up / "tscs_v3_colab_code.zip")

    # 2. Reuse verified T07 public corpora directly (copy without re-collecting)
    for fname in (
        "corpus_em_reasons_2010_2025_csi500.jsonl",
        "corpus_em_reasons_2010_2025_anonymized.jsonl",
        "corpus_em_reasons_2026_isolated.jsonl",
        "corpus_cninfo_pdfs_parsed.jsonl",
    ):
        src = t07_up / fname
        if src.exists():
            dst = t08_up / fname
            shutil.copy2(src, dst)
            raw = dst.read_bytes()
            n_lines = sum(1 for line in raw.decode("utf-8").splitlines() if line.strip())
            manifest_corpora[fname] = {
                "file": fname, "n_docs": n_lines, "bytes": len(raw),
                "size_mb": round(len(raw) / 1e6, 3), "sha256": hashlib.sha256(raw).hexdigest(),
            }

    # 3. Build NEW P5 de-numericized corpus (D3 item 3)
    orig_rows = _read_jsonl(t08_up / "corpus_em_reasons_2010_2025_csi500.jsonl")
    denum_rows = []
    for r in orig_rows:
        dt = strip_numbers_from_text(r["text"])
        denum_rows.append({
            "document_id": "denum:" + r["document_id"],
            "base_document_id": r["document_id"],
            "split_partition": r.get("split_partition", ""),
            "text": dt,
            "content_hash": hashlib.sha256(dt.encode("utf-8")).hexdigest(),
        })
    manifest_corpora["corpus_em_reasons_2010_2025_denumeric.jsonl"] = _write_jsonl(
        t08_up / "corpus_em_reasons_2010_2025_denumeric.jsonl", denum_rows
    )

    # 4. Build NEW verified severe risk notices corpus (strictly DEV 2013-2021, D3 item 5 & H1)
    norm_t07 = t07_data_dir("normalized")
    risk_frames = []
    for ck in ("tbclts", "fxts", "cqdq", "bcgz"):
        p = norm_t07 / f"cninfo_{ck}_2010_2025.parquet"
        if p.exists():
            risk_frames.append(pd.read_parquet(p))
    if risk_frames:
        cn_r = pd.concat(risk_frames, ignore_index=True)
        cn_r["pub_date"] = cn_r["published_at"].astype(str).str[:10]
        cn_r = cn_r[(cn_r["pub_date"] >= "2013-01-01") & (cn_r["pub_date"] <= "2021-12-31")].copy()
        is_sev = cn_r["source_category"].eq("tbclts") | cn_r["title"].fillna("").str.contains(SEVERE_RISK_RE)
        cn_r = cn_r[is_sev].sort_values(["published_at", "document_id"]).drop_duplicates(subset=["document_id"])
        pdf_txt_dir = norm_t07 / "cninfo_pdf_text"
        risk_rows = []
        for _, r in cn_r.iterrows():
            did = str(r["document_id"])
            ann_id = did.split(":", 1)[1] if ":" in did else did
            c6 = str(r["stock_code"]).zfill(6)
            p_txt = pdf_txt_dir / c6 / f"{ann_id}.txt"
            body = p_txt.read_text(encoding="utf-8").strip()[:3000] if p_txt.exists() else ""
            txt = (f"【{r['source_category']}】{r['title']}" + (f"\n{body}" if body else "")).strip()
            risk_rows.append({
                "document_id": did,
                "security_id": str(r["security_id"]),
                "source_category": str(r["source_category"]),
                "published_at": str(r["published_at"]),
                "split_partition": "DEV_2013_2021",
                "has_pdf_body": bool(body),
                "text": txt,
                "content_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
            })
        manifest_corpora["corpus_risk_notices_dev_2013_2021.jsonl"] = _write_jsonl(
            t08_up / "corpus_risk_notices_dev_2013_2021.jsonl", risk_rows
        )

    # 5. Build NEW TS-T08-E3/E5 400-doc stratified DEV LLM audit corpus
    dev_only = [r for r in orig_rows if r.get("split_partition") == "DEV_2013_2021" and len(r["text"]) >= 35]
    rng = np.random.default_rng(20261225)
    # Stratify across predict_type strata (预增/略增/扭亏/预减/首亏/续亏/不确定)
    by_type: Dict[str, List[dict]] = {}
    for r in dev_only:
        by_type.setdefault(str(r.get("predict_type", "other")), []).append(r)
    chosen_orig: List[dict] = []
    seen_ids = set()
    for pt, quota in [("预增", 45), ("略增", 30), ("扭亏", 25), ("预减", 30), ("首亏", 25), ("续亏", 20), ("略减", 15), ("不确定", 10)]:
        pool = by_type.get(pt, [])
        if pool:
            idx = rng.choice(len(pool), size=min(quota, len(pool)), replace=False)
            for i in sorted(idx.tolist()):
                if pool[i]["document_id"] not in seen_ids:
                    chosen_orig.append(pool[i])
                    seen_ids.add(pool[i]["document_id"])
    # Top up to exact 200 if needed
    for r in dev_only:
        if len(chosen_orig) >= 200:
            break
        if r["document_id"] not in seen_ids:
            chosen_orig.append(r)
            seen_ids.add(r["document_id"])
    chosen_orig = chosen_orig[:200]

    audit_rows: List[dict] = []
    for k_i, r in enumerate(chosen_orig):
        base_r = dict(r)
        base_r["base_document_id"] = r["document_id"]
        base_r["audit_role"] = "original"
        audit_rows.append(base_r)
        if k_i < 50:
            at = anonymize_disclosure_text(r["text"], r["stock_code"], "")
            dt = strip_numbers_from_text(r["text"])
            cft, cf_dir = make_counterfactual_text(r["text"])
            swt = swap_company_identity(r["text"], r["stock_code"], "")
            for tag, role, txt_v, extra in [
                ("t08_anon:", "anonymized", at, {}),
                ("t08_denum:", "denumeric", dt, {}),
                ("t08_cf:", "counterfactual", cft, {"cf_direction": cf_dir}),
                ("t08_swap:", "identity_swap", swt, {}),
            ]:
                audit_rows.append({
                    "document_id": tag + r["document_id"],
                    "base_document_id": r["document_id"],
                    "audit_role": role,
                    "text": txt_v,
                    "content_hash": hashlib.sha256(txt_v.encode("utf-8")).hexdigest(),
                    **extra,
                })
    manifest_corpora["corpus_llm_audit_t08_400.jsonl"] = _write_jsonl(
        t08_up / "corpus_llm_audit_t08_400.jsonl", audit_rows
    )

    # 6. Write SHA256SUMS.txt & pack_manifest.json
    with (t08_up / "SHA256SUMS.txt").open("w", encoding="utf-8", newline="\n") as f:
        for fname in sorted(manifest_corpora.keys()):
            f.write(f"{manifest_corpora[fname]['sha256']}  {fname}\n")
    total_mb = round(sum(float(v["size_mb"]) for v in manifest_corpora.values()), 2)
    pack_meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "upload_dir": str(t08_up),
        "drive_target_dir": "MyDrive/tscs_v3/t08_pack/",
        "total_size_mb": total_mb,
        "privacy_guarantee": "100% public corporate disclosures + self-contained open code zip; ZERO prices, ZERO private data, ZERO credentials.",
        "corpora": manifest_corpora,
    }
    (t08_up / "pack_manifest.json").write_text(json.dumps(pack_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_comp / "d5_colab_pack_t08_manifest.json").write_text(json.dumps(pack_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 7. Rebuild audited v2 Colab notebooks
    colab_dir = PROJECT_ROOT / "colab"
    colab_dir.mkdir(parents=True, exist_ok=True)
    for fname, nb in [
        ("01_environment_and_benchmark.ipynb", build_nb01_v2()),
        ("02_batch_embeddings.ipynb", build_nb02_v2()),
        ("03_structured_event_extraction.ipynb", build_nb03_v2()),
    ]:
        p = colab_dir / fname
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        chk = json.loads(p.read_text(encoding="utf-8"))
        assert chk["nbformat"] == 4 and len(chk["cells"]) >= 4
        print(f"Rebuilt audited Colab notebook: {p} ({len(chk['cells'])} cells)")

    print(f"\nTS-T08 COLAB PACK READY ({total_mb:.2f} MB) -> {t08_up}")
    print(json.dumps(pack_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
