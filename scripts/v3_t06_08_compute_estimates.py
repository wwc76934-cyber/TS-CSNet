"""TS-T06-E2: compute / storage estimates from REAL sample statistics.

Measured inputs (no assumptions):
  * cninfo index sample (48 stocks, 2010-2025): documents per stock-year by category
  * parsed PDF sample: token counts per category (Qwen3 and bge-m3 tokenizers)
  * Eastmoney forecast change-reason texts 2012-2021 (full market): token distribution
Assumed inputs (clearly labelled, to be replaced by Colab measurements):
  * GPU throughput (FLOPs-based range) and Colab compute-unit rates

Usage:
  python -B scripts\\v3_t06_08_compute_estimates.py --pylib <pylib>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

TEXT = PROJECT_ROOT / "data" / "text"
OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "compute"
TD = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "text_data"

# ---- ASSUMPTIONS (replace with Colab measurements in TS-T07 step 1) ----
ASSUME = {
    "gpu": {
        # effective dense fp16 throughput actually reached by HF/vLLM prefill, TFLOPs (low, high)
        "T4": {"eff_tflops": (8.0, 20.0), "mem_gb": 16, "mem_bw_gbs": 320, "bf16": False},
        "L4": {"eff_tflops": (25.0, 60.0), "mem_gb": 24, "mem_bw_gbs": 300, "bf16": True},
        "A100_40G": {"eff_tflops": (80.0, 180.0), "mem_gb": 40, "mem_bw_gbs": 1555, "bf16": True},
    },
    # Colab compute units per GPU-hour, public anecdotal values, NOT verified in this account
    "cu_per_hour": {"T4": (1.8, 2.1), "L4": (4.5, 5.0), "A100_40G": (11.0, 15.0)},
    "flops_per_token_factor": 2.0,  # forward pass ~ 2 * params FLOPs per token
    "llm_output_tokens_per_doc": (150, 300),  # JSON extraction with evidence quotes
    "llm_decode_tokens_per_s_batched": {"T4": (300, 900), "L4": (600, 1500), "A100_40G": (2000, 5000)},
}
MODELS = {"Qwen3-Embedding-0.6B": 0.6e9, "Qwen3-Embedding-4B": 4.0e9, "bge-m3": 0.57e9, "Qwen3-4B-Instruct-2507": 4.0e9}


def pct(v):
    v = np.asarray(v, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90)),
            "p95": float(np.percentile(v, 95)), "max": float(v.max()), "sum": float(v.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pylib", default="")
    args = ap.parse_args()
    if args.pylib:
        sys.path.insert(0, args.pylib)
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    tq = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-Embedding-0.6B", "tokenizer.json"))
    res = {"assumptions": ASSUME}

    # 1. documents per stock-year (cninfo sample, category-level; 'all' subset gives totals)
    frames = [pd.read_json(p, lines=True, dtype=False) for p in (TEXT / "raw" / "cninfo" / "index").glob("*.jsonl") if p.stat().st_size > 0]
    idx = pd.concat(frames, ignore_index=True).drop_duplicates(["document_id", "source_category"])
    idx["year"] = idx.published_at.astype(str).str[:4]
    sample = pd.read_csv(TD / "c3_sample_stocks.csv")
    n_stock_years = {}
    for _, r in sample.iterrows():
        a, b = max(int(r["first"][:4]), 2010), min(int(r["last"][:4]), 2025)
        n_stock_years[r.code] = max(1, b - a + 1)
    per_sy = {}
    for cat, g in idx.groupby("source_category"):
        # docs during membership years only
        tot, sy = 0, 0
        for code, gg in g.groupby("security_id"):
            row = sample[sample.code == code]
            if row.empty:
                continue
            a, b = row["first"].iloc[0][:4], row["last"].iloc[0][:4]
            tot += int(((gg.year >= a) & (gg.year <= b)).sum())
            sy += n_stock_years[code]
        stocks_cov = g.security_id.nunique()
        per_sy[cat] = {"docs_in_membership_years": tot, "stock_years": sy, "docs_per_stock_year": tot / max(sy, 1),
                       "stocks_with_any": int(stocks_cov)}
    res["docs_per_stock_year"] = per_sy

    # 2. PDF token stats per category (measured)
    q = pd.read_csv(TD / "c3_pdf_quality.csv")
    q = q[q.parse_ok == True]
    tok_cat = {c: pct(g.tokens_qwen3.dropna()) for c, g in q.groupby("cat")}
    res["pdf_tokens_qwen3"] = tok_cat

    # 3. Eastmoney change-reason tokens (full market 2012-2021)
    em = pd.read_parquet(TEXT / "raw" / "eastmoney" / "newpredict_full_2012_2021.parquet")
    reasons = em.CHANGE_REASON_EXPLAIN.fillna("").astype(str)
    reasons = reasons[reasons.str.len() > 0]
    enc = tq.encode_batch(reasons.tolist())
    rtok = [len(e.ids) for e in enc]
    res["em_reason_tokens_qwen3"] = pct(rtok)
    res["em_rows_2012_2021_indicator004"] = int(len(em))

    # 4. corpus sizes for the TS-CSNet universe: ~500 members x 13 years (2013-2025)
    SY = 500 * 13
    corp = {}
    for cat in ["yjyg", "rcjy", "fxts", "bcgz", "cqdq", "tbclts", "ndbg"]:
        if cat not in per_sy or cat not in tok_cat:
            continue
        n_docs = per_sy[cat]["docs_per_stock_year"] * SY
        if cat == "ndbg":  # index includes summaries/English; ~1 full annual report per stock-year
            n_docs = 1.0 * SY
        corp[cat] = {"est_docs": n_docs, "tokens_mean": tok_cat[cat]["mean"], "est_tokens": n_docs * tok_cat[cat]["mean"]}
    # 日常经营 is a catch-all; measured title-filter share of business events (订单/中标/合同/扩产/
    # 收购/经营数据..., excluding guarantees, capital injections, meetings) = 7.4% on the sample
    if "rcjy" in corp:
        corp["rcjy_filtered"] = {"est_docs": corp["rcjy"]["est_docs"] * 0.074, "share_measured": 0.074,
                                 "tokens_mean": corp["rcjy"]["tokens_mean"],
                                 "est_tokens": corp["rcjy"]["est_tokens"] * 0.074}
    # MD&A only: ~12% of annual report tokens is an ASSUMPTION; measured section share comes in T07
    if "ndbg" in corp:
        corp["ndbg_mda_only"] = {"est_docs": corp["ndbg"]["est_docs"], "assumed_share": 0.12,
                                 "est_tokens": corp["ndbg"]["est_tokens"] * 0.12}
    # measured in E0: 7,017 forecast events of CSI 500 members over 2013-2021 (9 years) -> scale to 13 years
    e0 = json.loads((PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "experiments" / "e0_summary.json").read_text(encoding="utf-8"))
    corp["em_reasons_csi500"] = {"est_docs": e0["sample"]["events"] / 9.0 * 13.0,
                                 "tokens_mean": res["em_reason_tokens_qwen3"]["mean"]}
    corp["em_reasons_csi500"]["est_tokens"] = corp["em_reasons_csi500"]["est_docs"] * corp["em_reasons_csi500"]["tokens_mean"]
    res["corpus_estimates_csi500_2013_2025"] = corp

    # 5. GPU hours and CU
    def gpu_hours(tokens, params, gpu):
        lo, hi = ASSUME["gpu"][gpu]["eff_tflops"]
        flops = tokens * ASSUME["flops_per_token_factor"] * params
        return flops / (hi * 1e12) / 3600, flops / (lo * 1e12) / 3600

    plans = {
        "minimal": {"emb_model": "Qwen3-Embedding-0.6B", "emb_sets": ["yjyg", "em_reasons_csi500", "fxts"], "llm_sets": []},
        "recommended": {"emb_model": "Qwen3-Embedding-0.6B", "emb_sets": ["yjyg", "em_reasons_csi500", "fxts", "rcjy_filtered", "bcgz", "ndbg_mda_only"],
                        "llm_sets": ["yjyg", "em_reasons_csi500"], "control_emb": "bge-m3"},
        "extended": {"emb_model": "Qwen3-Embedding-4B", "emb_sets": ["yjyg", "em_reasons_csi500", "fxts", "rcjy_filtered", "bcgz", "ndbg_mda_only"],
                     "llm_sets": ["yjyg", "em_reasons_csi500", "fxts", "rcjy_filtered"], "control_emb": "bge-m3"},
    }
    out_plans = {}
    for pn, p in plans.items():
        rec = {"spec": p}
        emb_tokens = sum(corp[s]["est_tokens"] for s in p["emb_sets"] if s in corp)
        rec["embedding_input_tokens"] = emb_tokens
        llm_docs = sum(corp[s]["est_docs"] for s in p["llm_sets"] if s in corp)
        llm_in = sum(corp[s]["est_tokens"] for s in p["llm_sets"] if s in corp) + llm_docs * 400  # + prompt
        rec["llm_docs"] = llm_docs
        rec["llm_input_tokens"] = llm_in
        rec["llm_output_tokens"] = [llm_docs * x for x in ASSUME["llm_output_tokens_per_doc"]]
        for gpu in ["T4", "L4", "A100_40G"]:
            e_lo, e_hi = gpu_hours(emb_tokens, MODELS[p["emb_model"]], gpu)
            if "control_emb" in p:
                c_lo, c_hi = gpu_hours(emb_tokens, MODELS["bge-m3"], gpu)
                e_lo, e_hi = e_lo + c_lo, e_hi + c_hi
            l_lo, l_hi = (gpu_hours(llm_in, MODELS["Qwen3-4B-Instruct-2507"], gpu) if llm_docs else (0.0, 0.0))
            d_lo_r, d_hi_r = ASSUME["llm_decode_tokens_per_s_batched"][gpu]
            o_lo, o_hi = rec["llm_output_tokens"]
            dec_lo, dec_hi = (o_lo / d_hi_r / 3600, o_hi / d_lo_r / 3600) if llm_docs else (0.0, 0.0)
            h_lo, h_hi = e_lo + l_lo + dec_lo, e_hi + l_hi + dec_hi
            h_lo, h_hi = h_lo * 1.3, h_hi * 1.5  # overhead: setup, loading, retries, evaluation
            cu = ASSUME["cu_per_hour"][gpu]
            rec[gpu] = {"gpu_hours": [h_lo, h_hi], "cu": [h_lo * cu[0], h_hi * cu[1]]}
        # storage: fp16 vectors, chunks ~ tokens / 1500
        dims = 1024 if "0.6B" in p["emb_model"] else 2560
        chunks = emb_tokens / 1500.0
        rec["embedding_storage_gb_fp16"] = chunks * dims * 2 / 1e9 * (2 if "control_emb" in p else 1)
        out_plans[pn] = rec
    res["plans"] = out_plans
    (OUT / "e2_compute_estimates.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ["docs_per_stock_year", "em_reason_tokens_qwen3", "corpus_estimates_csi500_2013_2025"]}, ensure_ascii=False, indent=1, default=float))
    for pn, r in out_plans.items():
        print(pn, {g: r[g] for g in ["T4", "L4", "A100_40G"]}, "emb_tok", round(r["embedding_input_tokens"] / 1e6, 1), "M",
              "llm_docs", round(r["llm_docs"]), "storage_gb", round(r["embedding_storage_gb_fp16"], 2))


if __name__ == "__main__":
    main()
