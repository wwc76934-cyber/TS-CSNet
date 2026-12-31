"""TS-T11-02: Build Full-DEV Master Tables (PIT B0 Financials + F1/F2 Labels + A1/Returns) & Zero-Label Colab Bundle.

Reads outputs of `scripts/v3_t11_01_collect_full_dev_corpora.py` and produces:
  1. `data/text_t11/masters/t11_mda_master_dev.parquet` (ALL 2015-2021 dynamic CSI 500 Annual MD&A YoY pairs)
  2. `data/text_t11/masters/t11_ir_master_dev.parquet` (ALL 2015-2021 monthly-deduped SZSE IR nodes w/ PIT prior history)
  3. `data/text_t11/masters/t11_eq_master_dev.parquet` (ALL 2013-2021 dynamic CSI 500 Equity Incentive drafts)
  4. `data/text_t11/colab_upload_dev/t11_colab_full_dev_bundle.tar.gz` (STRICTLY DEV <= 2021-12-31, ZERO labels/returns, SHA-256!)
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v3_t10_03_build_pilot_packs_and_cases import (
    DEV_END,
    FORBIDDEN_COLAB_PREFIXES,
    _attach_market_a1_and_returns,
    _build_pit_financial_lookup,
    _extract_pit_fin_features_and_labels,
    _sha256,
    _write_jsonl_strict_dev,
)
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t08_fundamentals_dir,
    t10_data_dir,
    t11_colab_upload_dev_dir,
    t11_data_dir,
    t11_out_dir,
)


def main() -> None:
    corp_dir = t11_data_dir("corpus")
    mst_dir = t11_data_dir("masters")
    up_dir = t11_colab_upload_dev_dir()
    out_dir = t11_out_dir("collection")

    print("[TS-T11-02 1/5] Loading V2 panel, frozen A1 scores, PIT quarterly fundamentals & full IR index...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]
    fin_by_sec = _build_pit_financial_lookup(t08_fundamentals_dir("research") / "pit_quarterly_operators_2009_2026.parquet")
    ir_idx_df = pd.read_parquet(t10_data_dir("index") / "s1_cninfo_ir_relation_2013_2021.parquet")

    # ------------------------------------------------------------------
    # 1. Track 1: Full-DEV Annual MD&A YoY Pairs (100% SSE+SZSE, pub 2015-2021)
    # ------------------------------------------------------------------
    print("[TS-T11-02 2/5] Building Track 1 Full-DEV MD&A Master Table & Colab JSONL...", flush=True)
    mda_raw = []
    with (corp_dir / "t11_full_dev_mda_yoy_pairs.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                if str(o.get("pub_date", "")) <= DEV_END and len(str(o.get("novel_excerpt", ""))) >= 80:
                    mda_raw.append(o)
    mda_raw.sort(key=lambda x: (str(x["pub_date"]), str(x["pair_id"])))

    mda_rows = []
    mda_colab = []
    for rec in mda_raw:
        pid = str(rec["pair_id"])
        sec = str(rec["security_id"])
        pdate = str(rec["pub_date"])[:10]
        ry = int(rec["report_year"])
        fin_d = _extract_pit_fin_features_and_labels(sec, pdate, fin_by_sec, mode="MDA", report_year=ry)
        mda_rows.append({
            "pair_id": pid,
            "document_id": str(rec["curr_document_id"]),
            "prev_document_id": str(rec["prev_document_id"]),
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "exchange": str(rec["exchange"]),
            "report_year": ry,
            "pub_date": pdate,
            "published_at": str(rec["published_at"]),
            "pub_year": int(rec["pub_year"]),
            "prev_mda_tokens": int(rec["prev_mda_tokens"]),
            "curr_mda_tokens": int(rec["curr_mda_tokens"]),
            "curr_outlook_tokens": int(rec["curr_outlook_tokens"]),
            "jaccard_sim": float(rec["jaccard_sim"]),
            "novel_sent_ratio": float(rec["novel_sent_ratio"]),
            "deleted_sent_ratio": float(rec["deleted_sent_ratio"]),
            "top5_customer_status": str(rec["top5_customer_status"]),
            "novel_excerpt": str(rec["novel_excerpt"])[:1800],
            "deleted_excerpt": str(rec["deleted_excerpt"])[:700],
            "curr_outlook_text": str(rec["curr_outlook_text"])[:1000],
            **fin_d,
        })
        mda_colab.append({
            "pair_id": pid,
            "document_id": str(rec["curr_document_id"]),
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "exchange": str(rec["exchange"]),
            "report_year": ry,
            "pub_date": pdate,
            "jaccard_sim": round(float(rec["jaccard_sim"]), 4),
            "novel_sent_ratio": round(float(rec["novel_sent_ratio"]), 4),
            "novel_excerpt": str(rec["novel_excerpt"])[:1800],
            "deleted_excerpt": str(rec["deleted_excerpt"])[:700],
            "curr_outlook_text": str(rec["curr_outlook_text"])[:1000],
            "combined_diff_text": (str(rec["novel_excerpt"])[:1800] + "\n" + str(rec["curr_outlook_text"])[:1000]).strip(),
        })
    df_mda = _attach_market_a1_and_returns(pd.DataFrame(mda_rows), panel, scores_a1, ir_idx_df)
    df_mda.to_parquet(mst_dir / "t11_mda_master_dev.parquet", index=False)

    # ------------------------------------------------------------------
    # 2. Track 2: Full-DEV Monthly-Deduped SZSE IR PIT-History (2015-2021 eval; 2014 as PIT history anchor!)
    # ------------------------------------------------------------------
    print("[TS-T11-02 3/5] Building Track 2 Full-DEV Boilerplate-Stripped IR PIT-History Master & Colab JSONL...", flush=True)
    ir_all_ok = []
    with (corp_dir / "t11_full_dev_ir_parsed.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                if (
                    o.get("parse_status") == "PARSE_OK"
                    and int(o.get("token_length", 0)) >= 100
                    and len(str(o.get("clean_excerpt", ""))) >= 120
                    and str(o.get("pub_date", "")) <= DEV_END
                ):
                    ir_all_ok.append(o)
    ir_all_ok.sort(key=lambda x: (str(x["security_id"]), str(x["published_at"]), str(x["document_id"])))

    ir_by_sec: Dict[str, List[Dict[str, Any]]] = {}
    for rec in ir_all_ok:
        ir_by_sec.setdefault(str(rec["security_id"]), []).append(rec)

    ir_rows = []
    ir_colab = []
    for rec in ir_all_ok:
        # 2014 serves purely as PIT prior-history anchor; run full LLM inference on 2015-2021 dynamic CSI 500 events!
        if int(rec["pub_year"]) < 2015 or not bool(rec.get("in_dyn", True)):
            continue
        did = str(rec["document_id"])
        sec = str(rec["security_id"])
        pdate = str(rec["pub_date"])[:10]
        excerpt = str(rec["clean_excerpt"])[:2200]

        # Strictly PIT prior same-firm records (`prior.pub_date < cur.pub_date`, 15..450 days lookback!)
        priors = [
            p for p in ir_by_sec.get(sec, [])
            if str(p["pub_date"])[:10] < pdate
            and 10 <= (pd.Timestamp(pdate) - pd.Timestamp(str(p["pub_date"])[:10])).days <= 450
        ]
        priors_recent = priors[-2:]
        prior_blocks = []
        prior_ids = []
        for pr in priors_recent:
            prior_ids.append(str(pr["document_id"]))
            pr_ex = str(pr["clean_excerpt"])[:620]
            prior_blocks.append(f"[历史披露日 {str(pr['pub_date'])[:10]} | {pr.get('title','')}]\n{pr_ex}")
        prior_ctx = "\n---\n".join(prior_blocks)

        fin_d = _extract_pit_fin_features_and_labels(sec, pdate, fin_by_sec, mode="IR")
        ir_rows.append({
            "document_id": did,
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "sec_name": str(rec.get("sec_name", "")),
            "exchange": str(rec["exchange"]),
            "pub_date": pdate,
            "published_at": str(rec["published_at"]),
            "pub_year": int(rec["pub_year"]),
            "title": str(rec["title"]),
            "adjunct_type": str(rec.get("adjunct_type", "")),
            "parse_method": str(rec.get("parse_method", "")),
            "survey_date": str(rec.get("survey_date", "")),
            "survey_to_pub_lag_days": rec.get("survey_to_pub_lag_days", np.nan),
            "reception_way": str(rec.get("reception_way", "unknown")),
            "has_qa_structure": bool(rec.get("has_qa_structure", False)),
            "n_qa_turns": int(rec.get("n_qa_turns", 0)),
            "n_quant_mentions": int(rec.get("n_quant_mentions", 0)),
            "token_length": int(rec.get("token_length", 0)),
            "fwd_sentence_share": float(rec.get("fwd_sentence_share", 0.0)),
            "rule_pos_hits": int(rec.get("rule_pos_hits", 0)),
            "rule_neg_hits": int(rec.get("rule_neg_hits", 0)),
            "rule_net_score": float(rec.get("rule_net_sentiment", 0.0)),
            "boilerplate_hits": int(rec.get("n_boilerplate_hits", 0)),
            "n_prior_pit_ir": len(priors_recent),
            "has_pit_prior_ir": len(priors_recent) >= 1,
            "prior_doc_ids": ",".join(prior_ids),
            "text_excerpt": excerpt,
            **fin_d,
        })
        ir_colab.append({
            "document_id": did,
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "pub_date": pdate,
            "title": str(rec["title"]),
            "prior_context_text": prior_ctx,
            "text_excerpt": excerpt,
        })
    df_ir = _attach_market_a1_and_returns(pd.DataFrame(ir_rows), panel, scores_a1, ir_idx_df)
    df_ir.to_parquet(mst_dir / "t11_ir_master_dev.parquet", index=False)

    # ------------------------------------------------------------------
    # 3. Track 3: Open B5 Equity Incentive Drafts Master Table (0.00 CU!)
    # ------------------------------------------------------------------
    print("[TS-T11-02 4/5] Building Track 3 Open B5 Equity Incentive Master Table...", flush=True)
    df_eq_raw = pd.read_parquet(corp_dir / "t11_full_dev_equity_incentives.parquet")
    df_eq_ok = df_eq_raw[df_eq_raw["parse_status"] == "PARSE_OK"].copy()
    eq_fin_rows = [_extract_pit_fin_features_and_labels(str(r.security_id), str(r.pub_date)[:10], fin_by_sec, mode="IR") for r in df_eq_ok.itertuples(index=False)]
    df_eq = pd.concat([df_eq_ok.reset_index(drop=True), pd.DataFrame(eq_fin_rows)], axis=1)
    df_eq = _attach_market_a1_and_returns(df_eq, panel, scores_a1, ir_idx_df)
    df_eq.to_parquet(mst_dir / "t11_eq_master_dev.parquet", index=False)

    # ------------------------------------------------------------------
    # 4. Package Strictly DEV-Only Zero-Label Colab Bundle + SHA-256 Manifest
    # ------------------------------------------------------------------
    print("[TS-T11-02 5/5] Packaging strictly DEV-only SHA-256 Colab bundle...", flush=True)
    files_map = {
        "t11_full_dev_mda.jsonl": mda_colab,
        "t11_full_dev_ir_hist.jsonl": ir_colab,
    }
    sha_manifest: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "max_pub_date_enforced": DEV_END,
        "zero_future_labels_verified": True,
        "files": {},
    }
    for fn, recs in files_map.items():
        p_out = up_dir / fn
        _write_jsonl_strict_dev(p_out, recs)
        sha_manifest["files"][fn] = {"n_records": len(recs), "sha256": _sha256(p_out)}

    code_up = up_dir / "code"
    code_up.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "tscs_alpha" / "v3" / "text_sources" / "pilot_schemas.py", code_up / "pilot_schemas.py")
    shutil.copy2(ROOT / "colab" / "t10_gpu_runners" / "run_t10_vllm_pilot.py", code_up / "run_t10_vllm_pilot.py")
    shutil.copy2(ROOT / "colab" / "t10_gpu_runners" / "run_t10_embeddings.py", code_up / "run_t10_embeddings.py")
    (up_dir / "manifest_dev_sha256.json").write_text(json.dumps(sha_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    tar_path = up_dir / "t11_colab_full_dev_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in list(files_map.keys()) + ["manifest_dev_sha256.json"]:
            tf.add(up_dir / fn, arcname=f"data/{fn}")
        for cf in ("pilot_schemas.py", "run_t10_vllm_pilot.py", "run_t10_embeddings.py"):
            tf.add(code_up / cf, arcname=f"code/{cf}")

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track1_mda_master": {
            "n_total": int(len(df_mda)),
            "sh_n": int((df_mda["exchange"] == "SH").sum()),
            "sz_n": int((df_mda["exchange"] == "SZ").sum()),
            "wf_2016_2021_n": int((df_mda["pub_year"] >= 2016).sum()),
            "n_firms": int(df_mda["security_id"].nunique()),
            "n_with_f1_fin": int(df_mda["f1_sq_deduct_np_yoy_scaled"].notna().sum()),
            "n_with_a1": int(df_mda["b0_a1_score"].notna().sum()),
        },
        "track2_ir_master": {
            "n_total_2015_2021": int(len(df_ir)),
            "wf_2016_2021_n": int((df_ir["pub_year"] >= 2016).sum()),
            "n_with_pit_prior": int(df_ir["has_pit_prior_ir"].sum()),
            "n_firms": int(df_ir["security_id"].nunique()),
            "parse_methods": df_ir["parse_method"].value_counts().to_dict(),
            "n_with_f1_fin": int(df_ir["f1_sq_deduct_np_yoy_scaled"].notna().sum()),
            "n_with_a1": int(df_ir["b0_a1_score"].notna().sum()),
        },
        "track3_eq_master": {
            "n_total": int(len(df_eq)),
            "n_with_kpi": int((df_eq["n_kpi_growth_hurdles"] > 0).sum()) if "n_kpi_growth_hurdles" in df_eq.columns else 0,
        },
        "colab_bundle_path": str(tar_path),
        "colab_bundle_mb": round(tar_path.stat().st_size / 1024 / 1024, 2),
    }
    (out_dir / "t11_master_pack_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
