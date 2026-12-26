"""Colab Round-B & Round-C GPU Runner: Controlled Multi-Model 20-Var Risk LLM Extraction & Contamination Audit.

Supports:
  - `Qwen/Qwen3-4B-Instruct-2507` (fp16 baseline & optional nf4 quant fidelity check!)
  - `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 with fp16 compute on T4!)
  - `Qwen/Qwen3-8B` (4-bit NF4 with fp16 compute, `enable_thinking=False`!)
  - Any HF CausalLM via `--model-id` and `--quant fp16|nf4`!

Features:
  - Strictly enforces DEV-only partition (`pub_date <= 2021-12-31` or `"XXXX-XX-XX"` for T3 time-anon).
  - Length-sorted batched generation with left-padding -> ~3-5x higher throughput on T4!
  - Atomic checkpointing every batch (`--resume` skips already-completed IDs cleanly!).
  - Records exact `model_revision`, `quant_mode`, `peak_vram_gb`, `tokens_per_sec`, `docs_per_sec`,
    `est_cu_per_1000_docs` (at T4 1.32 CU/hr), and `json_valid_rate`!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEV_END = "2021-12-31"

SYSTEM_PROMPT_T09_RISK_20VAR = (
    "你是严谨的A股金融风险信息抽取分析师。请仅根据提供的【当前公告】与【历史PIT公告背景】（如有），"
    "抽取客观可核验的20项风险事实并输出严格合法的单个JSON对象，不得输出任何额外说明或Markdown标记。\n"
    "严格纪律：\n"
    "1. 严禁预测未来股价、涨跌幅或买卖建议。\n"
    "2. 严格区分 disclosure_stage：\n"
    "   - 若为股票交易异常波动、例行定期提示且无实质负面新事件 -> ROUTINE_NOTICE（is_boilerplate=true）；\n"
    "   - 若为更正/补充公告 -> CORRECTION；\n"
    "   - 若涉及结案、终审判决生效、收到正式处罚决定、全部清偿或撤诉 -> RESOLUTION；\n"
    "   - 若涉及解除冻结/质押、和解、胜诉、撤销警示、展期 -> MITIGATION；\n"
    "   - 若在既有事件基础上出现金额扩大、新增违约/冻结、升级立案/处罚/*ST/败诉 -> ESCALATION；\n"
    "   - 若标题含“进展/续/第X次”或历史背景已有同案/同类披露但无明显升级缓解 -> FOLLOW_UP；\n"
    "   - 仅当确属首次暴露的新实质风险事件且无历史同案披露时 -> FIRST_DISCLOSURE；\n"
    "   - 无足够依据判断时必须输出 UNKNOWN（严禁默认填 FIRST_DISCLOSURE！）。\n"
    "3. 严格区分原告/被告及风险主体（上市公司本体 vs 控股股东/实控人 vs 客户/交易对手），"
    "严禁把涉案/担保金额直接当作已确认损失。\n"
    "4. evidence_quotes 必须直接逐字复制当前公告中的1至3句关键原文子串（每句12-80字），不可改写。\n"
    "5. 信息缺失或无法判断时，相应字段必须填 UNKNOWN 或 NOT_APPLICABLE。"
)

USER_PROMPT_TEMPLATE_T09 = """【公告日期】{pub_date}
【公告标题】{title}
【历史PIT公告背景（模式: {history_mode}）】
{history_block}
【当前公告正文】
{body_excerpt}

请严格按以下20个字段输出单个JSON对象：
{{
  "event_type": "delisting_or_st|regulatory_investigation|regulatory_penalty_inquiry|debt_default_guarantee|controller_pledge_risk|major_litigation_arbitration|impairment_loss_shock|accounting_correction|clarification_negative|routine_abnormal_trading|other_risk|UNKNOWN",
  "risk_subject": "具体风险主体名称或角色（如上市公司本体/某子公司/控股股东/交易对手；并注明原告或被告如适用）",
  "subject_relationship": "listed_company|subsidiary|controlling_shareholder|actual_controller|director_officer|guarantor_counterparty|multiple|UNKNOWN",
  "event_certainty": "confirmed|highly_likely|contingent_investigation|rumor_denied|UNKNOWN",
  "severity_level": "critical|high|medium|low|routine_boilerplate|UNKNOWN",
  "disclosure_stage": "FIRST_DISCLOSURE|FOLLOW_UP|ESCALATION|MITIGATION|RESOLUTION|ROUTINE_NOTICE|CORRECTION|UNKNOWN",
  "escalation_or_mitigation": "escalation|mitigation|unchanged_followup|new_event|resolution_adverse|resolution_favorable|not_applicable|UNKNOWN",
  "involved_amount": {{"stated": true/false, "value_num": 数字或null, "unit": "yuan|wan_yuan|yi_yuan|null", "bound_type": "exact|lower_bound|upper_bound|range_mid|cumulative|UNKNOWN", "raw_text": "原文金额表述或null"}},
  "currency": "CNY|USD|HKD|EUR|OTHER|NOT_APPLICABLE|UNKNOWN",
  "amount_type": "litigation_claim|confirmed_loss_or_penalty|debt_default_overdue|frozen_assets_or_account|guarantee_exposure|impairment_provision|pledged_shares_value|NOT_APPLICABLE|UNKNOWN",
  "potential_financial_loss": "severe|moderate|minor|none_or_covered|unquantifiable|UNKNOWN",
  "operating_impact": "severe_disruption|moderate_pressure|limited_or_none|UNKNOWN",
  "liquidity_impact": "severe_crunch|moderate_strain|limited_or_none|UNKNOWN",
  "going_concern_risk": "high|moderate|low|none|UNKNOWN",
  "legal_or_regulatory_status": "filed_or_investigating|first_instance_or_notice|final_judgment_or_penalty|settled_or_closed|not_applicable|UNKNOWN",
  "reversibility": "irreversible|partially_reversible|reversible|not_applicable|UNKNOWN",
  "uncertainty": "high|medium|low|UNKNOWN",
  "is_boilerplate": true/false,
  "incremental_information": "high_new_shock|moderate_update|low_repetitive|none_boilerplate|UNKNOWN",
  "evidence_quotes": ["逐字原文证据1", "逐字原文证据2"]
}}"""


def _select_compute_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def _build_messages(rec: Dict[str, Any], history_mode: str) -> List[Dict[str, str]]:
    h_mode = rec.get("history_mode") if history_mode == "FROM_RECORD" else history_mode
    r1 = str(rec.get("r1_summary_text", ""))
    r5 = str(rec.get("r5_context_text", ""))
    if h_mode == "R0_NONE":
        hist_block = "未提供历史公告背景（单篇公告独立判断；若无法确定是否首次披露请结合标题线索或输出UNKNOWN）。"
    elif h_mode == "R1_STATS":
        hist_block = r1 or "无历史统计信息。"
    else:
        hist_block = f"{r1}\n相关历史公告：\n{r5}".strip()

    user_txt = USER_PROMPT_TEMPLATE_T09.format(
        pub_date=str(rec.get("pub_date", "")),
        title=str(rec.get("title", "")),
        history_mode=str(h_mode),
        history_block=hist_block,
        body_excerpt=str(rec.get("body_excerpt", "")),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_T09_RISK_20VAR},
        {"role": "user", "content": user_txt},
    ]


def _quick_parse_json(raw_text: str) -> Optional[Dict[str, Any]]:
    txt = re.sub(r"<think>[\s\S]*?</think>", "", str(raw_text or "")).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{[\s\S]*\}", txt)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--quant", choices=["fp16", "nf4"], default="fp16")
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--output-jsonl", required=True)
    ap.add_argument("--history-mode", choices=["R0_NONE", "R1_STATS", "R5_HYBRID", "FROM_RECORD"], default="R5_HYBRID")
    ap.add_argument("--id-field", default="document_id")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--cu-rate-per-hr", type=float, default=1.32)
    args = ap.parse_args()

    in_path = Path(args.input_jsonl)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    man_path = out_path.with_suffix(".manifest.json")

    # Load input and strictly verify DEV partition
    records: List[Dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            pub = str(obj.get("base_pub_date", obj.get("pub_date", "")))
            if pub != "XXXX-XX-XX":
                assert pub <= DEV_END, f"GOVERNANCE VIOLATION: pub_date={pub} > {DEV_END}"
            records.append(obj)
    if args.max_docs > 0:
        records = records[: int(args.max_docs)]

    # Resume support: load already completed IDs
    done_ids = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(str(json.loads(line)[args.id_field]))
                    except Exception:
                        pass

    todo = [r for r in records if str(r[args.id_field]) not in done_ids]
    print(f"[{args.model_tag}] Total={len(records)} | AlreadyDone={len(done_ids)} | Todo={len(todo)} | quant={args.quant} | hist={args.history_mode}", flush=True)
    if not todo:
        print(f"[{args.model_tag}] All records already completed!", flush=True)
        return

    compute_dtype = _select_compute_dtype()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    t_load = time.time()

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if args.quant == "nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        mdl = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        mdl = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=compute_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    mdl.eval()
    rev = getattr(mdl.config, "_commit_hash", None)
    if not rev:
        try:
            from huggingface_hub import model_info
            rev = model_info(args.model_id).sha
        except Exception:
            rev = "unknown"
    load_sec = time.time() - t_load
    print(f"  Loaded {args.model_id} in {load_sec:.1f}s | rev={rev} | gpu={gpu_name} | dtype={compute_dtype}", flush=True)

    # Render prompts & sort by prompt token length for minimal padding waste
    rendered: List[Tuple[int, Dict[str, Any], str]] = []
    for rec in todo:
        msgs = _build_messages(rec, args.history_mode)
        try:
            prompt_str = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append((len(prompt_str), rec, prompt_str))
    rendered.sort(key=lambda x: x[0])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_gen = time.time()
    tot_new_tokens = 0
    tot_in_tokens = 0
    n_valid = 0
    n_written = 0
    bs = int(args.batch_size)

    with out_path.open("a", encoding="utf-8") as fout:
        i = 0
        while i < len(rendered):
            cur_bs = min(bs, len(rendered) - i)
            batch = rendered[i : i + cur_bs]
            prompts = [b[2] for b in batch]
            try:
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(mdl.device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.inference_mode():
                    gen = mdl.generate(
                        **enc,
                        max_new_tokens=int(args.max_new_tokens),
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                for j, (_, rec, _) in enumerate(batch):
                    new_ids = gen[j, in_len:]
                    raw_out = tok.decode(new_ids, skip_special_tokens=True).strip()
                    n_new = int((new_ids != tok.pad_token_id).sum().item())
                    tot_new_tokens += n_new
                    tot_in_tokens += int(enc["attention_mask"][j].sum().item())
                    parsed = _quick_parse_json(raw_out)
                    ok = parsed is not None
                    if ok:
                        n_valid += 1
                    row_out = {
                        args.id_field: str(rec[args.id_field]),
                        "document_id": str(rec.get("base_document_id", rec.get("document_id", ""))),
                        "test_type": rec.get("test_type", ""),
                        "f1_stratum": rec.get("f1_stratum", ""),
                        "history_mode": rec.get("history_mode") if args.history_mode == "FROM_RECORD" else args.history_mode,
                        "model_id": args.model_id,
                        "model_tag": args.model_tag,
                        "quant": args.quant,
                        "coverage_mode": rec.get("coverage_mode", ""),
                        "char_coverage_ratio": rec.get("char_coverage_ratio", 1.0),
                        "n_new_tokens": n_new,
                        "json_valid": ok,
                        "parsed": parsed,
                        "raw_output": raw_out,
                    }
                    fout.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                    n_written += 1
                fout.flush()
                i += cur_bs
                if n_written % max(bs * 4, 24) == 0 or i >= len(rendered):
                    el = time.time() - t_gen
                    print(
                        f"  [{args.model_tag}] {n_written}/{len(todo)} | json_ok={n_valid}/{n_written} "
                        f"| {tot_new_tokens/max(el,1):.1f} tok/s | {n_written/max(el,1):.2f} docs/s | {el:.1f}s",
                        flush=True,
                    )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                bs = max(1, cur_bs // 2)
                print(f"  [OOM RECOVERY] Reducing batch_size -> {bs}", flush=True)

    el_gen = time.time() - t_gen
    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    docs_per_sec = n_written / max(el_gen, 1e-6)
    est_sec_1k = 1000.0 / max(docs_per_sec, 1e-6)
    est_cu_1k = (est_sec_1k / 3600.0) * float(args.cu_rate_per_hr)

    manifest = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "model_id": args.model_id,
        "model_tag": args.model_tag,
        "model_revision": str(rev),
        "quant": args.quant,
        "compute_dtype": str(compute_dtype),
        "gpu_name": gpu_name,
        "history_mode": args.history_mode,
        "n_new_processed": n_written,
        "n_total_input": len(records),
        "json_valid_rate_new": round(n_valid / max(n_written, 1), 4),
        "load_sec": round(load_sec, 2),
        "infer_sec": round(el_gen, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "total_in_tokens": tot_in_tokens,
        "total_new_tokens": tot_new_tokens,
        "out_tokens_per_sec": round(tot_new_tokens / max(el_gen, 1e-6), 2),
        "docs_per_sec": round(docs_per_sec, 3),
        "est_cu_per_1000_docs": round(est_cu_1k, 3),
    }
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{args.model_tag} DONE] {json.dumps(manifest, ensure_ascii=False)}", flush=True)

    del mdl, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
