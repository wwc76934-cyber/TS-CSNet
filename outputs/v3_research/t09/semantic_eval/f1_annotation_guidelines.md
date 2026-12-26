# TS-T09-F1 风险公告人工盲审标注指南（160 篇 DEV 分层评测集）

1. **盲审原则**：[f1_blind_human_review_worksheet_160.csv](f1_blind_human_review_worksheet_160.csv) 刻意不包含规则标签、模型输出及任何未来股价/收益信息，确保独立人工金标准不受锚定偏差影响。
2. **字段规范**：
   - `human_event_type`: `delisting_or_st` / `regulatory_investigation` / `regulatory_penalty_inquiry` / `debt_default_guarantee` / `controller_pledge_risk` / `major_litigation_arbitration` / `impairment_loss_shock` / `accounting_correction` / `clarification_negative` / `routine_abnormal_trading` / `other_risk`
   - `human_subject_relationship`: `listed_company` / `subsidiary` / `controlling_shareholder` / `actual_controller` / `director_officer` / `guarantor_counterparty` / `multiple`
   - `human_severity_level`: `critical` / `high` / `medium` / `low` / `routine_boilerplate`
   - `human_disclosure_stage`: `FIRST_DISCLOSURE` / `FOLLOW_UP` / `ESCALATION` / `MITIGATION` / `RESOLUTION` / `ROUTINE_NOTICE` / `CORRECTION` / `UNKNOWN`
   - `human_escalation_or_mitigation`: `escalation` / `mitigation` / `unchanged_followup` / `new_event` / `resolution_adverse` / `resolution_favorable` / `not_applicable`
   - `human_is_boilerplate`: `TRUE` / `FALSE`
   - `human_amount_cny`: 折算为人民币元数值，未提及或无涉案金额留空。
3. **完成后**：将 `human_gold_status` 改为 `HUMAN_GOLD_VERIFIED` 并重新运行 `TS-T09-F` 评测脚本即可自动切换为真实人工金标准评分。
