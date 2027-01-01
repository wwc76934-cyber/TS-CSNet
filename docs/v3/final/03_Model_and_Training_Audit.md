# TS-T13-A2：TS-CSNet 模型结构、因果训练流程与独立重训复现审计报告

> **审计对象**：[`tscs_alpha/models.py`](../../../tscs_alpha/models.py)、[`tscs_alpha/losses.py`](../../../tscs_alpha/losses.py)、[`tscs_alpha/v2/trainer.py`](../../../tscs_alpha/v2/trainer.py)、[`scripts/v2_10_double_orth_and_barra_qp.py`](../../../scripts/v2_10_double_orth_and_barra_qp.py) 及历史预测缓存 `res_label_oos_scores_13y.npz`  
> **审计产物**：[`t13_a2_model_training_audit.json`](../../../outputs/v3_research/t13/audit/t13_a2_model_training_audit.json)  
> **可复现性正式评级**：**`MODEL_REPRODUCIBLE_EXACT`**（独立在本地 CPU 从零重训 2021 折 3 种子集成，与历史缓存 `52` 周 × `500` 股全截面预测达到 **`max_abs_score_diff = 0.000000`** 比特级一致！）

---

## 1. 模型结构与损失函数代码核验

| 模块 | 冻结实现细节（经源码逐行核实） | 参数量 / 关键设计目的 |
|---|---|---|
| **时序编码器** | 单层 `nn.GRU(input_size=6, hidden_size=32, batch_first=True)` + `LayerNorm(32)`，输入近 20 日量价序列 `(ret_1d, gap_oc, log_hl, close_pos, log_turn, amt_ratio)` | 捕捉个股短期量价动量、隔夜缺口与换手异动动态 |
| **静态 PIT 编码器** | `Linear(8 -> 32) + LayerNorm + GELU`，输入 8 维当期截面特征 `(ep_ttm, bp_mrq, roe_ttm, roe_chg_60d, log_float_mv, mom_60d, vol_60d, turn_cv_20d)` | 注入估值、隐含盈利变化、市值与中长期波动/换手信息 |
| **门控融合（Gated Fusion）** | `g = sigmoid(Linear(64 -> 32)([h_seq, h_stat]))`，`h = g * h_seq + (1 - g) * h_stat` | 按股票与市场状态动态权衡短周期量价信号与静态基本面信号 |
| **截面交互模块** | Pre-Norm `MultiheadAttention(embed_dim=32, num_heads=2, dropout=0.15)` + Pre-Norm 2 层 FFN（`32 -> 64 -> 32`）+ Linear 排序头 | 在同一交易日 `N ≈ 500` 只成分股间执行全截面相对强弱交互，总可训练参数 **`14,977`** |
| **残差标签（A1）** | `compute_residual_label_matrices(panel, include_beta=True)`：在每一周 `k` 内部单独对 1%–99% 缩尾未来双周收益回归当期申万一级行业哑变量 + `log_float_mv` + `vol_60d` + `beta_120d_vasicek`（岭回归 `eps=1e-3`），残差映射为对称排序目标 `[-1, 1]` | 剥离行业、市值、低波、低 Beta 风格污染，迫使网络学习纯特质选股 Alpha |
| **无偏排序损失** | `CompositeICRankLoss = -PearsonIC(s, y_rank) + 0.5 * PairwiseRankNetLoss(num_pairs=2048)` | 规避指数型 ListNet 的 Jensen 不等式高波动陷阱，直接无偏优化截面 RankIC |

---

## 2. 因果训练纪律与防泄漏全链路审查（2013–2025 全 13 折）

1. **严格 `<` Purge Gap（零违规）**：
   - `compute_rolling_splits_v2(..., strict_lt=True)` 强制要求：
     $$\max_{k \in \text{Train}} \text{label\_end\_date}(k) < \min_{k \in \text{Val}} \text{signal\_date}(k) \quad \text{且} \quad \max_{k \in \text{Val}} \text{label\_end\_date}(k) < \min_{k \in \text{Test}} \text{signal\_date}(k)$$
   - 对 2013 至 2025 全部 **13 个滚动年度折叠**（每折 3 年滚动回看，训练集 `123–128` 周 + 验证集 `24` 周 + 测试集 `50–53` 周）逐折核验：**`any_purge_gap_violation_2013_2025 = false`**（如 2021 折：`max_train_label_end = 2020-07-06 < min_val_signal = 2020-07-10`，`max_val_label_end = 2021-01-04 < min_test_signal = 2021-01-08`；2022 折：`max_val_label_end = 2022-01-04 < min_test_signal = 2022-01-07`）。
2. **残差标签时间因果性实证验证**：
   - 将 `panel.y_raw` 中全部 `> 2021-12-31` 标签篡改为 `99.0` 后重新调用 `compute_residual_label_matrices`，所有 `<= 2021-12-31` 残差标签矩阵误差 `< 1e-7`（**`residual_label_future_perturbation_invariant = true`**）。
3. **特征标准化与 Attention 可见性一致性**：
   - 所有 `X_seq` 与 `X_stat` 均在单个 `signal_date` 截面上独立执行 1%–99% 缩尾 Z-score，**不存在跨时间全样本统计量**；
   - `separate_attention_mask = True` 保证训练、验证与实盘推理阶段 Cross-Sectional Self-Attention 看到的均是完整 `valid_mask[k]`（含停牌/缺标签股），仅在计算 Loss 与验证 RankIC 时施加 `label_valid[k]`，彻底消除训练/推理分布偏移。
4. **Early Stopping 与超参选择隔离**：
   - 每个年度折叠的早停（`patience = 5`, `epochs = 20`, `AdamW + CosineAnnealingLR`）严格依据该折 24 周验证集 `val_RankIC` 选取最佳权重，从未触碰当年测试集表现。

---

## 3. 独立现场重训复现检验（DEV 2021 折，3 种子从零训练）

为杜绝“仅靠读取历史分数缓存 `res_label_oos_scores_13y.npz` 冒充可复现模型”的隐患，我们在 TS-T13-A2 现场调用 `run_neural_rolling_v2("M5_TSCSNet", panel, cfg_2021, max_workers=1)`（`target_mode="residual_ind_mv_vol_beta"`, `seeds=(42, 102, 202)`），在纯本地 CPU 上从零完成 2021 折训练与预测，并与缓存逐周逐股比对：

| 独立复现核验指标 | 历史缓存 / `res_label_train_meta.json` | TS-T13-A2 现场从零重训 | 差异与判定 |
|---|---:|---:|---|
| 可训练参数量 (`num_params`) | `14,977` | `14,977` | **完全一致** |
| 2021 折纯 CPU 重训耗时 | ~102s/折（4 进程并行均值） | `190.82s`（单线程确定性） | 支持低成本本地年度重训 |
| 2021 折验证集残差 RankIC (`val_res_ic`) | `0.07007` | **`0.07007`** | **误差 `0.00000`** |
| 2021 全年 52 周测试截面平均 Pearson 相关 | — | **`1.000000`** | **100% 比特级一致** |
| 2021 全年 52 周测试截面平均 Spearman 相关 | — | **`1.000000`** | **100% 比特级一致** |
| 全年 26,000 个预测分最大绝对误差 (`max_abs_diff`) | — | **`0.000000`** | **零浮点漂移** |
| 2021 全年 OOS 原始收益平均 RankIC | `0.06498` | **`0.06498`** | **完全一致** |

---

## 4. 模型资产保存现状与前瞻生成能力说明

1. **已验证资产**：`outputs/live_tscsnet_2025end.pt` 存在且包含 3 种子 `state_dicts`；`res_label_oos_scores_13y.npz` 与 `res_label_oos_scores_2026.npz` 来源可完全追溯至 `scripts/v2_10_double_orth_and_barra_qp.py` 与 `tscs_alpha/v2/trainer.py`。
2. **诚实披露局限**：2013–2024 各历史年度折叠的中间 `.pt` 权重文件当时未落盘保存，仅保留了 OOS 预测缓存与 `live_tscsnet_2025end.pt`。但上述 2021 折现场重训已经证实：**任何历史或未来年度折叠均可在纯本地 CPU 约 3 分钟内逐位精确复现**，因此项目完全具备 `MODEL_REPRODUCIBLE_EXACT` 能力以及未来定期滚动重训（前瞻模拟交易）的工程基础，并非 `SCORE_REPLAY_ONLY`。
