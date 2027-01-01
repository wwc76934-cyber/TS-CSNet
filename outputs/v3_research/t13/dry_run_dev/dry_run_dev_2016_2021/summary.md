# TS-T13 Confirmation Runner Summary (`dry_run_dev_2016_2021`)

- **Mode**: `dry_run_dev` | **Eval Window**: `2016-01-01 .. 2021-12-31`
- **Max Date Accessed**: `2021-12-31` | **Git Commit**: `8828af7378f4c3c329b1b693f935de92b7ccb4f7`
- **Formal Verdict**: **`PASS`** (`ALL_7_PREREGISTERED_GATES_SATISFIED`) -> Recommended Frozen Strategy: **`S2_P2_Title_Rules_HardExcl`**

| Strategy | Ann Excess (Geo) | IR | TE | Rel MaxDD | Active CVaR 5% | Beta | Turnover (1W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0_Frozen_V2` | 5.888% | 1.3493 | 4.18% | -4.93% | -0.576% | 0.9659 | 6.417x |
| `S1_B0_Prime_T09_FixedProj` | 5.477% | 1.1806 | 4.46% | -4.97% | -0.640% | 0.9661 | 4.261x |
| `S2_P2_Title_Rules_HardExcl` | 6.147% | 1.3323 | 4.44% | -4.86% | -0.631% | 0.9687 | 4.440x |

## 7-Gate Verdict Breakdown
- `G1_ann_excess_diff_gt_0`: **PASS** — `{"passed": true, "value_bps": 67.03, "threshold": "> 0 bps"}`
- `G2_delta_ir_gt_0`: **PASS** — `{"passed": true, "value": 0.1517, "threshold": "> 0"}`
- `G3_nw_onesided_p_lt_005`: **PASS** — `{"passed": true, "nw_t": 3.3491, "nw_p_onesided": 0.000405, "nw_p_twosided": 0.000811, "threshold": "one-sided p < 0.05"}`
- `G4_rel_maxdd_not_worse`: **PASS** — `{"passed": true, "s1_rel_maxdd": -0.049724, "s2_rel_maxdd": -0.048558, "sign_convention": "negative drawdown; S2 >= S1 means shallower/better"}`
- `G5_active_cvar5_not_worse`: **PASS** — `{"passed": true, "s1_cvar5": -0.006399, "s2_cvar5": -0.006308, "sign_convention": "negative left tail; S2 >= S1 means less severe tail loss"}`
- `G6_turnover_diff_le_030x`: **PASS** — `{"passed": true, "value_x": 0.1793, "threshold": "<= +0.30x"}`
- `G7_formal20_placebo_emp_p_lt_005`: **PASS** — `{"passed": true, "n_seeds": 20, "n_placebos_ge_s2_excess": 0, "emp_p_onesided_excess": 0.04762, "n_placebos_ge_s2_ir": 0, "emp_p_onesided_ir": 0.04762, "threshold": "(1 + n_ge) / (1 + 20) < 0.05 (must beat 20/20 seeds)"}`
