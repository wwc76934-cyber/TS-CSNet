# TS-T13 Confirmation Runner Summary (`confirm_2022_2025_oneshot_v1`)

- **Mode**: `execute_confirm` | **Eval Window**: `2022-01-01 .. 2025-12-31`
- **Max Date Accessed**: `2025-12-31` | **Git Commit**: `1dd7a23213ce83ad77b7e080d14f1b8c6086733c`
- **Formal Verdict**: **`NOT_CONFIRMED`** (`NEGATIVE_OR_ZERO_EFFECT`) -> Recommended Frozen Strategy: **`S1_B0_Prime_T09_FixedProj`**

| Strategy | Ann Excess (Geo) | IR | TE | Rel MaxDD | Active CVaR 5% | Beta | Turnover (1W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0_Frozen_V2` | 0.220% | -0.0396 | 4.84% | -10.23% | -0.707% | 0.8836 | 6.141x |
| `S1_B0_Prime_T09_FixedProj` | 1.144% | 0.1849 | 4.71% | -9.42% | -0.619% | 0.9167 | 4.535x |
| `S2_P2_Title_Rules_HardExcl` | 1.104% | 0.1825 | 4.70% | -9.34% | -0.617% | 0.9223 | 4.608x |

## 7-Gate Verdict Breakdown
- `G1_ann_excess_diff_gt_0`: **FAIL** — `{"passed": false, "value_bps": -3.91, "threshold": "> 0 bps"}`
- `G2_delta_ir_gt_0`: **FAIL** — `{"passed": false, "value": -0.0024, "threshold": "> 0"}`
- `G3_nw_onesided_p_lt_005`: **FAIL** — `{"passed": false, "nw_t": -0.1119, "nw_p_onesided": 0.544556, "nw_p_twosided": 0.910888, "threshold": "one-sided p < 0.05"}`
- `G4_rel_maxdd_not_worse`: **PASS** — `{"passed": true, "s1_rel_maxdd": -0.094159, "s2_rel_maxdd": -0.093446, "sign_convention": "negative drawdown; S2 >= S1 means shallower/better"}`
- `G5_active_cvar5_not_worse`: **PASS** — `{"passed": true, "s1_cvar5": -0.006189, "s2_cvar5": -0.006166, "sign_convention": "negative left tail; S2 >= S1 means less severe tail loss"}`
- `G6_turnover_diff_le_030x`: **PASS** — `{"passed": true, "value_x": 0.0732, "threshold": "<= +0.30x"}`
- `G7_formal20_placebo_emp_p_lt_005`: **FAIL** — `{"passed": false, "n_seeds": 20, "n_placebos_ge_s2_excess": 13, "emp_p_onesided_excess": 0.66667, "n_placebos_ge_s2_ir": 10, "emp_p_onesided_ir": 0.52381, "threshold": "(1 + n_ge) / (1 + 20) < 0.05 (must beat 20/20 seeds)"}`
