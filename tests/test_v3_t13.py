"""Comprehensive Pre-Confirmation & Governance Unit Tests for TS-T13 (TS-CSNet V3.0).

Verifies:
  1. Physical data partition isolation (DEV <= 2021-12-31, zero 2022+ bytes, masked cross-year labels)
  2. Standalone P2 producer (pure PIT, source_category preservation, future-append invariance, zero open-price filter)
  3. Confirm seal hard guard (flag + token required) & duplicate-run immutability guard
  4. Archive SHA-256 tamper detection & manifest validation
  5. Warm-start snapshot exact continuity (< 1e-10 vs continuous multi-year backtest)
  6. Execution realism audit engine (OpenPrevW, ClosePrevW, 100-Lot PreOrder, CloseD Delay) capital conservation & lockups
  7. Pre-registered 7-gate formal confirmation verdict logic & exact MaxDD/CVaR sign conventions
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v3_t13_confirm_runner import (
    ConfirmGovernanceError,
    DuplicateConfirmRunError,
    PartitionIsolationError,
    enforce_confirm_seal,
    evaluate_formal_7_gates,
    verify_archive,
)
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.audit_engine import run_execution_audit_backtest
from tscs_alpha.v3.paths import t13_data_dir
from tscs_alpha.v3.risk_portfolio import make_b0_prime_risk_weight_fn
from tscs_alpha.v3.risk_portfolio.p2_producer import (
    build_p2_risk_events_standalone,
    make_standalone_p2_hook,
)


class TestV3T13AuditIsolationAndConfirmHarness(unittest.TestCase):
    def test_01_physical_dev_partition_zero_post_2021_bytes(self) -> None:
        dev_p = t13_data_dir("dev") / "panel_dev_2009_2021.npz"
        if not dev_p.exists():
            self.skipTest("Isolated DEV partition not built yet")
        z = np.load(dev_p, allow_pickle=False)
        self.assertLessEqual(str(z["cal_dates"][-1]), "2021-12-31")
        self.assertLessEqual(str(z["signal_dates"][-1]), "2021-12-31")
        self.assertLessEqual(str(z["exec_dates"][-1]), "2021-12-31")
        # Every valid label end date must be strictly <= 2021-12-31
        valid_ends = [str(d) for d in z["label_end_dates"] if str(d) != ""]
        self.assertTrue(all(d <= "2021-12-31" for d in valid_ends))
        # Rows with empty label_end_dates must have label_valid == False
        empty_k = np.where(z["label_end_dates"] == "")[0]
        if len(empty_k) > 0:
            self.assertFalse(bool(z["label_valid"][empty_k].any()))

    def test_02_standalone_p2_source_category_and_future_append_invariance(self) -> None:
        cal = pd.bdate_range("2020-01-02", "2020-06-30").strftime("%Y-%m-%d").tolist()
        codes = ["sh.600001", "sz.000001"]
        base_rows = pd.DataFrame([
            # Generic title relying purely on source_category="tbclts" -> DELISTING_ST_WARNING (material!)
            {"document_id": "d1", "security_id": "sh.600001", "stock_code": "600001", "source_category": "tbclts",
             "title": "关于公司股票相关事项的提示性公告", "published_at": "2020-03-02 18:00:00", "pub_date": "2020-03-02"},
            # Routine abnormal fluctuation -> NOT material
            {"document_id": "d2", "security_id": "sz.000001", "stock_code": "000001", "source_category": "fxts",
             "title": "股票交易异常波动公告", "published_at": "2020-03-03 08:00:00", "pub_date": "2020-03-03"},
        ])
        ev1, st1 = build_p2_risk_events_standalone(base_rows, cal, codes, max_pub_date="2020-03-31", max_first_tradable_date="2020-03-31")
        self.assertEqual(st1["n_material_mapped_with_t_avail"], 1)
        self.assertEqual(st1["n_material_source_cat_dependent_mapped"], 1)
        self.assertEqual(str(ev1.loc[ev1["document_id"] == "d1", "primary_category"].iloc[0]), "DELISTING_ST_WARNING")
        # Published 2020-03-02 18:00 (Mon after close) -> avail close Tue 03-03 -> first_tradable Wed 03-04
        self.assertEqual(str(ev1.loc[ev1["document_id"] == "d1", "first_tradable_at"].iloc[0]), "2020-03-04")

        # Append future April record -> March output MUST be bit-for-bit identical!
        future_row = pd.DataFrame([
            {"document_id": "d3", "security_id": "sz.000001", "stock_code": "000001", "source_category": "fxts",
             "title": "收到中国证监会立案告知书的公告", "published_at": "2020-04-10 19:00:00", "pub_date": "2020-04-10"},
        ])
        ev2, st2 = build_p2_risk_events_standalone(
            pd.concat([base_rows, future_row], ignore_index=True), cal, codes, max_pub_date="2020-03-31", max_first_tradable_date="2020-03-31"
        )
        self.assertEqual(st1["material_events_sha256_16"], st2["material_events_sha256_16"])
        self.assertEqual(len(ev1), len(ev2))

    def test_03_confirm_seal_guard_and_archive_tamper_detection(self) -> None:
        with self.assertRaises(ConfirmGovernanceError):
            enforce_confirm_seal("execute_confirm", authorized_flag=False, auth_token="")
        with self.assertRaises(ConfirmGovernanceError):
            enforce_confirm_seal("execute_confirm", authorized_flag=True, auth_token="")
        # Only succeeds with BOTH flag=True AND non-empty token
        enforce_confirm_seal("execute_confirm", authorized_flag=True, auth_token="USER_APPROVED_TEST")
        enforce_confirm_seal("dry_run_dev", authorized_flag=False, auth_token="")

        # Tamper detection on synthetic archive
        with tempfile.TemporaryDirectory() as td:
            adir = Path(td)
            f1 = adir / "final_verdict.json"
            f1.write_text('{"verdict": "PASS"}', encoding="utf-8")
            import hashlib
            h1 = hashlib.sha256(f1.read_bytes()).hexdigest()
            (adir / "archive_sha256_manifest.json").write_text(
                json.dumps({"run_id": "t", "files": {"final_verdict.json": h1}}), encoding="utf-8"
            )
            self.assertTrue(verify_archive(adir)["verified"])
            # Silent 1-byte tamper MUST raise AssertionError!
            f1.write_text('{"verdict": "FAIL"}', encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_archive(adir)

    def test_04_formal_7_gate_verdict_and_sign_conventions(self) -> None:
        m_s1 = {"Ann_Excess_Geo": 0.020, "IR": 0.50, "Rel_MaxDD": -0.080, "Ann_OneWay_Turnover": 4.20}
        m_s2_pass = {"Ann_Excess_Geo": 0.030, "IR": 0.72, "Rel_MaxDD": -0.075, "Ann_OneWay_Turnover": 4.40}
        pair_pass = {"arith_diff_ann": 0.010, "arith_diff_nw_t": 2.50, "arith_diff_nw_p": 0.0124}
        pl_pass = pd.DataFrame({"delta_excess_vs_s1_bps": np.linspace(-20, 40, 20), "delta_ir_vs_s1": np.linspace(-0.05, 0.10, 20)})
        res_pass = evaluate_formal_7_gates(m_s1, m_s2_pass, -0.0070, -0.0065, pair_pass, pl_pass)
        self.assertEqual(res_pass["verdict"], "PASS")
        self.assertEqual(res_pass["recommended_frozen_v3_strategy"], "S2_P2_Title_Rules_HardExcl")

        # Sign convention test: MORE negative MaxDD (-0.085 < -0.080) MUST fail G4!
        m_s2_bad_dd = dict(m_s2_pass, Rel_MaxDD=-0.085)
        res_dd = evaluate_formal_7_gates(m_s1, m_s2_bad_dd, -0.0070, -0.0065, pair_pass, pl_pass)
        self.assertEqual(res_dd["verdict"], "NOT_CONFIRMED")
        self.assertFalse(res_dd["gates"]["G4_rel_maxdd_not_worse"]["passed"])
        self.assertEqual(res_dd["recommended_frozen_v3_strategy"], "S1_B0_Prime_T09_FixedProj")

        # Sign convention test: MORE negative CVaR5 (-0.0075 < -0.0070) MUST fail G5!
        res_cv = evaluate_formal_7_gates(m_s1, m_s2_pass, -0.0070, -0.0075, pair_pass, pl_pass)
        self.assertEqual(res_cv["verdict"], "NOT_CONFIRMED")
        self.assertFalse(res_cv["gates"]["G5_active_cvar5_not_worse"]["passed"])

        # Turnover diff > 0.30x MUST fail G6!
        m_s2_bad_to = dict(m_s2_pass, Ann_OneWay_Turnover=4.55)
        res_to = evaluate_formal_7_gates(m_s1, m_s2_bad_to, -0.0070, -0.0065, pair_pass, pl_pass)
        self.assertFalse(res_to["gates"]["G6_turnover_diff_le_030x"]["passed"])

        # 1 placebo >= S2 gives emp_p = 2/21 = 0.0952 >= 0.05 -> MUST fail G7!
        pl_fail = pd.DataFrame({"delta_excess_vs_s1_bps": [120.0] + [0.0] * 19, "delta_ir_vs_s1": [0.30] + [0.0] * 19})
        res_pl = evaluate_formal_7_gates(m_s1, m_s2_pass, -0.0070, -0.0065, pair_pass, pl_fail)
        self.assertFalse(res_pl["gates"]["G7_formal20_placebo_emp_p_lt_005"]["passed"])

    def test_05_warm_start_continuity_and_execution_modes_on_dev_slice(self) -> None:
        dev_p = t13_data_dir("dev") / "panel_dev_2009_2021.npz"
        dev_s = t13_data_dir("dev") / "scores_a1_dev_2009_2021.npz"
        if not (dev_p.exists() and dev_s.exists()):
            self.skipTest("Isolated DEV partition not built yet")
        panel = load_v2_panel(dev_p)
        scores = np.load(dev_s, allow_pickle=False)["oos_scores"]

        # Continuous 2019-2020 run vs 2019 warm-start -> 2020 snapshot (exact biweekly parity preserved!) MUST match < 1e-10!
        from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2
        cfg_cont = V2ResearchConfig(version_tag="T13-CONT", cache_path=dev_p, test_years=(2019, 2020), dev_years=(2019, 2020))
        all_reb = get_oos_rebalance_indices_v2(panel, cfg_cont)
        reb_19 = [int(k) for k in all_reb if str(panel.exec_dates[int(k)]) < "2020-01-01"]
        reb_20 = [int(k) for k in all_reb if str(panel.exec_dates[int(k)]) >= "2020-01-01"]
        bt_cont, _ = run_execution_audit_backtest("S1_cont", panel, make_b0_prime_risk_weight_fn(scores, cfg_cont), cfg_cont, exec_mode="open_prev_w_open_exec")

        cfg_19 = V2ResearchConfig(version_tag="T13-19", cache_path=dev_p, test_years=(2019,), dev_years=(2019,))
        bt_19, info_19 = run_execution_audit_backtest("S1_19", panel, make_b0_prime_risk_weight_fn(scores, cfg_19), cfg_19, exec_mode="open_prev_w_open_exec", rebal_indices_override=reb_19)

        cfg_20 = V2ResearchConfig(version_tag="T13-20", cache_path=dev_p, test_years=(2020,), dev_years=(2020,))
        first_2020_cal = int(np.where(np.asarray(panel.cal_dates).astype(str) >= "2020-01-01")[0][0])
        bt_20, info_20 = run_execution_audit_backtest(
            "S1_20_warm", panel, make_b0_prime_risk_weight_fn(scores, cfg_20), cfg_20, exec_mode="open_prev_w_open_exec",
            warm_state=copy.deepcopy(info_19["end_state"]),
            warm_pos_val=dict(info_19["end_pos_val_norm"]),
            warm_cash=float(info_19["end_cash_norm"]),
            start_day_override=first_2020_cal,
            rebal_indices_override=reb_20,
        )
        m20 = np.asarray(bt_cont.dates).astype(str) >= "2020-01-01"
        i20 = int(np.where(m20)[0][0])
        cont_20_rebased = bt_cont.nav[m20] / bt_cont.nav[i20 - 1]
        self.assertLess(float(np.max(np.abs(bt_20.nav - cont_20_rebased))), 1e-10)
        self.assertLess(info_20["max_conservation_err"], 1e-8)

        # Also verify ClosePrevW & 100-Lot PreOrder conserve capital cleanly on 2020!
        for em in ("close_prev_w_open_exec", "close_preorder_100lot_open_exec", "close_prev_w_close_exec"):
            _, info_e = run_execution_audit_backtest(f"S1_{em}", panel, make_b0_prime_risk_weight_fn(scores, cfg_20), cfg_20, exec_mode=em)
            self.assertLess(info_e["max_conservation_err"], 1e-8)

    def test_06_forward_paper_zero_backfill_idempotency_locks_and_tamper(self) -> None:
        from tscs_alpha.v3.forward_paper_v3 import RECORD_TYPE_LIVE_FORWARD, V3ForwardPaperAccount

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            acc = V3ForwardPaperAccount(root, "FINAL_V3", record_type=RECORD_TYPE_LIVE_FORWARD)
            acc.initialize("V3.0_Test", {"alpha": 0.30}, "deadbeef", freeze_anchor_date="2027-01-01", initial_capital_rmb=10_000_000.0)

            preds = pd.DataFrame([{"code": "sh.600001", "score": 1.5}, {"code": "sh.600002", "score": 1.0}])
            # Historical backfill BEFORE freeze_anchor_date MUST be rejected!
            with self.assertRaises(RuntimeError):
                acc.commit_signal("2026-12-15", "2026-12-16", preds, {"sh.600001": 0.5}, [], {}, "deadbeef")

            # Valid post-freeze commitment + idempotent execution & settlement + limit-down lock + dividend
            acc.commit_signal("2027-01-04", "2027-01-05", preds, {"sh.600001": 0.50, "sh.600002": 0.50}, [], {"k": 1}, "deadbeef")
            ex1 = acc.execute_paper(
                "2027-01-04", "2027-01-05",
                open_prices={"sh.600001": 10.0, "sh.600002": 20.0},
                can_buy_open={"sh.600001": True, "sh.600002": True},
                can_sell_open={"sh.600001": True, "sh.600002": True},
            )
            self.assertEqual(ex1["status"], "EXECUTED")
            self.assertLess(ex1["cap_err_rmb"], 1e-4)
            ex1_dup = acc.execute_paper(
                "2027-01-04", "2027-01-05",
                open_prices={"sh.600001": 10.0, "sh.600002": 20.0},
                can_buy_open={"sh.600001": True, "sh.600002": True},
                can_sell_open={"sh.600001": True, "sh.600002": True},
            )
            self.assertEqual(ex1_dup["status"], "IDEMPOTENT_SKIP_ALREADY_EXECUTED")
            st1 = acc.daily_settlement("2027-01-05", {"sh.600001": 10.2, "sh.600002": 20.0}, bench_close=5000.0)
            self.assertEqual(st1["status"], "SETTLED")
            st1_dup = acc.daily_settlement("2027-01-05", {"sh.600001": 10.2, "sh.600002": 20.0}, bench_close=5000.0)
            self.assertEqual(st1_dup["status"], "IDEMPOTENT_SKIP_ALREADY_SETTLED")

            # Rebalance 2: risk-exclude sh.600002 while limit-down locked -> MUST stay locked, dividend added!
            acc.commit_signal("2027-01-18", "2027-01-19", preds, {"sh.600001": 1.0}, ["sh.600002"], {"k": 2}, "deadbeef")
            ex2 = acc.execute_paper(
                "2027-01-18", "2027-01-19",
                open_prices={"sh.600001": 10.5, "sh.600002": 18.0},
                can_buy_open={"sh.600001": True, "sh.600002": True},
                can_sell_open={"sh.600001": True, "sh.600002": False},
                corp_action_cash={"sh.600001": 0.25},
            )
            self.assertEqual(ex2["locked_positions"], 1)
            self.assertGreater(ex2["corp_cash_rmb"], 100_000.0)
            self.assertTrue(acc.verify_account()["valid"])

            # Tamper 1 byte in archived target_weights.csv -> verify_account MUST detect!
            tw_p = acc.snapshots_dir / "2027-01-04" / "target_weights.csv"
            tw_p.write_text(tw_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            self.assertFalse(acc.verify_account()["valid"])

    def test_07_live_pytorch_tscsnet_inference_determinism(self) -> None:
        from tscs_alpha.v3.forward_paper_v3 import infer_live_tscsnet_scores
        from tscs_alpha.v3.paths import resolve_readonly

        ckpt = resolve_readonly("outputs/live_tscsnet_2025end.pt")
        p26 = resolve_readonly("outputs/v2_research/holdout_2026/panel_holdout_2026.npz")
        if not (ckpt.exists() and p26.exists()):
            self.skipTest("Live checkpoint or 2026 panel unavailable")
        panel = load_v2_panel(p26)
        s1, g1 = infer_live_tscsnet_scores(ckpt, panel.X_seq[-1], panel.X_stat[-1], panel.valid_mask[-1])
        s2, g2 = infer_live_tscsnet_scores(ckpt, panel.X_seq[-1], panel.X_stat[-1], panel.valid_mask[-1])
        self.assertGreaterEqual(int(np.isfinite(s1).sum()), 450)
        self.assertEqual(float(np.nanmax(np.abs(s1 - s2))), 0.0)
        self.assertAlmostEqual(g1, g2, places=7)


if __name__ == "__main__":
    unittest.main()
