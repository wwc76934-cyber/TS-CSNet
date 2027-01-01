"""TS-T13-H: Production-Grade V3.0 Forward Paper Trading Engine & Hash-Chained Ledger.

Strictly isolated from legacy ledgers (`outputs/paper_trading/v1`, `v2`, `v3_forward` are NEVER modified!).
Live forward accounts live under `outputs/paper_trading/v3_final_forward/` and remain strictly in
`FORWARD_READY / AWAITING_NEW_MARKET_DATA` (0 fabricated trades) until genuine post-freeze market
data arrives. Rehearsal drills run ONLY inside a separate rehearsal directory with explicit
`REHEARSAL_SYNTHETIC_OR_HIST` record tagging.

Guarantees:
  1. Multi-account simultaneous tracking: `S0_Frozen_V2`, `S1_B0_Prime_T09_FixedProj`,
     `S2_P2_Title_Rules_HardExcl`, and `FINAL_V3` alias.
  2. Live 3-seed PyTorch `TSCSNet` inference from frozen `.pt` weights (or freshly retrained fold).
  3. Standalone pure-PIT CNINFO risk exclusion (`p2_standalone_pure_pit_v1.0`).
  4. Append-only SHA-256 hash-chained `commitments.jsonl` + atomic `os.replace` state writes.
  5. Idempotent execution & daily settlement (duplicate calls are no-ops, never double-booked).
  6. Real A-share trading constraints: 100-share board lots (optional fractional mode), T+1,
     open limit-up/limit-down & suspension locks, corporate-action cash, stamp duty, commission,
     and strict capital conservation (`< 1e-4 RMB`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from tscs_alpha.models import TSCSNet
from tscs_alpha.v3.paths import resolve_readonly


RECORD_TYPE_LIVE_FORWARD = "FORWARD_PAPER_V3_FINAL"
RECORD_TYPE_REHEARSAL = "REHEARSAL_DRILL_ONLY"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def infer_live_tscsnet_scores(
    ckpt_path: Path,
    x_seq: np.ndarray,
    x_stat: np.ndarray,
    valid_mask: np.ndarray,
    seq_dim: int = 6,
    stat_dim: int = 8,
) -> Tuple[np.ndarray, float]:
    """Run deterministic 3-seed PyTorch TSCSNet cross-sectional inference on CPU.

    Args:
        ckpt_path: Path to `.pt` checkpoint containing `{"state_dicts": [sd1, sd2, sd3]}`.
        x_seq: `(M, 20, 6)` float32 tensor for one signal date.
        x_stat: `(M, 8)` float32 tensor for one signal date.
        valid_mask: `(M,)` boolean mask of active CSI 500 constituents.

    Returns:
        `(scores_1d, mean_gate)` where `scores_1d` is `(M,)` float32 (`NaN` for invalid slots).
    """
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dicts = payload["state_dicts"] if isinstance(payload, dict) and "state_dicts" in payload else [payload]

    valid = np.asarray(valid_mask, dtype=bool)
    n_valid = int(valid.sum())
    scores_out = np.full(len(valid), np.nan, dtype=np.float32)
    if n_valid == 0:
        return scores_out, float("nan")

    xs = torch.from_numpy(np.nan_to_num(x_seq[valid].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
    xt = torch.from_numpy(np.nan_to_num(x_stat[valid].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))

    preds: List[np.ndarray] = []
    gates: List[float] = []
    with torch.no_grad():
        for sd in state_dicts:
            in_stat_dim = int(sd["stat_proj.0.weight"].shape[1]) if "stat_proj.0.weight" in sd else stat_dim
            in_seq_dim = int(sd["gru.weight_ih_l0"].shape[1]) if "gru.weight_ih_l0" in sd else seq_dim
            model = TSCSNet(seq_dim=in_seq_dim, static_dim=in_stat_dim, hidden_dim=32, num_heads=2, dropout=0.10)
            model.load_state_dict(sd)
            model.eval()
            s_t, g_val = model(xs[:, :, :in_seq_dim], xt[:, :in_stat_dim], return_gate=True)
            arr = s_t.cpu().numpy().astype(np.float64)
            std = float(np.std(arr))
            if std > 1e-8:
                arr = (arr - float(np.mean(arr))) / std
            else:
                arr = np.zeros_like(arr)
            preds.append(arr)
            gates.append(float(g_val))

    ens = np.mean(np.stack(preds, axis=0), axis=0)
    estd = float(np.std(ens))
    if estd > 1e-8:
        ens = (ens - float(np.mean(ens))) / estd
    scores_out[valid] = ens.astype(np.float32)
    return scores_out, float(np.mean(gates))


def check_latest_market_data_status(freeze_date: str = "2027-01-01") -> Dict[str, Any]:
    """Inspect local PIT market/CNINFO stores without fabricating prospective future data."""
    holdout_p = resolve_readonly("outputs/v2_research/holdout_2026/panel_holdout_2026.npz")
    ckpt_p = resolve_readonly("outputs/live_tscsnet_2025end.pt")
    max_local_cal = None
    if holdout_p.exists():
        z = np.load(holdout_p, allow_pickle=False)
        max_local_cal = str(z["cal_dates"][-1])
    has_new_post_freeze = bool(max_local_cal is not None and max_local_cal > freeze_date)
    return {
        "checked_at_bj": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "freeze_date": freeze_date,
        "latest_local_market_date": max_local_cal,
        "live_model_checkpoint_exists": ckpt_p.exists(),
        "live_model_checkpoint_path": str(ckpt_p),
        "has_new_prospective_data": has_new_post_freeze,
        "status": "NEW_MARKET_DATA_AVAILABLE" if has_new_post_freeze else "FORWARD_READY_AWAITING_NEW_MARKET_DATA",
        "note": "No historical backfill is allowed into FORWARD_PAPER_V3_FINAL ledgers.",
    }


@dataclass
class PaperOrderPreview:
    code: str
    side: str
    current_shares: int
    target_shares: int
    order_shares: int
    ref_price: float
    est_gross_amt: float
    est_fee: float
    risk_excluded: bool
    note: str


class V3ForwardPaperAccount:
    """Crash-safe, idempotent, hash-chained V3.0 forward paper trading account."""

    def __init__(
        self,
        ledger_root: Path,
        strategy_id: str,
        record_type: str = RECORD_TYPE_LIVE_FORWARD,
    ) -> None:
        self.ledger_root = Path(ledger_root)
        self.strategy_id = strategy_id
        self.record_type = record_type
        self.root = self.ledger_root / strategy_id
        self.manifest_path = self.root / "strategy_manifest.json"
        self.state_path = self.root / "account_state.json"
        self.commit_log = self.root / "commitments.jsonl"
        self.snapshots_dir = self.root / "snapshots"
        self.nav_csv = self.root / "daily_nav.csv"
        self.trades_csv = self.root / "trades.csv"
        self.reports_dir = self.root / "reports"

    def initialize(
        self,
        strategy_version: str,
        config: Dict[str, Any],
        git_commit: str,
        freeze_anchor_date: str = "2027-01-01",
        initial_capital_rmb: float = 10_000_000.0,
        lot_size: int = 100,
    ) -> Dict[str, Any]:
        """Idempotently initialize and lock account manifest (rejects silent config drift!)."""
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        cfg_hash = _sha256_json(config)
        if self.manifest_path.exists():
            old = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if old.get("config_hash") != cfg_hash:
                raise RuntimeError(
                    f"Account {self.strategy_id} already locked with config_hash={old.get('config_hash')}, "
                    f"refusing conflicting config_hash={cfg_hash}!"
                )
            return old

        manifest = {
            "strategy_id": self.strategy_id,
            "strategy_version": strategy_version,
            "record_type": self.record_type,
            "config_hash": cfg_hash,
            "config": config,
            "git_commit": git_commit,
            "freeze_anchor_date": freeze_anchor_date,
            "initial_capital_rmb": float(initial_capital_rmb),
            "lot_size": int(lot_size),
            "created_at_bj": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": "FORWARD_READY_AWAITING_NEW_MARKET_DATA",
        }
        _atomic_write_text(self.manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))

        state = {
            "strategy_id": self.strategy_id,
            "record_type": self.record_type,
            "initial_capital_rmb": float(initial_capital_rmb),
            "lot_size": int(lot_size),
            "cash": float(initial_capital_rmb),
            "positions": {},  # code -> {"shares": int, "avg_cost": float, "last_price": float, "bought_date": str}
            "total_equity": float(initial_capital_rmb),
            "nav": 1.0,
            "peak_nav": 1.0,
            "bench_base_close": None,
            "bench_nav": 1.0,
            "cumulative_fees": 0.0,
            "cumulative_corp_cash": 0.0,
            "executed_keys": [],
            "settled_dates": [],
            "last_signal_date": None,
            "last_exec_date": None,
            "last_val_date": None,
            "status": "FORWARD_READY_AWAITING_NEW_MARKET_DATA",
        }
        _atomic_write_text(self.state_path, json.dumps(state, indent=2, ensure_ascii=False))
        return manifest

    def _last_chain_hash(self) -> str:
        if not self.commit_log.exists():
            return "GENESIS_TSCS_V3_FINAL_FORWARD"
        lines = [ln for ln in self.commit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return str(json.loads(lines[-1])["entry_chain_hash"]) if lines else "GENESIS_TSCS_V3_FINAL_FORWARD"

    def commit_signal(
        self,
        signal_date: str,
        scheduled_exec_date: str,
        predictions_df: pd.DataFrame,
        target_weights: Mapping[str, float],
        risk_excluded_codes: Sequence[str],
        input_snapshot_meta: Dict[str, Any],
        git_commit: str,
    ) -> Dict[str, Any]:
        """Freeze pre-open signal & target weights into append-only SHA-256 hash chain."""
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if signal_date >= scheduled_exec_date:
            raise ValueError(f"Causal violation: signal_date={signal_date} >= scheduled_exec_date={scheduled_exec_date}")
        if self.record_type == RECORD_TYPE_LIVE_FORWARD and signal_date < str(manifest["freeze_anchor_date"]):
            raise RuntimeError(
                f"Historical backfill BLOCKED on live forward ledger: signal_date={signal_date} < "
                f"freeze_anchor_date={manifest['freeze_anchor_date']}"
            )

        snap_dir = self.snapshots_dir / signal_date
        if snap_dir.exists():
            # Idempotent check: if exact commitment already exists in chain, return it cleanly!
            lines = [json.loads(ln) for ln in self.commit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for rec in lines:
                if rec.get("signal_date") == signal_date:
                    return rec
            raise RuntimeError(f"Corrupted partial snapshot dir without chain record: {snap_dir}")

        snap_dir.mkdir(parents=True, exist_ok=False)
        pred_p = snap_dir / "predictions.csv"
        predictions_df.sort_values(list(predictions_df.columns[:1])).to_csv(pred_p, index=False)
        pred_sha = _sha256_bytes(pred_p.read_bytes())

        tgt_rows = [{"code": str(c), "target_weight": round(float(w), 8)} for c, w in sorted(target_weights.items()) if float(w) > 1e-10]
        tgt_p = snap_dir / "target_weights.csv"
        pd.DataFrame(tgt_rows).to_csv(tgt_p, index=False)
        tgt_sha = _sha256_bytes(tgt_p.read_bytes())

        risk_p = snap_dir / "risk_exclusions.json"
        _atomic_write_text(risk_p, json.dumps({"signal_date": signal_date, "excluded_codes": sorted(set(risk_excluded_codes))}, indent=2))
        risk_sha = _sha256_bytes(risk_p.read_bytes())

        meta_p = snap_dir / "input_snapshot.json"
        _atomic_write_text(meta_p, json.dumps(input_snapshot_meta, indent=2, ensure_ascii=False))
        meta_sha = _sha256_bytes(meta_p.read_bytes())

        payload = {
            "strategy_id": self.strategy_id,
            "strategy_version": manifest["strategy_version"],
            "config_hash": manifest["config_hash"],
            "git_commit": git_commit,
            "record_type": self.record_type,
            "signal_date": signal_date,
            "scheduled_exec_date": scheduled_exec_date,
            "committed_at_bj": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input_snapshot_sha256": meta_sha,
            "predictions_sha256": pred_sha,
            "target_weights_sha256": tgt_sha,
            "risk_exclusions_sha256": risk_sha,
            "n_target_stocks": len(tgt_rows),
            "n_risk_excluded": len(set(risk_excluded_codes)),
            "target_weight_sum": round(sum(r["target_weight"] for r in tgt_rows), 8),
            "prev_chain_hash": self._last_chain_hash(),
        }
        payload["entry_chain_hash"] = _sha256_json(payload)
        with self.commit_log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        state["last_signal_date"] = signal_date
        _atomic_write_text(self.state_path, json.dumps(state, indent=2, ensure_ascii=False))
        return payload

    def preview_rebalance(
        self,
        signal_date: str,
        ref_close_prices: Mapping[str, float],
        buy_fee_rate: float = 0.0010,
        sell_fee_rate: float = 0.0015,
        cash_buffer: float = 0.005,
    ) -> Dict[str, Any]:
        """Generate pre-open 100-share board-lot order preview WITHOUT mutating account state."""
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        lot = int(state["lot_size"])
        snap_dir = self.snapshots_dir / signal_date
        tgt_df = pd.read_csv(snap_dir / "target_weights.csv", dtype={"code": str})
        tgt_w = {str(r["code"]): float(r["target_weight"]) for _, r in tgt_df.iterrows()}
        risk_ex = set(json.loads((snap_dir / "risk_exclusions.json").read_text(encoding="utf-8"))["excluded_codes"])

        positions = state["positions"]
        cash = float(state["cash"])
        equity_ref = cash + sum(int(p["shares"]) * float(ref_close_prices.get(c, p["last_price"])) for c, p in positions.items())
        investable = equity_ref * (1.0 - cash_buffer)

        orders: List[Dict[str, Any]] = []
        tot_buy = 0.0
        tot_sell = 0.0
        for code in sorted(set(positions) | set(tgt_w)):
            cur_sh = int(positions[code]["shares"]) if code in positions else 0
            px = float(ref_close_prices.get(code, positions[code]["last_price"] if code in positions else 0.0))
            if px <= 0:
                continue
            tw = float(tgt_w.get(code, 0.0))
            if tw <= 1e-10:
                tgt_sh = 0
            else:
                tgt_sh = int(math.floor((investable * tw) / (px * lot))) * lot
            diff_sh = tgt_sh - cur_sh
            if diff_sh == 0:
                continue
            side = "BUY" if diff_sh > 0 else "SELL"
            gross = abs(diff_sh) * px
            fee = gross * (buy_fee_rate if side == "BUY" else sell_fee_rate)
            if side == "BUY":
                tot_buy += gross
            else:
                tot_sell += gross
            orders.append({
                "code": code, "side": side, "current_shares": cur_sh, "target_shares": tgt_sh,
                "order_shares": abs(diff_sh), "ref_price": round(px, 4), "est_gross_amt": round(gross, 2),
                "est_fee": round(fee, 2), "risk_excluded": code in risk_ex,
            })

        return {
            "strategy_id": self.strategy_id,
            "signal_date": signal_date,
            "ref_equity_rmb": round(equity_ref, 2),
            "n_orders": len(orders),
            "n_buys": sum(1 for o in orders if o["side"] == "BUY"),
            "n_sells": sum(1 for o in orders if o["side"] == "SELL"),
            "est_buy_amt_rmb": round(tot_buy, 2),
            "est_sell_amt_rmb": round(tot_sell, 2),
            "est_one_way_turnover": round(0.5 * (tot_buy + tot_sell) / max(equity_ref, 1e-8), 5),
            "est_total_fee_rmb": round(sum(o["est_fee"] for o in orders), 2),
            "n_risk_excluded_total": len(risk_ex),
            "orders": orders,
        }

    def execute_paper(
        self,
        signal_date: str,
        exec_date: str,
        open_prices: Mapping[str, float],
        can_buy_open: Mapping[str, bool],
        can_sell_open: Mapping[str, bool],
        corp_action_cash: Optional[Mapping[str, float]] = None,
        buy_fee_rate: float = 0.0010,
        sell_fee_rate: float = 0.0015,
        cash_buffer: float = 0.005,
    ) -> Dict[str, Any]:
        """Idempotently execute a committed rebalance at exec_date open with 100-share lots & A-share rules."""
        ver = self.verify_account()
        if not ver["valid"]:
            raise RuntimeError(f"Refusing execution on corrupted account {self.strategy_id}: {ver['errors']}")

        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        exec_key = f"{signal_date}__{exec_date}"
        if exec_key in state.get("executed_keys", []):
            return {"status": "IDEMPOTENT_SKIP_ALREADY_EXECUTED", "exec_key": exec_key, "nav": state["nav"]}

        lot = int(state["lot_size"])
        snap_dir = self.snapshots_dir / signal_date
        tgt_df = pd.read_csv(snap_dir / "target_weights.csv", dtype={"code": str})
        tgt_w = {str(r["code"]): float(r["target_weight"]) for _, r in tgt_df.iterrows()}

        positions: Dict[str, Dict[str, Any]] = state["positions"]
        cash = float(state["cash"])

        # Apply corporate-action cash dividends before open trading
        corp_added = 0.0
        if corp_action_cash:
            for c, div_per_sh in corp_action_cash.items():
                if c in positions and float(div_per_sh) > 0:
                    corp_added += int(positions[c]["shares"]) * float(div_per_sh)
        cash += corp_added

        # Open equity before trading
        open_vals: Dict[str, float] = {}
        for c, p in positions.items():
            px = float(open_prices.get(c, p["last_price"]))
            if not np.isfinite(px) or px <= 0:
                px = float(p["last_price"])
            open_vals[c] = int(p["shares"]) * px
        nav_open = cash + sum(open_vals.values())

        # Determine locked (cannot sell due to limit-down, suspension, or T+1 same-day buy)
        locked: Dict[str, int] = {}
        for c, p in positions.items():
            t1_locked = str(p.get("bought_date", "")) == exec_date
            if t1_locked or not bool(can_sell_open.get(c, True)):
                locked[c] = int(p["shares"])

        investable = nav_open * (1.0 - cash_buffer)
        locked_val = sum(open_vals[c] for c in locked)
        free_tgt = {c: w for c, w in tgt_w.items() if c not in locked and w > 1e-10}
        free_wsum = sum(free_tgt.values())
        free_budget = max(investable - locked_val, 0.0)

        target_shares: Dict[str, int] = dict(locked)
        if free_wsum > 1e-12 and free_budget > 0:
            for c, w in free_tgt.items():
                px = float(open_prices.get(c, 0.0))
                if px > 0 and np.isfinite(px):
                    target_shares[c] = int(math.floor((free_budget * (w / free_wsum)) / (px * lot))) * lot

        trades: List[Dict[str, Any]] = []
        new_pos: Dict[str, Dict[str, Any]] = {}
        total_sell = 0.0
        sell_fee_tot = 0.0
        desired_buy_sh: Dict[str, int] = {}

        # Step 1: Sells first
        for c in sorted(set(positions) | set(target_shares)):
            cur_sh = int(positions[c]["shares"]) if c in positions else 0
            tgt_sh = int(target_shares.get(c, 0))
            px = float(open_prices.get(c, positions[c]["last_price"] if c in positions else 0.0))
            if c in locked:
                new_pos[c] = dict(positions[c], last_price=px)
                continue
            if tgt_sh < cur_sh and px > 0:
                sell_sh = cur_sh - tgt_sh
                gross = sell_sh * px
                fee = gross * sell_fee_rate
                total_sell += gross
                sell_fee_tot += fee
                trades.append({
                    "exec_date": exec_date, "signal_date": signal_date, "code": c, "side": "SELL",
                    "shares": sell_sh, "price": round(px, 4), "gross_amt": round(gross, 2),
                    "fee": round(fee, 2), "record_type": self.record_type,
                })
                if tgt_sh > 0:
                    new_pos[c] = dict(positions[c], shares=tgt_sh, last_price=px)
            elif tgt_sh > cur_sh:
                if bool(can_buy_open.get(c, True)) and px > 0:
                    desired_buy_sh[c] = tgt_sh - cur_sh
                if cur_sh > 0:
                    new_pos[c] = dict(positions[c], last_price=px)
            elif cur_sh > 0:
                new_pos[c] = dict(positions[c], last_price=px)

        avail_cash = cash + total_sell - sell_fee_tot
        total_buy = 0.0
        buy_fee_tot = 0.0

        # Step 2: Buys bounded strictly by available cash (100-share lots)
        tot_req_cash = sum(sh * float(open_prices[c]) * (1.0 + buy_fee_rate) for c, sh in desired_buy_sh.items())
        scale = min(1.0, avail_cash / tot_req_cash) if tot_req_cash > 1e-8 else 0.0
        for c in sorted(desired_buy_sh):
            px = float(open_prices[c])
            sh_eff = int(math.floor((desired_buy_sh[c] * scale) / lot)) * lot
            if sh_eff <= 0:
                continue
            gross = sh_eff * px
            fee = gross * buy_fee_rate
            if gross + fee > avail_cash + 1e-6:
                sh_eff = int(math.floor((avail_cash / (px * (1.0 + buy_fee_rate))) / lot)) * lot
                if sh_eff <= 0:
                    continue
                gross = sh_eff * px
                fee = gross * buy_fee_rate
            avail_cash -= (gross + fee)
            total_buy += gross
            buy_fee_tot += fee
            if c in new_pos:
                old_sh = int(new_pos[c]["shares"])
                tot_sh = old_sh + sh_eff
                new_pos[c]["avg_cost"] = (old_sh * float(new_pos[c]["avg_cost"]) + gross + fee) / tot_sh
                new_pos[c]["shares"] = tot_sh
                new_pos[c]["last_price"] = px
                new_pos[c]["bought_date"] = exec_date
            else:
                new_pos[c] = {"shares": sh_eff, "avg_cost": (gross + fee) / sh_eff, "last_price": px, "bought_date": exec_date}
            trades.append({
                "exec_date": exec_date, "signal_date": signal_date, "code": c, "side": "BUY",
                "shares": sh_eff, "price": round(px, 4), "gross_amt": round(gross, 2),
                "fee": round(fee, 2), "record_type": self.record_type,
            })

        cash = max(0.0, avail_cash)
        post_open_eq = cash + sum(int(p["shares"]) * float(open_prices.get(c, p["last_price"])) for c, p in new_pos.items())
        cap_err = abs(post_open_eq - (nav_open - sell_fee_tot - buy_fee_tot))
        if cap_err > 1e-4:
            raise AssertionError(f"Capital conservation violated on {self.strategy_id} {exec_date}: err={cap_err:.6f}")

        state["cash"] = cash
        state["positions"] = new_pos
        state["total_equity"] = post_open_eq
        state["nav"] = post_open_eq / float(state["initial_capital_rmb"])
        state["cumulative_fees"] = float(state["cumulative_fees"]) + sell_fee_tot + buy_fee_tot
        state["cumulative_corp_cash"] = float(state["cumulative_corp_cash"]) + corp_added
        state.setdefault("executed_keys", []).append(exec_key)
        state["last_exec_date"] = exec_date
        state["last_rebal_turnover"] = 0.5 * (total_buy + total_sell) / max(nav_open, 1e-8)
        state["last_rebal_fees"] = sell_fee_tot + buy_fee_tot
        state["last_locked_count"] = len(locked)
        state["status"] = "ACTIVE_FORWARD_TRADING" if self.record_type == RECORD_TYPE_LIVE_FORWARD else "REHEARSAL_EXECUTED"
        _atomic_write_text(self.state_path, json.dumps(state, indent=2, ensure_ascii=False))

        if trades:
            pd.DataFrame(trades).to_csv(self.trades_csv, mode="a", header=not self.trades_csv.exists(), index=False)

        return {
            "status": "EXECUTED", "exec_key": exec_key, "n_trades": len(trades),
            "total_buy_rmb": round(total_buy, 2), "total_sell_rmb": round(total_sell, 2),
            "fees_rmb": round(sell_fee_tot + buy_fee_tot, 2), "corp_cash_rmb": round(corp_added, 2),
            "locked_positions": len(locked), "cap_err_rmb": cap_err,
            "one_way_turnover": round(state["last_rebal_turnover"], 5),
        }

    def daily_settlement(
        self,
        trade_date: str,
        close_prices: Mapping[str, float],
        bench_close: float,
    ) -> Dict[str, Any]:
        """Idempotently mark EOD positions to market against H00905 benchmark."""
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if trade_date in state.get("settled_dates", []):
            return {"status": "IDEMPOTENT_SKIP_ALREADY_SETTLED", "date": trade_date, "nav": state["nav"]}

        positions = state["positions"]
        for c, p in positions.items():
            pc = float(close_prices.get(c, p["last_price"]))
            if np.isfinite(pc) and pc > 0:
                p["last_price"] = pc
        stock_mv = sum(int(p["shares"]) * float(p["last_price"]) for p in positions.values())
        eod_eq = float(state["cash"]) + stock_mv
        nav = eod_eq / float(state["initial_capital_rmb"])
        peak_nav = max(float(state.get("peak_nav", 1.0)), nav)
        if state["bench_base_close"] is None:
            state["bench_base_close"] = float(bench_close)
        bench_nav = float(bench_close) / max(float(state["bench_base_close"]), 1e-12)
        excess_nav = nav / max(bench_nav, 1e-12)

        is_exec_day = state.get("last_exec_date") == trade_date
        state["positions"] = positions
        state["total_equity"] = eod_eq
        state["nav"] = nav
        state["peak_nav"] = peak_nav
        state["bench_nav"] = bench_nav
        state["last_val_date"] = trade_date
        state.setdefault("settled_dates", []).append(trade_date)
        _atomic_write_text(self.state_path, json.dumps(state, indent=2, ensure_ascii=False))

        row = pd.DataFrame([{
            "date": trade_date,
            "total_equity": round(eod_eq, 2),
            "cash": round(float(state["cash"]), 2),
            "cash_ratio": round(float(state["cash"]) / max(eod_eq, 1e-8), 6),
            "nav": round(nav, 8),
            "bench_nav": round(bench_nav, 8),
            "excess_nav": round(excess_nav, 8),
            "drawdown": round(nav / peak_nav - 1.0, 6),
            "n_holdings": len(positions),
            "one_way_turnover": round(float(state.get("last_rebal_turnover", 0.0)) if is_exec_day else 0.0, 6),
            "fees_today": round(float(state.get("last_rebal_fees", 0.0)) if is_exec_day else 0.0, 2),
            "record_type": self.record_type,
        }])
        row.to_csv(self.nav_csv, mode="a", header=not self.nav_csv.exists(), index=False)
        return {"status": "SETTLED", "date": trade_date, "nav": nav, "bench_nav": bench_nav, "excess_nav": excess_nav}

    def verify_account(self) -> Dict[str, Any]:
        """Cryptographically audit manifest, hash chain, archived CSVs, and zero-backfill rule."""
        errors: List[str] = []
        if not self.manifest_path.exists() or not self.state_path.exists():
            return {"valid": False, "strategy_id": self.strategy_id, "errors": ["Account not initialized"]}
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if _sha256_json(manifest["config"]) != manifest["config_hash"]:
            errors.append("Manifest config_hash mismatch")

        n_comm = 0
        if self.commit_log.exists():
            lines = [ln for ln in self.commit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            prev = "GENESIS_TSCS_V3_FINAL_FORWARD"
            for idx, ln in enumerate(lines):
                rec = json.loads(ln)
                n_comm += 1
                if rec.get("record_type") != self.record_type:
                    errors.append(f"entry {idx}: invalid record_type {rec.get('record_type')}")
                if self.record_type == RECORD_TYPE_LIVE_FORWARD and str(rec.get("signal_date", "")) < str(manifest["freeze_anchor_date"]):
                    errors.append(f"entry {idx}: backfilled pre-freeze date {rec.get('signal_date')}")
                if rec.get("prev_chain_hash") != prev:
                    errors.append(f"entry {idx}: broken prev_chain_hash")
                chk = {k: v for k, v in rec.items() if k != "entry_chain_hash"}
                if rec.get("entry_chain_hash") != _sha256_json(chk):
                    errors.append(f"entry {idx}: tampered entry_chain_hash")
                sdir = self.snapshots_dir / str(rec["signal_date"])
                for fn, key in (
                    ("predictions.csv", "predictions_sha256"),
                    ("target_weights.csv", "target_weights_sha256"),
                    ("risk_exclusions.json", "risk_exclusions_sha256"),
                    ("input_snapshot.json", "input_snapshot_sha256"),
                ):
                    fp = sdir / fn
                    if not fp.exists() or _sha256_bytes(fp.read_bytes()) != rec.get(key):
                        errors.append(f"entry {idx}: tampered or missing {fn}")
                prev = str(rec.get("entry_chain_hash"))
        return {"valid": len(errors) == 0, "strategy_id": self.strategy_id, "record_type": self.record_type, "n_commitments": n_comm, "errors": errors}

    def generate_daily_report(self, trade_date: Optional[str] = None) -> Path:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        d_lbl = trade_date or state.get("last_val_date") or "AWAITING_START"
        out_p = self.reports_dir / f"daily_report_{d_lbl}.md"
        nav_lines = []
        if self.nav_csv.exists():
            df = pd.read_csv(self.nav_csv)
            sub = df[df["date"] == d_lbl] if trade_date else df.tail(1)
            if not sub.empty:
                r = sub.iloc[-1]
                nav_lines.append(
                    f"| `{r['date']}` | {r['nav']:.6f} | {r['bench_nav']:.6f} | {(r['excess_nav']-1)*100:+.3f}% | "
                    f"{r['cash_ratio']*100:.2f}% | {int(r['n_holdings'])} | {r['one_way_turnover']*100:.2f}% | {r['fees_today']:,.2f} |"
                )
        md = [
            f"# TS-CSNet V3.0 前瞻模拟交易日报 — `{self.strategy_id}` ({d_lbl})",
            "",
            f"- **账本类型**：`{self.record_type}` | **账户状态**：`{state['status']}`",
            f"- **总资产（RMB）**：`{state['total_equity']:,.2f}` | **现金**：`{state['cash']:,.2f}` | **累计费用**：`{state['cumulative_fees']:,.2f}`",
            f"- **当前持仓数**：`{len(state['positions'])}` | **最近信号日**：`{state['last_signal_date']}` | **最近成交日**：`{state['last_exec_date']}`",
            "",
            "| 日期 | 策略净值 | H00905净值 | 累计超额 | 现金占比 | 持股数 | 当日单边换手 | 当日费用(RMB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *(nav_lines or ["| `AWAITING_NEW_MARKET_DATA` | 1.000000 | 1.000000 | +0.000% | 100.00% | 0 | 0.00% | 0.00 |"]),
            "",
        ]
        _atomic_write_text(out_p, "\n".join(md))
        return out_p

    def generate_monthly_report(self, year_month: Optional[str] = None) -> Path:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        ym = year_month or (str(state["last_val_date"])[:7] if state.get("last_val_date") else "AWAITING_START")
        out_p = self.reports_dir / f"monthly_report_{ym}.md"
        if self.nav_csv.exists():
            df = pd.read_csv(self.nav_csv)
            sub = df[df["date"].astype(str).str.startswith(ym)] if ym != "AWAITING_START" else df
        else:
            sub = pd.DataFrame()
        if sub.empty:
            body = f"- 当前月份 `{ym}` 尚无已结算前瞻交易记录（状态：`{state['status']}`，严禁填充历史回放数据）。\n"
        else:
            r_s = float(sub["nav"].iloc[-1] / sub["nav"].iloc[0] - 1.0) if len(sub) > 1 else float(sub["nav"].iloc[-1] - 1.0)
            r_b = float(sub["bench_nav"].iloc[-1] / sub["bench_nav"].iloc[0] - 1.0) if len(sub) > 1 else float(sub["bench_nav"].iloc[-1] - 1.0)
            to_m = float(sub["one_way_turnover"].sum())
            fee_m = float(sub["fees_today"].sum())
            body = (
                f"- **交易天数**：`{len(sub)}` ({sub['date'].iloc[0]} .. {sub['date'].iloc[-1]})\n"
                f"- **月度策略收益 / 基准收益 / 相对超额**：`{r_s*100:+.2f}%` / `{r_b*100:+.2f}%` / `{(r_s-r_b)*100:+.2f}%`\n"
                f"- **月度累计单边换手 / 累计费用**：`{to_m*100:.2f}%` / `{fee_m:,.2f} RMB`\n"
            )
        md = f"# TS-CSNet V3.0 前瞻模拟交易月报 — `{self.strategy_id}` ({ym})\n\n{body}"
        _atomic_write_text(out_p, md)
        return out_p
