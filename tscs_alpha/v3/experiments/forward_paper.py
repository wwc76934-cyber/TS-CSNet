"""True Forward Paper Trading Protocol & Tamper-Evident Commitment Ledger (TS-T07 H3).

Strictly separated from legacy `HISTORICAL_REPLAY` ledgers (outputs/paper_trading/v1 & v2 are NEVER modified!):
  * record_type is ALWAYS `"FORWARD_PAPER_V3"`.
  * Pre-open commitment: before next trading day open, freezes:
      - strategy_version & config_hash
      - signal_date & scheduled_exec_date & wall_clock_committed_at
      - input_data_snapshot_sha256
      - predictions_sha256 & archived predictions CSV
      - target_weights_sha256 & archived target weights CSV
      - hash-chained `entry_sha256 = sha256(prev_entry_sha256 + canonical_payload)` in append-only JSONL!
  * Any silent edit to a historical commitment breaks `verify_commitment_chain()`!
  * Next-open execution matches pending commitments against next trading day's actual open prices,
    deducts actual fees, verifies strict capital conservation, marks EOD NAV vs H00905, and computes
    same-date paired comparison across multiple candidate strategies (e.g., B0 vs B0-Prime).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


RECORD_TYPE_FORWARD_V3 = "FORWARD_PAPER_V3"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))


@dataclass
class ForwardCommitment:
    strategy_id: str
    strategy_version: str
    config_hash: str
    git_commit: str
    signal_date: str
    scheduled_exec_date: str
    committed_at_bj: str
    record_type: str
    input_snapshot_sha256: str
    predictions_sha256: str
    target_weights_sha256: str
    n_target_stocks: int
    target_weight_sum: float
    prev_chain_hash: str
    entry_chain_hash: str


class ForwardPaperLedger:
    """Append-only, hash-chained Forward Paper Trading ledger (isolated under outputs/paper_trading/v3_forward/)."""

    def __init__(self, root_dir: Path, strategy_id: str) -> None:
        self.root = Path(root_dir) / strategy_id
        self.strategy_id = strategy_id
        self.snapshots_dir = self.root / "snapshots"
        self.commit_log = self.root / "commitments.jsonl"
        self.nav_csv = self.root / "daily_nav.csv"
        self.state_json = self.root / "account_state.json"
        self.trades_csv = self.root / "trades.csv"

    def initialize(
        self,
        strategy_version: str,
        config: Dict[str, Any],
        git_commit: str,
        initial_capital: float = 1_000_000.0,
    ) -> Dict[str, Any]:
        """Freeze initial forward paper account configuration (fails if already initialized with different config!)."""
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        cfg_hash = _sha256_json(config)
        meta_path = self.root / "strategy_manifest.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("config_hash") != cfg_hash:
                raise RuntimeError(f"Strategy {self.strategy_id} already frozen with different config_hash!")
            return old

        manifest = {
            "strategy_id": self.strategy_id,
            "strategy_version": strategy_version,
            "record_type": RECORD_TYPE_FORWARD_V3,
            "config_hash": cfg_hash,
            "config": config,
            "git_commit": git_commit,
            "initial_capital": float(initial_capital),
            "created_at_bj": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": "FROZEN_AWAITING_FORWARD_TRADING",
            "note": "Zero historical replay records permitted in this ledger.",
        }
        tmp = meta_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, meta_path)

        state = {
            "strategy_id": self.strategy_id,
            "record_type": RECORD_TYPE_FORWARD_V3,
            "initial_capital": float(initial_capital),
            "cash": float(initial_capital),
            "positions": {},  # code -> {"shares": float, "avg_cost": float, "last_price": float}
            "total_equity": float(initial_capital),
            "nav": 1.0,
            "bench_base_close": None,
            "bench_nav": 1.0,
            "cumulative_fees": 0.0,
            "last_exec_date": None,
            "last_val_date": None,
        }
        self._write_state(state)
        return manifest

    def _write_state(self, state: Dict[str, Any]) -> None:
        tmp = self.state_json.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_json)

    def _last_chain_hash(self) -> str:
        if not self.commit_log.exists():
            return "GENESIS_TSCS_V3_FORWARD"
        lines = [ln for ln in self.commit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return "GENESIS_TSCS_V3_FORWARD"
        return str(json.loads(lines[-1])["entry_chain_hash"])

    def commit_rebalance_signal(
        self,
        signal_date: str,
        scheduled_exec_date: str,
        predictions_df: pd.DataFrame,
        target_weights: Mapping[str, float],
        input_snapshot_meta: Dict[str, Any],
        git_commit: str,
    ) -> ForwardCommitment:
        """Archive pre-open predictions + target weights and append tamper-evident hash-chain record."""
        if signal_date >= scheduled_exec_date:
            raise ValueError(f"Strict causal rule violated: signal_date {signal_date} >= scheduled_exec_date {scheduled_exec_date}")

        manifest = json.loads((self.root / "strategy_manifest.json").read_text(encoding="utf-8"))
        # Prevent silent overwrite of an already committed signal_date!
        snap_dir = self.snapshots_dir / signal_date
        if snap_dir.exists():
            raise RuntimeError(f"Commitment for signal_date={signal_date} already exists; silent overwrite forbidden!")
        snap_dir.mkdir(parents=True, exist_ok=False)

        pred_path = snap_dir / "predictions.csv"
        predictions_df.sort_values(list(predictions_df.columns[:1])).to_csv(pred_path, index=False)
        pred_sha = _sha256_bytes(pred_path.read_bytes())

        tgt_rows = [{"code": str(k), "target_weight": float(v)} for k, v in sorted(target_weights.items()) if float(v) > 1e-12]
        tgt_path = snap_dir / "target_weights.csv"
        pd.DataFrame(tgt_rows).to_csv(tgt_path, index=False)
        tgt_sha = _sha256_bytes(tgt_path.read_bytes())

        snap_meta_path = snap_dir / "input_snapshot.json"
        snap_meta_path.write_text(json.dumps(input_snapshot_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        snap_sha = _sha256_bytes(snap_meta_path.read_bytes())

        prev_hash = self._last_chain_hash()
        payload = {
            "strategy_id": self.strategy_id,
            "strategy_version": manifest["strategy_version"],
            "config_hash": manifest["config_hash"],
            "git_commit": git_commit,
            "signal_date": signal_date,
            "scheduled_exec_date": scheduled_exec_date,
            "committed_at_bj": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "record_type": RECORD_TYPE_FORWARD_V3,
            "input_snapshot_sha256": snap_sha,
            "predictions_sha256": pred_sha,
            "target_weights_sha256": tgt_sha,
            "n_target_stocks": len(tgt_rows),
            "target_weight_sum": round(sum(r["target_weight"] for r in tgt_rows), 8),
            "prev_chain_hash": prev_hash,
        }
        entry_hash = _sha256_json(payload)
        payload["entry_chain_hash"] = entry_hash

        with self.commit_log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return ForwardCommitment(**payload)

    def verify_commitment_chain(self) -> Dict[str, Any]:
        """Independently verify hash chain and every archived file's SHA-256 fingerprint."""
        if not self.commit_log.exists():
            return {"valid": True, "n_commitments": 0, "errors": []}
        lines = [ln for ln in self.commit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        prev = "GENESIS_TSCS_V3_FORWARD"
        errors: List[str] = []
        for idx, line in enumerate(lines):
            rec = json.loads(line)
            if rec.get("record_type") != RECORD_TYPE_FORWARD_V3:
                errors.append(f"entry {idx}: invalid record_type {rec.get('record_type')}")
            if rec.get("prev_chain_hash") != prev:
                errors.append(f"entry {idx}: broken prev_chain_hash")
            check_payload = {k: v for k, v in rec.items() if k != "entry_chain_hash"}
            expected_h = _sha256_json(check_payload)
            if rec.get("entry_chain_hash") != expected_h:
                errors.append(f"entry {idx}: tampered entry_chain_hash")
            sdir = self.snapshots_dir / str(rec["signal_date"])
            for fn, key in (("predictions.csv", "predictions_sha256"),
                            ("target_weights.csv", "target_weights_sha256"),
                            ("input_snapshot.json", "input_snapshot_sha256")):
                fp = sdir / fn
                if not fp.exists() or _sha256_bytes(fp.read_bytes()) != rec.get(key):
                    errors.append(f"entry {idx}: tampered or missing {fn}")
            prev = str(rec.get("entry_chain_hash"))
        return {"valid": len(errors) == 0, "n_commitments": len(lines), "errors": errors}

    def execute_committed_rebalance_at_open(
        self,
        signal_date: str,
        exec_date: str,
        open_prices: Mapping[str, float],
        close_prices: Mapping[str, float],
        can_buy_open: Mapping[str, bool],
        can_sell_open: Mapping[str, bool],
        bench_close: float,
        buy_fee_rate: float = 0.0010,
        sell_fee_rate: float = 0.0015,
    ) -> Dict[str, Any]:
        """Match a frozen pre-open commitment against next-day open prices with strict capital conservation."""
        ver = self.verify_commitment_chain()
        if not ver["valid"]:
            raise RuntimeError(f"Refusing execution on corrupted ledger: {ver['errors']}")

        state = json.loads(self.state_json.read_text(encoding="utf-8"))
        tgt_df = pd.read_csv(self.snapshots_dir / signal_date / "target_weights.csv", dtype={"code": str})
        target_w = {str(r["code"]): float(r["target_weight"]) for _, r in tgt_df.iterrows()}

        positions: Dict[str, Dict[str, float]] = state["positions"]
        cash = float(state["cash"])

        # Mark existing positions at exec_date open
        val_open: Dict[str, float] = {}
        for code, p in positions.items():
            px = float(open_prices.get(code, p["last_price"]))
            val_open[code] = float(p["shares"]) * px
        nav_open = cash + sum(val_open.values())

        # Partition locked vs tradable
        locked = {c: val_open[c] for c in positions if not bool(can_sell_open.get(c, True))}
        locked_tot = sum(locked.values())
        free_tgt = {c: w for c, w in target_w.items() if c not in locked and w > 0}
        free_wsum = sum(free_tgt.values())
        budget = max(nav_open - locked_tot, 0.0) * min(1.0, sum(target_w.values()))
        target_val = dict(locked)
        if free_wsum > 1e-12 and budget > 0:
            for c, w in free_tgt.items():
                target_val[c] = budget * (w / free_wsum)

        # Sells first
        total_sell = 0.0
        desired_buy: Dict[str, float] = {}
        trades: List[Dict[str, Any]] = []
        new_pos: Dict[str, Dict[str, float]] = {}

        for code in sorted(set(positions) | set(target_val)):
            cv = val_open.get(code, 0.0)
            tv = target_val.get(code, 0.0)
            px = float(open_prices.get(code, positions[code]["last_price"] if code in positions else 0.0))
            if code in locked:
                new_pos[code] = dict(positions[code], last_price=px)
                continue
            if tv < cv - 1e-8:
                sell_amt = cv - tv
                total_sell += sell_amt
                fee = sell_amt * sell_fee_rate
                trades.append({"exec_date": exec_date, "signal_date": signal_date, "code": code, "side": "SELL", "price": px, "gross_amt": sell_amt, "fee": fee, "record_type": RECORD_TYPE_FORWARD_V3})
                if tv > 1e-6 and px > 0:
                    new_pos[code] = {"shares": tv / px, "avg_cost": positions[code]["avg_cost"], "last_price": px}
            elif tv > cv + 1e-8:
                if bool(can_buy_open.get(code, True)) and px > 0:
                    desired_buy[code] = tv - cv
                if cv > 1e-6:
                    new_pos[code] = dict(positions[code], last_price=px)
            elif cv > 1e-6:
                new_pos[code] = dict(positions[code], last_price=px)

        sell_fee = total_sell * sell_fee_rate
        avail_cash = cash + total_sell - sell_fee
        tot_des_buy = sum(desired_buy.values())
        total_buy = 0.0
        buy_fee = 0.0
        if tot_des_buy > 0 and avail_cash > 0:
            scale = min(1.0, (avail_cash / (1.0 + buy_fee_rate)) / tot_des_buy)
            for code, req_b in desired_buy.items():
                eb = req_b * scale
                px = float(open_prices[code])
                sh_add = eb / px
                fee = eb * buy_fee_rate
                total_buy += eb
                buy_fee += fee
                if code in new_pos:
                    old_sh = new_pos[code]["shares"]
                    new_sh = old_sh + sh_add
                    new_pos[code]["avg_cost"] = (old_sh * new_pos[code]["avg_cost"] + eb + fee) / new_sh
                    new_pos[code]["shares"] = new_sh
                else:
                    new_pos[code] = {"shares": sh_add, "avg_cost": (eb + fee) / sh_add, "last_price": px}
                trades.append({"exec_date": exec_date, "signal_date": signal_date, "code": code, "side": "BUY", "price": px, "gross_amt": eb, "fee": fee, "record_type": RECORD_TYPE_FORWARD_V3})
            cash = max(0.0, avail_cash - total_buy - buy_fee)
        else:
            cash = avail_cash

        # Strict capital conservation check at open
        post_open_eq = cash + sum(p["shares"] * float(open_prices.get(c, p["last_price"])) for c, p in new_pos.items())
        cap_err = abs(post_open_eq - (nav_open - sell_fee - buy_fee))
        if cap_err > 1e-5:
            raise AssertionError(f"Forward paper capital conservation violated: err={cap_err}")

        # Mark close
        for c, p in new_pos.items():
            pc = float(close_prices.get(c, p["last_price"]))
            if np.isfinite(pc) and pc > 0:
                p["last_price"] = pc
        eod_eq = cash + sum(p["shares"] * p["last_price"] for p in new_pos.values())
        init_cap = float(state["initial_capital"])
        if state["bench_base_close"] is None:
            state["bench_base_close"] = float(bench_close)
        bench_nav = float(bench_close) / max(float(state["bench_base_close"]), 1e-12)

        state["cash"] = cash
        state["positions"] = new_pos
        state["total_equity"] = eod_eq
        state["nav"] = eod_eq / init_cap
        state["bench_nav"] = bench_nav
        state["cumulative_fees"] = float(state["cumulative_fees"]) + sell_fee + buy_fee
        state["last_exec_date"] = exec_date
        state["last_val_date"] = exec_date
        self._write_state(state)

        # Append NAV & trades
        nav_row = pd.DataFrame([{
            "date": exec_date, "signal_date": signal_date, "total_equity": eod_eq, "cash": cash,
            "nav": state["nav"], "bench_nav": bench_nav, "excess_nav": state["nav"] / bench_nav,
            "one_way_turnover": 0.5 * (total_buy + total_sell) / max(nav_open, 1e-12),
            "fees_today": sell_fee + buy_fee, "n_holdings": len(new_pos),
            "record_type": RECORD_TYPE_FORWARD_V3,
        }])
        nav_row.to_csv(self.nav_csv, mode="a", header=not self.nav_csv.exists(), index=False)
        if trades:
            pd.DataFrame(trades).to_csv(self.trades_csv, mode="a", header=not self.trades_csv.exists(), index=False)
        return {"exec_date": exec_date, "nav": state["nav"], "bench_nav": bench_nav, "cap_err": cap_err, "n_trades": len(trades)}
