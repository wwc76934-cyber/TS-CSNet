"""Atomic multi-file JSON/CSV persistence and crash-recovery store."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .schemas import (
    DAILY_NAV_COLUMNS,
    ORDERS_COLUMNS,
    POSITIONS_COLUMNS,
    POSITIONS_HISTORY_COLUMNS,
    RUN_LOG_COLUMNS,
    SIGNALS_COLUMNS,
    TRADES_COLUMNS,
    AccountState,
    Position,
)


def now_bj_str() -> str:
    """Return local Beijing timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class PaperAccountStore:
    """Manages outputs/paper_trading/v1/ with atomic commits and rollback recovery."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.frozen_dir = self.base_dir / "frozen_plan_20261124"
        self.backup_dir = self.base_dir / ".backup_last"
        self.txn_file = self.base_dir / "txn_state.json"

        self.account_path = self.base_dir / "account.json"
        self.positions_path = self.base_dir / "positions.csv"
        self.positions_history_path = self.base_dir / "positions_history.csv"
        self.orders_path = self.base_dir / "orders.csv"
        self.trades_path = self.base_dir / "trades.csv"
        self.signals_path = self.base_dir / "signals.csv"
        self.daily_nav_path = self.base_dir / "daily_nav.csv"
        self.run_log_path = self.base_dir / "run_log.csv"
        self.manifest_path = self.base_dir / "manifest.json"

        self._state_files = [
            self.account_path,
            self.positions_path,
            self.positions_history_path,
            self.orders_path,
            self.trades_path,
            self.signals_path,
            self.daily_nav_path,
        ]

    def ensure_initialized_dirs(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.frozen_dir.mkdir(parents=True, exist_ok=True)
        self._init_empty_csvs()

    def _init_empty_csvs(self) -> None:
        schema_map = {
            self.positions_path: POSITIONS_COLUMNS,
            self.positions_history_path: POSITIONS_HISTORY_COLUMNS,
            self.orders_path: ORDERS_COLUMNS,
            self.trades_path: TRADES_COLUMNS,
            self.signals_path: SIGNALS_COLUMNS,
            self.daily_nav_path: DAILY_NAV_COLUMNS,
            self.run_log_path: RUN_LOG_COLUMNS,
        }
        for path, cols in schema_map.items():
            if not path.exists():
                pd.DataFrame(columns=cols).to_csv(path, index=False, encoding="utf-8-sig")

    def recover_if_needed(self) -> bool:
        """If previous transaction aborted mid-commit, restore consistent backup."""
        if not self.txn_file.exists():
            return False
        try:
            txn = json.loads(self.txn_file.read_text(encoding="utf-8"))
        except Exception:
            txn = {"status": "CORRUPT"}

        if txn.get("status") != "IN_PROGRESS":
            return False

        # Remove any stray .tmp files
        for tmp in self.base_dir.glob("*.tmp"):
            try:
                tmp.unlink()
            except OSError:
                pass

        if self.backup_dir.exists():
            for f in self._state_files:
                bak = self.backup_dir / f.name
                if bak.exists():
                    shutil.copy2(bak, f)
                elif f.exists() and f.name in txn.get("created_files", []):
                    f.unlink()

        self._write_json_direct(self.txn_file, {"status": "ROLLED_BACK", "recovered_at": now_bj_str()})
        return True

    def exists(self) -> bool:
        self.recover_if_needed()
        return self.account_path.exists()

    def load_account(self) -> AccountState:
        self.recover_if_needed()
        if not self.account_path.exists():
            raise FileNotFoundError(f"Paper account not initialized: {self.account_path}")
        raw = json.loads(self.account_path.read_text(encoding="utf-8"))
        return AccountState.from_dict(raw)

    def load_positions(self) -> Dict[str, Position]:
        self.recover_if_needed()
        if not self.positions_path.exists():
            return {}
        df = pd.read_csv(self.positions_path, dtype={"code": str, "entry_date": str, "last_update_date": str})
        if df.empty:
            return {}
        out: Dict[str, Position] = {}
        for _, row in df.iterrows():
            sh = int(row["shares"])
            if sh <= 0:
                continue
            code = str(row["code"])
            out[code] = Position(
                code=code,
                name=str(row.get("name", "")),
                industry=str(row.get("industry", "其他")),
                shares=sh,
                buy_today_shares=int(row.get("buy_today_shares", 0)),
                avg_cost=float(row["avg_cost"]),
                last_price=float(row["last_price"]),
                market_value=float(row["market_value"]),
                weight=float(row["weight"]),
                unrealized_pnl=float(row["unrealized_pnl"]),
                unrealized_pnl_pct=float(row["unrealized_pnl_pct"]),
                entry_date=str(row.get("entry_date", "")),
                last_update_date=str(row.get("last_update_date", "")),
                in_csi500=bool(row.get("in_csi500", True)),
            )
        return out

    def load_csv(self, path: Path, columns: List[str]) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame(columns=columns)
        df = pd.read_csv(path, dtype=str)
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns]

    def load_orders_df(self) -> pd.DataFrame:
        if not self.orders_path.exists():
            return pd.DataFrame(columns=ORDERS_COLUMNS)
        df = pd.read_csv(self.orders_path, dtype={"code": str, "order_id": str, "signal_date": str, "scheduled_exec_date": str, "actual_exec_date": str})
        return df

    def load_trades_df(self) -> pd.DataFrame:
        if not self.trades_path.exists():
            return pd.DataFrame(columns=TRADES_COLUMNS)
        return pd.read_csv(self.trades_path, dtype={"code": str, "trade_id": str, "order_id": str, "trade_date": str, "signal_date": str})

    def load_daily_nav_df(self) -> pd.DataFrame:
        if not self.daily_nav_path.exists():
            return pd.DataFrame(columns=DAILY_NAV_COLUMNS)
        return pd.read_csv(self.daily_nav_path, dtype={"date": str, "data_status": str, "record_type": str})

    def load_signals_df(self) -> pd.DataFrame:
        if not self.signals_path.exists():
            return pd.DataFrame(columns=SIGNALS_COLUMNS)
        return pd.read_csv(self.signals_path, dtype={"signal_date": str, "code": str})

    def load_positions_history_df(self) -> pd.DataFrame:
        if not self.positions_history_path.exists():
            return pd.DataFrame(columns=POSITIONS_HISTORY_COLUMNS)
        return pd.read_csv(self.positions_history_path, dtype={"date": str, "code": str})

    @staticmethod
    def validate_invariants(account: AccountState, positions: Dict[str, Position]) -> None:
        if account.cash < -1e-6:
            raise ValueError(f"Negative cash detected: {account.cash:.4f}")
        stock_mv = 0.0
        for code, p in positions.items():
            if p.shares < 0:
                raise ValueError(f"Negative shares for {code}: {p.shares}")
            if p.buy_today_shares < 0 or p.buy_today_shares > p.shares:
                raise ValueError(f"Invalid buy_today_shares for {code}: {p.buy_today_shares}/{p.shares}")
            if p.last_price <= 0 or not pd.notna(p.last_price):
                raise ValueError(f"Invalid last_price for {code}: {p.last_price}")
            stock_mv += p.shares * p.last_price
        if abs(stock_mv - account.stock_market_value) > 1e-2:
            raise ValueError(f"Stock MV mismatch: computed={stock_mv:.2f} vs account={account.stock_market_value:.2f}")
        if abs(account.cash + account.stock_market_value - account.total_equity) > 1e-2:
            raise ValueError(
                f"Equity reconciliation error: cash({account.cash:.2f}) + mv({account.stock_market_value:.2f}) != eq({account.total_equity:.2f})"
            )

    @staticmethod
    def _write_json_direct(path: Path, data: Dict[str, Any]) -> None:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def commit_transaction(
        self,
        account: Optional[AccountState] = None,
        positions: Optional[Dict[str, Position]] = None,
        orders_df: Optional[pd.DataFrame] = None,
        trades_df: Optional[pd.DataFrame] = None,
        signals_df: Optional[pd.DataFrame] = None,
        daily_nav_df: Optional[pd.DataFrame] = None,
        positions_history_df: Optional[pd.DataFrame] = None,
        manifest: Optional[Dict[str, Any]] = None,
        simulate_abort_after_account: bool = False,
    ) -> None:
        """Atomically persist all modified state tables with rollback guarantee."""
        self.ensure_initialized_dirs()
        if account is not None and positions is not None:
            self.validate_invariants(account, positions)

        # Backup existing committed files
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        created_files: List[str] = []
        for f in self._state_files:
            if f.exists():
                shutil.copy2(f, self.backup_dir / f.name)
            else:
                created_files.append(f.name)

        self._write_json_direct(
            self.txn_file,
            {"status": "IN_PROGRESS", "started_at": now_bj_str(), "created_files": created_files},
        )

        # Stage .tmp files
        staged: List[tuple[Path, Path]] = []

        def stage_json(target: Path, payload: Dict[str, Any]) -> None:
            tmp = target.with_name(target.name + ".tmp")
            self._write_json_direct(tmp, payload)
            staged.append((tmp, target))

        def stage_df(target: Path, df: pd.DataFrame, cols: List[str]) -> None:
            tmp = target.with_name(target.name + ".tmp")
            out = df.copy()
            for c in cols:
                if c not in out.columns:
                    out[c] = ""
            out[cols].to_csv(tmp, index=False, encoding="utf-8-sig")
            staged.append((tmp, target))

        if account is not None:
            stage_json(self.account_path, account.to_dict())
        if positions is not None:
            pos_rows = [p.to_dict() for p in sorted(positions.values(), key=lambda x: (-x.weight, x.code))]
            pos_df = pd.DataFrame(pos_rows, columns=POSITIONS_COLUMNS) if pos_rows else pd.DataFrame(columns=POSITIONS_COLUMNS)
            stage_df(self.positions_path, pos_df, POSITIONS_COLUMNS)
        if orders_df is not None:
            stage_df(self.orders_path, orders_df, ORDERS_COLUMNS)
        if trades_df is not None:
            stage_df(self.trades_path, trades_df, TRADES_COLUMNS)
        if signals_df is not None:
            stage_df(self.signals_path, signals_df, SIGNALS_COLUMNS)
        if daily_nav_df is not None:
            stage_df(self.daily_nav_path, daily_nav_df, DAILY_NAV_COLUMNS)
        if positions_history_df is not None:
            stage_df(self.positions_history_path, positions_history_df, POSITIONS_HISTORY_COLUMNS)
        if manifest is not None:
            stage_json(self.manifest_path, manifest)

        for idx, (tmp, target) in enumerate(staged):
            os.replace(tmp, target)
            if simulate_abort_after_account and idx == 0:
                raise RuntimeError("Simulated mid-transaction crash after writing account.json")

        self._write_json_direct(self.txn_file, {"status": "COMMITTED", "committed_at": now_bj_str()})

    def append_run_log(
        self,
        command: str,
        target_date: str,
        data_latest_date: str,
        status: str,
        record_type: str,
        message: str,
    ) -> None:
        self.ensure_initialized_dirs()
        ts = now_bj_str()
        run_id = f"{ts.replace('-', '').replace(':', '').replace(' ', '_')}_{command}"
        existing = pd.read_csv(self.run_log_path) if self.run_log_path.exists() else pd.DataFrame(columns=RUN_LOG_COLUMNS)
        new_row = pd.DataFrame([{
            "run_id": run_id,
            "timestamp": ts,
            "command": command,
            "target_date": target_date,
            "data_latest_date": data_latest_date,
            "status": status,
            "record_type": record_type,
            "message": message,
        }], columns=RUN_LOG_COLUMNS)
        out = pd.concat([existing, new_row], ignore_index=True)
        tmp = self.run_log_path.with_name(self.run_log_path.name + ".tmp")
        out.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, self.run_log_path)

    def save_manifest(self, manifest: Dict[str, Any]) -> None:
        self.ensure_initialized_dirs()
        tmp = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        self._write_json_direct(tmp, manifest)
        os.replace(tmp, self.manifest_path)

    def load_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))
