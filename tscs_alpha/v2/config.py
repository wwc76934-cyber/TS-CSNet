"""Central configuration for TS-CSNet V2.0 Long-Horizon Research (TS-T02 .. TS-T05)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class V2ResearchConfig:
    # Version & Lineage
    version_tag: str = "B-Clean"
    project_root: Path = Path(r"D:\QuantProjects\tscs-alpha")
    source_data_dir: Path = Path(r"D:\QuantProjects\csi500-alpha\data\raw")
    industry_map_path: Path = Path(r"D:\QuantProjects\dfl-csi-alpha\data\incremental\industry_map.parquet")
    cache_path: Path = Path(r"D:\QuantProjects\tscs-alpha\outputs\v2_research\b_clean\panel_b_clean.npz")
    output_dir: Path = Path(r"D:\QuantProjects\tscs-alpha\outputs\v2_research\b_clean")
    max_signal_date: str = "2025-12-31"

    # Features (6 daily sequence channels + 8 pure-PIT static features)
    seq_len: int = 20
    seq_features: Tuple[str, ...] = (
        "ret_1d",
        "gap_oc",
        "log_hl",
        "close_pos",
        "log_turn",
        "amt_ratio",
    )
    static_features: Tuple[str, ...] = (
        "ep_ttm",
        "bp_mrq",
        "roe_ttm",
        "roe_chg_60d",
        "log_float_mv",
        "mom_60d",
        "vol_60d",
        "turn_cv_20d",
    )
    # Optional feature subset indices for TS-T03 ablation experiments (None = use all)
    seq_feature_indices: Optional[Tuple[int, ...]] = None
    stat_feature_indices: Optional[Tuple[int, ...]] = None
    # Training target mode: "raw" (original) or "residual_ind_mv_vol_beta" (double-orthogonalized residual label)
    target_mode: str = "raw"

    # Horizon & Rolling Protocol
    horizon_steps: int = 2
    rebalance_stride: int = 2
    test_years: Tuple[int, ...] = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)
    dev_years: Tuple[int, ...] = (2017, 2018, 2019, 2020, 2021, 2022)
    confirm_years: Tuple[int, ...] = (2023, 2024, 2025)
    holdout_label: str = "2026_isolated_partially_touched_by_v1_paper_from_20261124"
    train_years_window: int = 3
    val_weeks: int = 24

    # Integrity Switches (all True by default for V2 / B-Clean)
    strip_weekend_calendar: bool = True
    ffill_suspended_valuation_limit: int = 20
    strict_open_tradability: bool = True
    accurate_board_limits: bool = True
    separate_attention_mask: bool = True
    strict_purge_lt: bool = True
    no_open_lookahead_redistribution: bool = True
    ridge_match_neural_budget: bool = False

    # Model Hyperparameters (frozen V1 architecture defaults)
    hidden_dim: int = 32
    num_heads: int = 2
    dropout: float = 0.15
    ranknet_weight: float = 0.5
    ranknet_pairs: int = 2048
    lr: float = 2.5e-3
    weight_decay: float = 1e-2
    epochs: int = 20
    patience: int = 5
    grad_accum_dates: int = 4
    grad_clip: float = 1.0
    seeds: Tuple[int, ...] = (42, 102, 202)
    ridge_alpha: float = 500.0

    # Portfolio & Transaction Costs (frozen V1 defaults)
    top_k: int = 50
    hold_buffer: int = 100
    signal_ema_alpha: float = 0.5
    buy_fee_rate: float = 0.0010
    sell_fee_before_stamp_cut: float = 0.0020
    sell_fee_after_stamp_cut: float = 0.0015
    stamp_cut_date: str = "2023-08-28"
    stress_single_side_fee: float = 0.0020

    model_names: Tuple[str, ...] = (
        "M1_Ridge",
        "M2_MLP_MSE",
        "M3_GRU_MSE",
        "M4_GRU_ICRank",
        "M5_TSCSNet",
    )

    def config_hash(self) -> str:
        payload: Dict[str, Any] = {}
        for k, v in asdict(self).items():
            if k in ("output_dir", "cache_path"):
                continue
            if k == "target_mode" and v == "raw":
                continue
            payload[k] = str(v) if isinstance(v, Path) else v
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
