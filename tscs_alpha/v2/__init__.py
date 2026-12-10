"""TS-CSNet V2.0 Research Core (TS-T02..TS-T05)."""

from .backtest import (
    V2BacktestResult,
    WeightFn,
    evaluate_signal_ic_v2,
    get_oos_rebalance_indices_v2,
    make_equal_weight_fn,
    make_soft_tilt_weight_fn,
    run_v2_backtest,
)
from .config import V2ResearchConfig
from .panel import V2PanelData, build_v2_panel, compute_board_price_limits, load_v2_panel
from .portfolio import (
    QPResult,
    compute_base_weights,
    estimate_pit_covariance,
    estimate_pit_stock_betas,
    make_base_only_weight_fn,
    make_qp_weight_fn,
    make_soft_tilt_v2_weight_fn,
    solve_alpha_risk_cost_qp,
    standardize_scores,
)
from .trainer import (
    V2ModelRunResult,
    compute_rolling_splits_v2,
    extract_cross_section_features,
    run_neural_rolling_v2,
    run_ridge_rolling_v2,
)

__all__ = [
    "V2ResearchConfig",
    "V2PanelData",
    "build_v2_panel",
    "load_v2_panel",
    "compute_board_price_limits",
    "V2ModelRunResult",
    "compute_rolling_splits_v2",
    "extract_cross_section_features",
    "run_ridge_rolling_v2",
    "run_neural_rolling_v2",
    "V2BacktestResult",
    "WeightFn",
    "get_oos_rebalance_indices_v2",
    "evaluate_signal_ic_v2",
    "make_equal_weight_fn",
    "make_soft_tilt_weight_fn",
    "run_v2_backtest",
    "QPResult",
    "compute_base_weights",
    "estimate_pit_covariance",
    "estimate_pit_stock_betas",
    "make_base_only_weight_fn",
    "make_qp_weight_fn",
    "make_soft_tilt_v2_weight_fn",
    "solve_alpha_risk_cost_qp",
    "standardize_scores",
]
