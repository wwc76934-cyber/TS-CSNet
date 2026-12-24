"""Independent evaluation utilities for the TS-T06 audit (written without reusing V2 metric code)."""

from .metrics import (
    block_bootstrap_mean_ci,
    newey_west_t,
    perf_slice,
    rank_ic,
    simple_execution_engine,
)

__all__ = [
    "block_bootstrap_mean_ci",
    "newey_west_t",
    "perf_slice",
    "rank_ic",
    "simple_execution_engine",
]
