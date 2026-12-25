"""Deep risk disclosure taxonomy, PDF extraction & tail-risk analysis (TS-T08-H)."""

from .risk_analyzer import (
    RISK_CATEGORIES,
    classify_risk_announcement,
    assign_risk_novelty_causal,
    extract_monetary_amounts_rmb,
    extract_risk_pdf_signals,
    compute_causal_risk_severity,
)

__all__ = [
    "RISK_CATEGORIES",
    "classify_risk_announcement",
    "assign_risk_novelty_causal",
    "extract_monetary_amounts_rmb",
    "extract_risk_pdf_signals",
    "compute_causal_risk_severity",
]
