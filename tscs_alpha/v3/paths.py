"""Path resolution helpers for TS-CSNet V3.0 (TS-T07+).

Guarantees strict isolation:
  * Read-only historical assets (V2 panels, frozen scores, T06 raw caches) resolve
    from PROJECT_ROOT first and fall back to TSCS_MAIN_REPO (default D:\\QuantProjects\\tscs-alpha)
    when running inside a clean git worktree.
  * All new TS-T07 outputs and data layers write strictly under PROJECT_ROOT so
    V2.0 and TS-T06 original files, caches, and ledgers are never overwritten.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
MAIN_REPO_FALLBACK: Path = Path(os.environ.get("TSCS_MAIN_REPO", r"D:\QuantProjects\tscs-alpha"))


def resolve_readonly(rel_path: Union[str, Path]) -> Path:
    """Resolve an existing read-only path from PROJECT_ROOT or MAIN_REPO_FALLBACK."""
    rel = Path(rel_path)
    if rel.is_absolute():
        return rel
    p_local = PROJECT_ROOT / rel
    if p_local.exists():
        return p_local
    p_main = MAIN_REPO_FALLBACK / rel
    if p_main.exists():
        return p_main
    return p_local


def t07_out_dir(*parts: str) -> Path:
    """Writable output directory under outputs/v3_research/t07/."""
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t07"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t07_data_dir(*parts: str) -> Path:
    """Writable gitignored data directory under data/text_t07/."""
    p = PROJECT_ROOT / "data" / "text_t07"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t08_out_dir(*parts: str) -> Path:
    """Writable output directory under outputs/v3_research/t08/."""
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t08"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t08_data_dir(*parts: str) -> Path:
    """Writable gitignored data directory under data/text_t08/."""
    p = PROJECT_ROOT / "data" / "text_t08"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t08_colab_upload_dev_dir(*parts: str) -> Path:
    """Canonical strictly DEV-only Colab upload pack directory under data/text_t08/colab_upload_dev/."""
    return t08_data_dir("colab_upload_dev", *parts)


def t08_colab_imported_dir(*parts: str) -> Path:
    """Canonical unified local import root for verified Colab GPU outputs."""
    return t08_data_dir("colab_imported", *parts)


def t08_fundamentals_dir(*parts: str) -> Path:
    """Writable gitignored fundamentals directory under data/fundamentals_t08/."""
    p = PROJECT_ROOT / "data" / "fundamentals_t08"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t09_out_dir(*parts: str) -> Path:
    """Writable output directory under outputs/v3_research/t09/."""
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t09"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t09_data_dir(*parts: str) -> Path:
    """Writable gitignored data directory under data/text_t09/."""
    p = PROJECT_ROOT / "data" / "text_t09"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t09_colab_upload_dev_dir(*parts: str) -> Path:
    """Canonical strictly DEV-only Colab upload pack directory under data/text_t09/colab_upload_dev/."""
    return t09_data_dir("colab_upload_dev", *parts)


def t09_colab_imported_dir(*parts: str) -> Path:
    """Canonical unified local import root for verified TS-T09 Colab GPU outputs."""
    return t09_data_dir("colab_imported", *parts)


def t10_out_dir(*parts: str) -> Path:
    """Writable output directory under outputs/v3_research/t10/."""
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t10"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t10_data_dir(*parts: str) -> Path:
    """Writable gitignored data directory under data/text_t10/."""
    p = PROJECT_ROOT / "data" / "text_t10"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t10_colab_upload_dev_dir(*parts: str) -> Path:
    """Canonical strictly DEV-only Colab upload pack directory under data/text_t10/colab_upload_dev/."""
    return t10_data_dir("colab_upload_dev", *parts)


def t10_colab_imported_dir(*parts: str) -> Path:
    """Canonical unified local import root for verified TS-T10 Colab GPU outputs."""
    return t10_data_dir("colab_imported", *parts)


def t11_out_dir(*parts: str) -> Path:
    """Writable output directory under outputs/v3_research/t11/."""
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t11"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t11_data_dir(*parts: str) -> Path:
    """Writable gitignored data directory under data/text_t11/."""
    p = PROJECT_ROOT / "data" / "text_t11"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t11_colab_upload_dev_dir(*parts: str) -> Path:
    """Canonical strictly DEV-only Colab upload pack directory under data/text_t11/colab_upload_dev/."""
    return t11_data_dir("colab_upload_dev", *parts)


def t11_colab_imported_dir(*parts: str) -> Path:
    """Canonical unified local import root for verified TS-T11 Colab GPU outputs."""
    return t11_data_dir("colab_imported", *parts)


def t12_out_dir(*parts: str) -> Path:
    """Writable output directory under outputs/v3_research/t12/."""
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t12"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t12_data_dir(*parts: str) -> Path:
    """Writable gitignored data directory under data/text_t12/."""
    p = PROJECT_ROOT / "data" / "text_t12"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t13_out_dir(*parts: str) -> Path:
    """Writable output directory under outputs/v3_research/t13/."""
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t13"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def t13_data_dir(*parts: str) -> Path:
    """Writable gitignored data directory under data/t13_isolated/."""
    p = PROJECT_ROOT / "data" / "t13_isolated"
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def panel_13y_path() -> Path:
    return resolve_readonly("outputs/v2_research/b_extended/panel_extended_2009_2025.npz")


def panel_2026_path() -> Path:
    return resolve_readonly("outputs/v2_research/holdout_2026/panel_holdout_2026.npz")


def scores_a1_13y_path() -> Path:
    return resolve_readonly("outputs/v2_research/t04b_v2_upgrade/res_label_oos_scores_13y.npz")


def scores_a1_2026_path() -> Path:
    return resolve_readonly("outputs/v2_research/t04b_v2_upgrade/res_label_oos_scores_2026.npz")


def scores_a0_13y_path() -> Path:
    return resolve_readonly("outputs/v2_research/t03_ablation/frozen_alpha_oos_scores.npz")


def scores_a0_2026_path() -> Path:
    return resolve_readonly("outputs/v2_research/t04b_v2_upgrade/a0_oos_scores_2026.npz")


def v2_extended_data_dir() -> Path:
    return resolve_readonly("data/v2_extended")


def t06_raw_text_dir() -> Path:
    return resolve_readonly("data/text")
