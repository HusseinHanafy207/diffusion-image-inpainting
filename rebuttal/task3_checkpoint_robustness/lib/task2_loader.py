"""Load and validate Task 2 epoch-30 T=250 reference results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rebuttal.task2_respaced.lib.stats import (
    CRS,
    INPUT_COLS,
    METRICS,
    MODELS,
    RS,
    discover_task2_csvs,
    load_task2_csv,
)
from rebuttal.task3_checkpoint_robustness.lib.protocol import resolve_task2_runs_dir


def load_task2_grid(task2_results_dir: str | Path) -> dict[tuple[str, float, int], pd.DataFrame]:
    runs_dir = resolve_task2_runs_dir(task2_results_dir)
    csv_map = discover_task2_csvs(runs_dir)
    expected = {(m, cr, r) for m in MODELS for cr in CRS for r in RS}
    missing = sorted(expected - set(csv_map))
    if missing:
        raise FileNotFoundError(
            f"Task 2 grid incomplete under {runs_dir}: missing {missing}"
        )
    data = {k: load_task2_csv(p) for k, p in csv_map.items()}
    for key, df in data.items():
        if df["dataset_index"].nunique() != 32:
            raise ValueError(f"{key}: expected 32 unique dataset_index values")
        if "mask_sha256" not in df.columns:
            raise ValueError(f"{key}: missing mask_sha256 column")
    return data


def validate_task2_reference(task2_results_dir: str | Path) -> dict:
    data = load_task2_grid(task2_results_dir)
    return {
        "ok": True,
        "n_configs": len(data),
        "n_rows_each": 32,
        "metrics": list(METRICS),
        "input_cols": list(INPUT_COLS),
        "runs_dir": str(resolve_task2_runs_dir(task2_results_dir)),
    }


def align_on_identity(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align two config tables by dataset_index + mask_sha256 (not row order)."""
    keys = ["dataset_index", "mask_sha256"]
    for k in keys:
        if k not in left.columns or k not in right.columns:
            raise ValueError(f"both frames need {k} for identity alignment")
    merged = left.merge(
        right,
        on=keys,
        suffixes=("_l", "_r"),
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != 32:
        raise ValueError(
            f"identity alignment produced {len(merged)} rows (expected 32); "
            "dataset_index/mask mismatch between Task 2 and Task 3"
        )
    use_cols = cols or (INPUT_COLS + METRICS)
    left_out = pd.DataFrame({c: merged[f"{c}_l"] for c in use_cols if f"{c}_l" in merged})
    right_out = pd.DataFrame({c: merged[f"{c}_r"] for c in use_cols if f"{c}_r" in merged})
    left_out["dataset_index"] = merged["dataset_index"].to_numpy()
    right_out["dataset_index"] = merged["dataset_index"].to_numpy()
    left_out["mask_sha256"] = merged["mask_sha256"].to_numpy()
    right_out["mask_sha256"] = merged["mask_sha256"].to_numpy()
    return left_out, right_out
