"""Task 3 statistics: epoch-40 vs Task 2 epoch-30 T=250."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rebuttal.task2_respaced.lib.stats import (
    CRS,
    INPUT_COLS,
    METRICS,
    MODELS,
    RS,
    holm_adjust,
    interaction_contrast,
    load_task2_csv,
    paired_contrast,
    verify_input_metric_agreement,
)
from rebuttal.task3_checkpoint_robustness.lib.task2_loader import (
    align_on_identity,
    load_task2_grid,
)

FAMILY_WITHIN = "within_model_epoch40"  # 8 contrasts per metric
FAMILY_INTER40 = "interaction_epoch40"  # 4 comparisons per metric
FAMILY_DDIFF = "interaction_D40_minus_D30"  # 4 comparisons per metric
FAMILY_ABS = "absolute_epoch40_minus_epoch30"  # 12 comparisons per metric


def discover_task3_csvs(runs_dir: Path) -> dict[tuple[str, float, int], Path]:
    out: dict[tuple[str, float, int], Path] = {}
    for csv_path in sorted(Path(runs_dir).glob("eval_center_*_epoch_040_*_T250_*/eval_center_*_epoch_040_*_T250_*.csv")):
        name = csv_path.name
        try:
            cr_tag = name.split("_cr")[1][:3]
            cr = float(cr_tag) / 100.0
            r = int(name.split("_j10r")[1].split("_")[0])
            if name.endswith("_uncond.csv"):
                model = "unconditional"
            elif name.endswith("_cond.csv"):
                model = "conditioned"
            else:
                raise ValueError(f"cannot infer model from {name}")
        except (IndexError, ValueError) as exc:
            raise ValueError(f"cannot parse Task 3 csv name: {name}") from exc
        out[(model, cr, r)] = csv_path
    return out


def load_task3_grid(runs_dir: Path) -> dict[tuple[str, float, int], pd.DataFrame]:
    csv_map = discover_task3_csvs(runs_dir)
    expected = {(m, cr, r) for m in MODELS for cr in CRS for r in RS}
    missing = sorted(expected - set(csv_map))
    if missing:
        raise FileNotFoundError(f"Task 3 grid incomplete ({len(csv_map)}/12). Missing: {missing}")
    return {k: load_task2_csv(p) for k, p in csv_map.items()}


def _abs_rows(data: dict[tuple[str, float, int], pd.DataFrame], *, epoch: int) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for cr in CRS:
            for r in RS:
                df = data[(model, cr, r)]
                row = {
                    "epoch": epoch,
                    "model": model,
                    "center_ratio": cr,
                    "r": r,
                    "n": len(df),
                }
                for metric in METRICS:
                    x = df[metric].to_numpy(dtype=np.float64)
                    row[f"{metric}_mean"] = float(np.mean(x))
                    row[f"{metric}_std"] = float(np.std(x, ddof=1))
                    row[f"{metric}_se"] = row[f"{metric}_std"] / np.sqrt(len(x))
                rows.append(row)
    return pd.DataFrame(rows)


def _within_rows(
    data: dict[tuple[str, float, int], pd.DataFrame],
    *,
    epoch: int,
    family: str,
) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for cr in CRS:
            for r_hi in (5, 10):
                for metric in METRICS:
                    a = data[(model, cr, r_hi)][metric].to_numpy(dtype=np.float64)
                    b = data[(model, cr, 1)][metric].to_numpy(dtype=np.float64)
                    # Prefer identity-aligned if both have keys (same config family).
                    left, right = data[(model, cr, r_hi)], data[(model, cr, 1)]
                    if "mask_sha256" in left.columns and "mask_sha256" in right.columns:
                        a_df, b_df = align_on_identity(left, right, cols=[metric])
                        a = a_df[metric].to_numpy(dtype=np.float64)
                        b = b_df[metric].to_numpy(dtype=np.float64)
                    stats_d = paired_contrast(a, b)
                    rows.append(
                        {
                            "family": family,
                            "epoch": epoch,
                            "model": model,
                            "center_ratio": cr,
                            "contrast": f"r{r_hi}-r1",
                            "metric": metric,
                            **stats_d,
                        }
                    )
    df = pd.DataFrame(rows)
    # Holm within each metric: 8 within-model contrasts.
    holm_cols = []
    for metric in METRICS:
        mask = df.metric == metric
        sub = df.loc[mask].copy()
        col = f"p_holm_{family}"
        sub[col] = holm_adjust(sub["p"].tolist())
        holm_cols.append(sub[["model", "center_ratio", "contrast", "metric", col]])
    holm = pd.concat(holm_cols, ignore_index=True)
    return df.merge(holm, on=["model", "center_ratio", "contrast", "metric"], how="left")


def _interaction_rows(
    data: dict[tuple[str, float, int], pd.DataFrame],
    *,
    epoch: int,
    family: str,
) -> tuple[pd.DataFrame, dict[tuple[float, int, str], np.ndarray]]:
    """Return interaction table and per-(cr,r_hi,metric) D vectors (identity-aligned)."""
    rows = []
    d_vectors: dict[tuple[float, int, str], np.ndarray] = {}
    for cr in CRS:
        for r_hi in (5, 10):
            for metric in METRICS:
                c_hi = data[("conditioned", cr, r_hi)]
                c_1 = data[("conditioned", cr, 1)]
                u_hi = data[("unconditional", cr, r_hi)]
                u_1 = data[("unconditional", cr, 1)]
                c_hi_a, c_1_a = align_on_identity(c_hi, c_1, cols=[metric])
                u_hi_a, u_1_a = align_on_identity(u_hi, u_1, cols=[metric])
                # Align conditioned and unconditional on shared identity from c_1 / u_1.
                c_keys = c_1_a[["dataset_index", "mask_sha256"]].assign(
                    c_hi=c_hi_a[metric].to_numpy(),
                    c_1=c_1_a[metric].to_numpy(),
                )
                u_keys = u_1_a[["dataset_index", "mask_sha256"]].assign(
                    u_hi=u_hi_a[metric].to_numpy(),
                    u_1=u_1_a[metric].to_numpy(),
                )
                both = c_keys.merge(
                    u_keys, on=["dataset_index", "mask_sha256"], how="inner", validate="one_to_one"
                )
                if len(both) != 32:
                    raise ValueError(
                        f"cond/uncond identity alignment failed for cr={cr} r={r_hi} "
                        f"metric={metric}: n={len(both)}"
                    )
                both = both.sort_values(["dataset_index", "mask_sha256"]).reset_index(drop=True)
                d_c = both["c_hi"].to_numpy(dtype=np.float64) - both["c_1"].to_numpy(
                    dtype=np.float64
                )
                d_u = both["u_hi"].to_numpy(dtype=np.float64) - both["u_1"].to_numpy(
                    dtype=np.float64
                )
                stats_d = interaction_contrast(d_c, d_u)
                d_vec = d_c - d_u
                d_vectors[(cr, r_hi, metric)] = d_vec
                rows.append(
                    {
                        "family": family,
                        "epoch": epoch,
                        "center_ratio": cr,
                        "contrast": f"r{r_hi}-r1",
                        "metric": metric,
                        **stats_d,
                    }
                )
    df = pd.DataFrame(rows)
    holm_parts = []
    for metric in METRICS:
        mask = df.metric == metric
        sub = df.loc[mask].copy()
        col = f"p_holm_{family}"
        sub[col] = holm_adjust(sub["p"].tolist())
        holm_parts.append(sub[["center_ratio", "contrast", "metric", col]])
    holm = pd.concat(holm_parts, ignore_index=True)
    df = df.merge(holm, on=["center_ratio", "contrast", "metric"], how="left")
    return df, d_vectors


def analyze_task3(
    task3: dict[tuple[str, float, int], pd.DataFrame],
    task2: dict[tuple[str, float, int], pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    abs40 = _abs_rows(task3, epoch=40)
    abs30 = _abs_rows(task2, epoch=30)
    within40 = _within_rows(task3, epoch=40, family=FAMILY_WITHIN)
    inter40, d40 = _interaction_rows(task3, epoch=40, family=FAMILY_INTER40)
    inter30, d30 = _interaction_rows(task2, epoch=30, family="interaction_epoch30")

    # D40 - D30 direct paired comparison (4 per metric).
    ddiff_rows = []
    for cr in CRS:
        for r_hi in (5, 10):
            for metric in METRICS:
                a = d40[(cr, r_hi, metric)]
                b = d30[(cr, r_hi, metric)]
                # Same image order from identity alignment keys — vectors are
                # aligned within each epoch; equate by position after same sort.
                # Re-derive using shared dataset_index order from task3 c_1.
                stats_d = paired_contrast(a, b)
                ddiff_rows.append(
                    {
                        "family": FAMILY_DDIFF,
                        "center_ratio": cr,
                        "contrast": f"r{r_hi}-r1",
                        "metric": metric,
                        "D40_mean": float(np.mean(a)),
                        "D30_mean": float(np.mean(b)),
                        **{k: v for k, v in stats_d.items() if k not in {"mean_a", "mean_b"}},
                        "note": (
                            "delta = D40 - D30; positive means stronger "
                            "conditioning×resampling interaction at epoch 40"
                        ),
                    }
                )
    ddiff_df = pd.DataFrame(ddiff_rows)
    holm_parts = []
    for metric in METRICS:
        sub = ddiff_df.loc[ddiff_df.metric == metric].copy()
        col = f"p_holm_{FAMILY_DDIFF}"
        sub[col] = holm_adjust(sub["p"].tolist())
        holm_parts.append(sub[["center_ratio", "contrast", "metric", col]])
    ddiff_df = ddiff_df.merge(
        pd.concat(holm_parts, ignore_index=True),
        on=["center_ratio", "contrast", "metric"],
        how="left",
    )

    # Absolute epoch40 - epoch30 for each of 12 configs (identity-aligned).
    abs_cmp_rows = []
    for model in MODELS:
        for cr in CRS:
            for r in RS:
                left, right = align_on_identity(task3[(model, cr, r)], task2[(model, cr, r)])
                for metric in METRICS:
                    stats_d = paired_contrast(
                        left[metric].to_numpy(dtype=np.float64),
                        right[metric].to_numpy(dtype=np.float64),
                    )
                    abs_cmp_rows.append(
                        {
                            "family": FAMILY_ABS,
                            "model": model,
                            "center_ratio": cr,
                            "r": r,
                            "metric": metric,
                            **stats_d,
                            "note": "delta = epoch40 - epoch30 on matched images",
                        }
                    )
    abs_cmp = pd.DataFrame(abs_cmp_rows)
    holm_parts = []
    for metric in METRICS:
        sub = abs_cmp.loc[abs_cmp.metric == metric].copy()
        col = f"p_holm_{FAMILY_ABS}"
        sub[col] = holm_adjust(sub["p"].tolist())
        holm_parts.append(sub[["model", "center_ratio", "r", "metric", col]])
    abs_cmp = abs_cmp.merge(
        pd.concat(holm_parts, ignore_index=True),
        on=["model", "center_ratio", "r", "metric"],
        how="left",
    )

    pairing_rows = []
    for model in MODELS:
        for cr in CRS:
            for r in RS:
                left, right = align_on_identity(
                    task3[(model, cr, r)],
                    task2[(model, cr, r)],
                    cols=INPUT_COLS,
                )
                pairing_rows.append(
                    {
                        "model": model,
                        "center_ratio": cr,
                        "r": r,
                        **verify_input_metric_agreement(left, right, atol=1e-10),
                    }
                )

    return {
        "absolute_metrics_epoch40": abs40,
        "absolute_metrics_epoch30_task2": abs30,
        "within_model_contrasts_epoch40": within40,
        "interaction_epoch40": inter40,
        "interaction_epoch30_task2": inter30,
        "interaction_D40_minus_D30": ddiff_df,
        "absolute_epoch40_minus_epoch30": abs_cmp,
        "input_metric_agreement_vs_task2": pd.DataFrame(pairing_rows),
    }


def load_and_analyze(task3_runs: Path, task2_results: Path) -> dict[str, pd.DataFrame]:
    return analyze_task3(load_task3_grid(task3_runs), load_task2_grid(task2_results))
