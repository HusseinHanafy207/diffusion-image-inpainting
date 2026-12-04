"""Task 2 statistics (same methodology as Task 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["psnr_output", "psnr_hole_output", "ssim_output", "lpips_output"]
INPUT_COLS = ["psnr_input", "ssim_input", "psnr_hole_input"]
CRS = (0.40, 0.50)
RS = (1, 5, 10)
MODELS = ("conditioned", "unconditional")
BOOT_N = 10000
BOOT_SEED = 2027
ALPHA = 0.05


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(1.0, float(pvals[idx]) * factor)
        running = max(running, val)
        adjusted[idx] = running
    return adjusted.tolist()


def paired_contrast(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    mean = float(np.mean(d))
    std = float(np.std(d, ddof=1))
    se = std / np.sqrt(n)
    t_stat, p = stats.ttest_rel(a, b)
    tcrit = float(stats.t.ppf(1 - ALPHA / 2, df=n - 1))
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(BOOT_N, n))
    boots = d[idx].mean(axis=1)
    boot_lo, boot_hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta": mean,
        "std_diff": std,
        "se": se,
        "t": float(t_stat),
        "p": float(p),
        "ci95_lo": mean - tcrit * se,
        "ci95_hi": mean + tcrit * se,
        "cohen_d_paired": mean / std if std > 0 else float("nan"),
        "boot_ci95_lo": float(boot_lo),
        "boot_ci95_hi": float(boot_hi),
    }


def interaction_contrast(d_c: np.ndarray, d_u: np.ndarray) -> dict:
    d = np.asarray(d_c, dtype=np.float64) - np.asarray(d_u, dtype=np.float64)
    n = len(d)
    mean = float(np.mean(d))
    std = float(np.std(d, ddof=1))
    se = std / np.sqrt(n)
    t_stat = mean / se
    p = float(2 * stats.t.sf(np.abs(t_stat), df=n - 1))
    tcrit = float(stats.t.ppf(1 - ALPHA / 2, df=n - 1))
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(BOOT_N, n))
    boots = d[idx].mean(axis=1)
    boot_lo, boot_hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": n,
        "mean_delta_conditioned": float(np.mean(d_c)),
        "mean_delta_unconditional": float(np.mean(d_u)),
        "interaction_mean": mean,
        "std_diff": std,
        "se": se,
        "t": float(t_stat),
        "p": p,
        "ci95_lo": mean - tcrit * se,
        "ci95_hi": mean + tcrit * se,
        "cohen_d_paired": mean / std if std > 0 else float("nan"),
        "boot_ci95_lo": float(boot_lo),
        "boot_ci95_hi": float(boot_hi),
    }


def load_task2_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if len(df) != 32:
        raise ValueError(f"{path.name}: expected 32 rows, got {len(df)}")
    for col in INPUT_COLS + METRICS:
        if col not in df.columns:
            raise ValueError(f"{path.name}: missing {col}")
    return df


def discover_task2_csvs(runs_dir: Path) -> dict[tuple[str, float, int], Path]:
    """Map (model, cr, r) -> csv path for completed Task 2 runs."""
    out: dict[tuple[str, float, int], Path] = {}
    for csv_path in sorted(Path(runs_dir).glob("eval_center_*_T250_*/eval_center_*_T250_*.csv")):
        name = csv_path.name
        # eval_center_cr040_epoch_030_j10r5_T250_cond.csv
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
            raise ValueError(f"cannot parse Task 2 csv name: {name}") from exc
        out[(model, cr, r)] = csv_path
    return out


def analyze_grid(
    data: dict[tuple[str, float, int], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    abs_rows = []
    within_rows = []
    inter_rows = []
    for model in MODELS:
        for cr in CRS:
            for r in RS:
                df = data[(model, cr, r)]
                row = {"model": model, "center_ratio": cr, "r": r, "n": len(df)}
                for metric in METRICS:
                    x = df[metric].to_numpy(dtype=np.float64)
                    row[f"{metric}_mean"] = float(np.mean(x))
                    row[f"{metric}_std"] = float(np.std(x, ddof=1))
                    row[f"{metric}_se"] = row[f"{metric}_std"] / np.sqrt(len(x))
                abs_rows.append(row)

    for model in MODELS:
        for cr in CRS:
            for r_hi in (5, 10):
                for metric in METRICS:
                    a = data[(model, cr, r_hi)][metric].to_numpy()
                    b = data[(model, cr, 1)][metric].to_numpy()
                    stats_d = paired_contrast(a, b)
                    within_rows.append(
                        {
                            "family": "within_model",
                            "model": model,
                            "center_ratio": cr,
                            "contrast": f"r{r_hi}-r1",
                            "metric": metric,
                            **stats_d,
                        }
                    )

    for cr in CRS:
        for r_hi in (5, 10):
            for metric in METRICS:
                c_hi = data[("conditioned", cr, r_hi)][metric].to_numpy()
                c_1 = data[("conditioned", cr, 1)][metric].to_numpy()
                u_hi = data[("unconditional", cr, r_hi)][metric].to_numpy()
                u_1 = data[("unconditional", cr, 1)][metric].to_numpy()
                stats_d = interaction_contrast(c_hi - c_1, u_hi - u_1)
                inter_rows.append(
                    {
                        "family": "conditioning_x_resampling",
                        "center_ratio": cr,
                        "contrast": f"r{r_hi}-r1",
                        "metric": metric,
                        **stats_d,
                    }
                )

    within_df = pd.DataFrame(within_rows)
    inter_df = pd.DataFrame(inter_rows)

    w_psnr = within_df[within_df.metric == "psnr_output"].copy()
    w_psnr["p_holm_W_PSNR"] = holm_adjust(w_psnr["p"].tolist())
    within_df = within_df.merge(
        w_psnr[["model", "center_ratio", "contrast", "metric", "p_holm_W_PSNR"]],
        on=["model", "center_ratio", "contrast", "metric"],
        how="left",
    )

    i_psnr = inter_df[inter_df.metric == "psnr_output"].copy()
    i_psnr["p_holm_I_PSNR"] = holm_adjust(i_psnr["p"].tolist())
    inter_df = inter_df.merge(
        i_psnr[["center_ratio", "contrast", "metric", "p_holm_I_PSNR"]],
        on=["center_ratio", "contrast", "metric"],
        how="left",
    )
    return pd.DataFrame(abs_rows), within_df, inter_df


def compare_to_full_t(
    t250: dict[tuple[str, float, int], pd.DataFrame],
    t1000: dict[tuple[str, float, int], pd.DataFrame],
) -> pd.DataFrame:
    """Side-by-side mean metrics and within-model deltas for T=250 vs T=1000."""
    rows = []
    for model in MODELS:
        for cr in CRS:
            for r in RS:
                a = t250[(model, cr, r)]
                b = t1000[(model, cr, r)]
                rows.append(
                    {
                        "model": model,
                        "center_ratio": cr,
                        "r": r,
                        "psnr_mean_T250": float(a["psnr_output"].mean()),
                        "psnr_mean_T1000": float(b["psnr_output"].mean()),
                        "lpips_mean_T250": float(a["lpips_output"].mean()),
                        "lpips_mean_T1000": float(b["lpips_output"].mean()),
                        "psnr_mean_diff_T250_minus_T1000": float(
                            a["psnr_output"].mean() - b["psnr_output"].mean()
                        ),
                    }
                )
            for r_hi in (5, 10):
                for schedule_name, data in (("T250", t250), ("T1000", t1000)):
                    d = paired_contrast(
                        data[(model, cr, r_hi)]["psnr_output"].to_numpy(),
                        data[(model, cr, 1)]["psnr_output"].to_numpy(),
                    )
                    rows.append(
                        {
                            "model": model,
                            "center_ratio": cr,
                            "r": f"{r_hi}-vs-1",
                            "schedule": schedule_name,
                            "within_delta_psnr": d["delta"],
                            "within_p": d["p"],
                            "within_cohen_d": d["cohen_d_paired"],
                        }
                    )
    return pd.DataFrame(rows)


def verify_input_metric_agreement(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    atol: float = 1e-10,
) -> dict:
    """Check that Task 2 inputs match the paper's T=1000 CSV fingerprints."""
    max_abs = {}
    ok = True
    for col in INPUT_COLS:
        diff = float(
            np.max(np.abs(candidate[col].to_numpy() - reference[col].to_numpy()))
        )
        max_abs[col] = diff
        ok = ok and (diff <= atol)
    return {"ok": bool(ok), "max_abs": max_abs, "n": int(len(candidate))}
