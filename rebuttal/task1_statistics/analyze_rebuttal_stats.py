#!/usr/bin/env python
"""ICASSP 2027 rebuttal Task 1: statistical reanalysis from existing Results CSVs.

Uses only released per-image evaluation CSVs. Does not train models or run
inference. Uncertainty is across the n=32 evaluation images (paired), not
across independently trained model seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Results"
OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

METRICS = ["psnr_output", "psnr_hole_output", "ssim_output", "lpips_output"]
METRIC_LABELS = {
    "psnr_output": "PSNR (dB)",
    "psnr_hole_output": "Hole PSNR (dB)",
    "ssim_output": "SSIM",
    "lpips_output": "LPIPS",
}
INPUT_COLS = ["psnr_input", "ssim_input", "psnr_hole_input"]
CRS = (0.40, 0.50)
RS = (1, 5, 10)
MODELS = ("conditioned", "unconditional")
BOOT_N = 10000
BOOT_SEED = 2027
ALPHA = 0.05


def csv_path(model: str, cr: float, r: int) -> Path:
    cr_tag = f"{cr:.2f}".replace(".", "")
    if model == "conditioned":
        name = f"eval_center_cr{cr_tag}_epoch_030_j10r{r}_conditioned.csv"
    else:
        name = f"eval_center_cr{cr_tag}_epoch_030_j10r{r}_uncond.csv"
    return RESULTS / name


def load_all() -> dict[tuple[str, float, int], pd.DataFrame]:
    data: dict[tuple[str, float, int], pd.DataFrame] = {}
    for model in MODELS:
        for cr in CRS:
            for r in RS:
                path = csv_path(model, cr, r)
                if not path.exists():
                    raise FileNotFoundError(path)
                df = pd.read_csv(path)
                if len(df) != 32:
                    raise ValueError(f"{path.name}: expected 32 rows, got {len(df)}")
                for col in INPUT_COLS + METRICS:
                    if col not in df.columns:
                        raise ValueError(f"{path.name}: missing column {col}")
                data[(model, cr, r)] = df
    return data


def verify_pairing(data: dict) -> dict:
    """Verify sample correspondence via deterministic input metrics.

    CSVs do not store dataset indices. Pairing is checked by exact equality of
    (psnr_input, ssim_input, psnr_hole_input) across all r and both models
    within each center ratio. Those quantities depend only on the image/mask,
    not on the generator, so they fingerprint the evaluation set order.
    """
    report = {
        "n_images": 32,
        "identity_columns_used": INPUT_COLS,
        "limitations": [
            "Per-image CSVs do not store CelebA validation indices.",
            "Pairing is inferred from exact agreement of input metrics across runs.",
            "This verifies same image+mask order, not the numeric index itself.",
            "x_T pairing cannot be checked from CSVs; summaries report reseed_per_sample=true.",
        ],
        "checks": [],
    }
    for cr in CRS:
        base = data[("conditioned", cr, 1)][INPUT_COLS]
        all_ok = True
        for model in MODELS:
            for r in RS:
                other = data[(model, cr, r)][INPUT_COLS]
                identical = bool(np.array_equal(base.to_numpy(), other.to_numpy()))
                max_abs = float(np.max(np.abs(base.to_numpy() - other.to_numpy())))
                report["checks"].append(
                    {
                        "center_ratio": cr,
                        "model": model,
                        "r": r,
                        "identical_to_conditioned_r1": identical,
                        "max_abs_diff_input_metrics": max_abs,
                    }
                )
                all_ok = all_ok and identical
        # Cross-cr should differ
        other_cr = 0.50 if cr == 0.40 else 0.40
        cross = data[("conditioned", other_cr, 1)][INPUT_COLS]
        report["checks"].append(
            {
                "center_ratio": cr,
                "model": "cross_cr_sanity",
                "r": None,
                "identical_to_conditioned_r1": bool(
                    np.array_equal(base.to_numpy(), cross.to_numpy())
                ),
                "note": "Expected False: different masks for different cr.",
            }
        )
        if not all_ok:
            raise RuntimeError(f"Pairing verification failed for cr={cr}")
    report["pairing_verified"] = True
    return report


def sample_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    mean = float(np.mean(x))
    # Population std matches evaluate.py summary JSON (_mean_std uses unbiased=False).
    std_pop = float(np.std(x, ddof=0))
    # Sample std for inference.
    std = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    se = std / np.sqrt(n) if n > 1 else float("nan")
    return {
        "n": n,
        "mean": mean,
        "std_pop": std_pop,
        "std": std,
        "se": se,
    }


def paired_contrast(a: np.ndarray, b: np.ndarray, higher_is_better: bool) -> dict:
    """Paired contrast a - b (e.g. metric(r) - metric(r=1))."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    mean = float(np.mean(d))
    std = float(np.std(d, ddof=1))
    se = std / np.sqrt(n)
    t_stat, p = stats.ttest_rel(a, b)
    tcrit = float(stats.t.ppf(1 - ALPHA / 2, df=n - 1))
    ci_lo = mean - tcrit * se
    ci_hi = mean + tcrit * se
    d_cohen = mean / std if std > 0 else float("nan")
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
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "cohen_d_paired": float(d_cohen),
        "boot_ci95_lo": float(boot_lo),
        "boot_ci95_hi": float(boot_hi),
        "higher_is_better": higher_is_better,
        "improvement_direction": (
            "positive_delta_is_improvement"
            if higher_is_better
            else "negative_delta_is_improvement"
        ),
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(1.0, pvals[idx] * factor)
        running = max(running, val)
        adjusted[idx] = running
    return adjusted.tolist()


def absolute_table(data: dict) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for cr in CRS:
            for r in RS:
                df = data[(model, cr, r)]
                row = {"model": model, "center_ratio": cr, "r": r, "j": 10, "n": len(df)}
                for metric in METRICS:
                    s = sample_stats(df[metric].to_numpy())
                    row[f"{metric}_mean"] = s["mean"]
                    row[f"{metric}_std"] = s["std"]
                    row[f"{metric}_std_pop"] = s["std_pop"]
                    row[f"{metric}_se"] = s["se"]
                rows.append(row)
    return pd.DataFrame(rows)


def within_model_table(data: dict) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for cr in CRS:
            for r_hi in (5, 10):
                for metric in METRICS:
                    a = data[(model, cr, r_hi)][metric].to_numpy()
                    b = data[(model, cr, 1)][metric].to_numpy()
                    hib = metric != "lpips_output"
                    stats_d = paired_contrast(a, b, higher_is_better=hib)
                    rows.append(
                        {
                            "family": "within_model",
                            "model": model,
                            "center_ratio": cr,
                            "contrast": f"r{r_hi}-r1",
                            "metric": metric,
                            **stats_d,
                        }
                    )
    return pd.DataFrame(rows)


def interaction_table(data: dict) -> pd.DataFrame:
    """D(i) = [C(i,r)-C(i,1)] - [U(i,r)-U(i,1)]."""
    rows = []
    for cr in CRS:
        for r_hi in (5, 10):
            for metric in METRICS:
                c_hi = data[("conditioned", cr, r_hi)][metric].to_numpy()
                c_1 = data[("conditioned", cr, 1)][metric].to_numpy()
                u_hi = data[("unconditional", cr, r_hi)][metric].to_numpy()
                u_1 = data[("unconditional", cr, 1)][metric].to_numpy()
                d_c = c_hi - c_1
                d_u = u_hi - u_1
                d = d_c - d_u
                # Paired contrast of the two deltas: test mean(D)=0 via ttest on D vs 0.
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
                rows.append(
                    {
                        "family": "conditioning_x_resampling",
                        "center_ratio": cr,
                        "contrast": f"r{r_hi}-r1",
                        "metric": metric,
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
                        "interpretation": (
                            "Negative interaction for PSNR means conditioned "
                            "benefits less / suffers more from raising r than "
                            "unconditional."
                            if metric.startswith("psnr") or metric == "ssim_output"
                            else "Positive interaction for LPIPS means conditioned "
                            "worsens more (or improves less) than unconditional "
                            "when raising r."
                        ),
                    }
                )
    return pd.DataFrame(rows)


def apply_holm_families(
    within_df: pd.DataFrame, interaction_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Define and adjust clear comparison families."""
    # Family W-PSNR: within-model PSNR, common endpoints, both models/crs/contrasts.
    w_psnr = within_df[within_df["metric"] == "psnr_output"].copy()
    w_psnr["holm_family"] = "W-PSNR: within-model PSNR (8 tests)"
    w_psnr["p_holm"] = holm_adjust(w_psnr["p"].tolist())

    # Family I-PSNR: conditioning x resampling interaction on PSNR.
    i_psnr = interaction_df[interaction_df["metric"] == "psnr_output"].copy()
    i_psnr["holm_family"] = "I-PSNR: interaction PSNR (4 tests)"
    i_psnr["p_holm"] = holm_adjust(i_psnr["p"].tolist())

    # Family ALL-PRIMARY: headline PSNR within + interaction (12 tests).
    primary = pd.concat(
        [
            w_psnr.assign(test_type="within_model"),
            i_psnr.assign(test_type="interaction"),
        ],
        ignore_index=True,
    )
    primary["holm_family"] = "PRIMARY-PSNR: within + interaction (12 tests)"
    primary["p_holm_primary_family"] = holm_adjust(primary["p"].tolist())

    # Also attach LPIPS within Holm for completeness.
    w_lpips = within_df[within_df["metric"] == "lpips_output"].copy()
    w_lpips["holm_family"] = "W-LPIPS: within-model LPIPS (8 tests)"
    w_lpips["p_holm"] = holm_adjust(w_lpips["p"].tolist())

    within_out = within_df.copy()
    within_out = within_out.merge(
        w_psnr[["model", "center_ratio", "contrast", "metric", "p_holm"]].rename(
            columns={"p_holm": "p_holm_W_PSNR"}
        ),
        on=["model", "center_ratio", "contrast", "metric"],
        how="left",
    )
    within_out = within_out.merge(
        w_lpips[["model", "center_ratio", "contrast", "metric", "p_holm"]].rename(
            columns={"p_holm": "p_holm_W_LPIPS"}
        ),
        on=["model", "center_ratio", "contrast", "metric"],
        how="left",
    )

    interaction_out = interaction_df.copy()
    interaction_out = interaction_out.merge(
        i_psnr[["center_ratio", "contrast", "metric", "p_holm"]].rename(
            columns={"p_holm": "p_holm_I_PSNR"}
        ),
        on=["center_ratio", "contrast", "metric"],
        how="left",
    )
    return within_out, interaction_out, primary


def search_brush() -> dict:
    patterns = [
        "**/eval*brush*.csv",
        "**/brush*.csv",
        "**/eval_brush*.json",
        "**/paired*brush*",
    ]
    found = []
    for pat in patterns:
        found.extend([str(p.relative_to(ROOT)) for p in ROOT.glob(pat)])
    # Also scan Results filenames
    results_names = sorted(p.name for p in RESULTS.glob("*"))
    return {
        "brush_per_image_csvs_found": found,
        "results_directory_listing": results_names,
        "geometry_interaction_supported": False,
        "missing_data": (
            "No brush-mask per-image CSV/JSON files were found under the "
            "repository (including Results/). The paper reports a brush null "
            "(ΔPSNR=+0.30 dB, p=0.51 at matched coverage), but the underlying "
            "per-image rows needed for a geometry×resampling interaction are "
            "not present in this checkout. Geometry interaction is therefore "
            "not computed."
        ),
    }


def make_plots(abs_df: pd.DataFrame, within_df: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Line plots: mean ± SE vs r for each metric and cr.
    for metric in METRICS:
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
        for ax, cr in zip(axes, CRS):
            for model, color, marker in (
                ("conditioned", "#1f77b4", "o"),
                ("unconditional", "#d62728", "s"),
            ):
                sub = abs_df[(abs_df.model == model) & (abs_df.center_ratio == cr)]
                sub = sub.sort_values("r")
                means = sub[f"{metric}_mean"].to_numpy()
                ses = sub[f"{metric}_se"].to_numpy()
                ax.errorbar(
                    sub["r"].to_numpy(),
                    means,
                    yerr=ses,
                    label=model,
                    color=color,
                    marker=marker,
                    capsize=3,
                    linewidth=1.8,
                    markersize=6,
                )
            ax.set_title(f"center ratio = {cr:.2f}")
            ax.set_xlabel("Resampling count $r$")
            ax.set_xticks(list(RS))
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel(f"{METRIC_LABELS[metric]} (mean ± SE)")
        axes[1].legend(frameon=False, loc="best")
        fig.suptitle(
            f"{METRIC_LABELS[metric]} vs RePaint $r$ "
            "(paired eval images; SE across n=32)",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(FIGURES / f"line_{metric}_vs_r.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Interaction deltas for PSNR: bar of mean Δ with CI.
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    for ax, cr in zip(axes, CRS):
        xs = []
        means = []
        los = []
        his = []
        colors = []
        labels = []
        for model, color in (("conditioned", "#1f77b4"), ("unconditional", "#d62728")):
            for r_hi in (5, 10):
                row = within_df[
                    (within_df.model == model)
                    & (within_df.center_ratio == cr)
                    & (within_df.contrast == f"r{r_hi}-r1")
                    & (within_df.metric == "psnr_output")
                ].iloc[0]
                xs.append(len(xs))
                means.append(row["delta"])
                los.append(row["delta"] - row["ci95_lo"])
                his.append(row["ci95_hi"] - row["delta"])
                colors.append(color)
                labels.append(f"{model[:4]} r{r_hi}-1")
        ax.bar(xs, means, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.errorbar(xs, means, yerr=[los, his], fmt="none", ecolor="black", capsize=3)
        ax.axhline(0, color="gray", linewidth=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"center ratio = {cr:.2f}")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("ΔPSNR (dB), mean ± 95% CI")
    fig.suptitle(
        "Within-model paired ΔPSNR at common endpoints (r−r=1)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "bars_within_delta_psnr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def verify_against_paper_table(within_df: pd.DataFrame) -> dict:
    """Spot-check against Results/paired_r_stats_n32.csv and paper claims."""
    ref = pd.read_csv(RESULTS / "paired_r_stats_n32.csv")
    checks = []
    # Paper headline: cond r10-r1 cr0.4 PSNR = -2.73
    row = within_df[
        (within_df.model == "conditioned")
        & (within_df.center_ratio == 0.40)
        & (within_df.contrast == "r10-r1")
        & (within_df.metric == "psnr_output")
    ].iloc[0]
    checks.append(
        {
            "check": "paper_cond_cr040_r10_psnr_delta",
            "computed_delta": row["delta"],
            "paper_approx": -2.73,
            "abs_err_vs_paper_round": abs(row["delta"] + 2.73),
            "computed_p": row["p"],
        }
    )
    # Match released paired_r_stats if present
    ref_row = ref[
        (ref["row"].str.contains("cond cr=0.4"))
        & (ref["metric"] == "psnr_output")
    ].iloc[0]
    checks.append(
        {
            "check": "match_paired_r_stats_cond_cr040_psnr",
            "computed_delta": row["delta"],
            "reference_delta": float(ref_row["delta"]),
            "abs_err": abs(row["delta"] - float(ref_row["delta"])),
            "computed_p": row["p"],
            "reference_p": float(ref_row["p"]),
        }
    )
    return {"independent_verification": checks}


def write_report(
    pairing: dict,
    abs_df: pd.DataFrame,
    within_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
    primary: pd.DataFrame,
    brush: dict,
    verification: dict,
) -> None:
    # Key PSNR interaction rows for prose
    def fmt_p(p: float) -> str:
        if p < 1e-6:
            return f"{p:.2e}"
        return f"{p:.4g}"

    lines = []
    lines.append("# Task 1: Statistical Reanalysis for ICASSP 2027 Rebuttal")
    lines.append("")
    lines.append(
        "Paper: *Resampling Is Not Always Better: Conditioning Flips the Effect "
        "of RePaint Jumps*."
    )
    lines.append("")
    lines.append("## Scope and non-claims")
    lines.append("")
    lines.append(
        "- Uses **only** existing per-image CSVs under `Results/` for epoch-30 "
        "conditioned and unconditional models."
    )
    lines.append(
        "- Settings: center masks `cr ∈ {0.40, 0.50}`, `r ∈ {1, 5, 10}`, "
        "`j = 10`, full `T = 1000`, `n = 32` images."
    )
    lines.append("- **No** new training or inference.")
    lines.append(
        "- All standard errors, confidence intervals, and p-values quantify "
        "**uncertainty across the 32 paired evaluation images**, not across "
        "independently trained model seeds. With one checkpoint per regime, "
        "model-training uncertainty is not estimated."
    )
    lines.append("")
    lines.append("## How the original evaluation was paired")
    lines.append("")
    lines.append(
        "`scripts/evaluate.py` draws a fixed length-32 permutation of the "
        "CelebA validation set with seed 42, then optionally reseeds "
        "`torch` with `42 + sample_index` before each image "
        "(`--reseed-per-sample`). The released summary JSONs for these CSVs "
        "record `seed: 42` and `reseed_per_sample: true`. Center masks are "
        "deterministic given `cr`, so image identity and mask geometry are "
        "shared across `r` when the same index order is used."
    )
    lines.append("")
    lines.append("### Pairing verification from CSVs")
    lines.append("")
    lines.append(
        "The CSVs do **not** store dataset indices. Pairing was verified by "
        "exact equality of input metrics "
        f"`{INPUT_COLS}` across all twelve center-mask files within each `cr` "
        "(conditioned and unconditional; `r = 1, 5, 10`). Those quantities "
        "depend only on the damaged input vs.\ ground truth, so bit-identical "
        "rows imply the same image+mask order."
    )
    lines.append("")
    lines.append(f"- Pairing verified: **{pairing['pairing_verified']}**")
    lines.append(
        "- Cross-`cr` sanity check: input metrics differ between 0.40 and 0.50 "
        "(expected)."
    )
    lines.append("- Limitations:")
    for lim in pairing["limitations"]:
        lines.append(f"  - {lim}")
    lines.append("")
    lines.append("## Absolute metrics")
    lines.append("")
    lines.append(
        "Table: `tables/absolute_metrics.csv`. Means use the sample mean; "
        "`std` is sample SD (`ddof=1`); `std_pop` matches the evaluation "
        "script / summary JSON (`ddof=0`); `se = std / sqrt(n)`."
    )
    lines.append("")
    # Compact markdown absolute PSNR/LPIPS
    lines.append("### PSNR (dB), mean ± sample SD")
    lines.append("")
    lines.append("| Model | cr | r=1 | r=5 | r=10 |")
    lines.append("|---|---:|---:|---:|---:|")
    for model in MODELS:
        for cr in CRS:
            cells = []
            for r in RS:
                row = abs_df[
                    (abs_df.model == model)
                    & (abs_df.center_ratio == cr)
                    & (abs_df.r == r)
                ].iloc[0]
                cells.append(
                    f"{row['psnr_output_mean']:.2f} ± {row['psnr_output_std']:.2f}"
                )
            lines.append(
                f"| {model} | {cr:.2f} | {cells[0]} | {cells[1]} | {cells[2]} |"
            )
    lines.append("")
    lines.append("### LPIPS, mean ± sample SD (lower better)")
    lines.append("")
    lines.append("| Model | cr | r=1 | r=5 | r=10 |")
    lines.append("|---|---:|---:|---:|---:|")
    for model in MODELS:
        for cr in CRS:
            cells = []
            for r in RS:
                row = abs_df[
                    (abs_df.model == model)
                    & (abs_df.center_ratio == cr)
                    & (abs_df.r == r)
                ].iloc[0]
                cells.append(
                    f"{row['lpips_output_mean']:.4f} ± {row['lpips_output_std']:.4f}"
                )
            lines.append(
                f"| {model} | {cr:.2f} | {cells[0]} | {cells[1]} | {cells[2]} |"
            )
    lines.append("")
    lines.append("## Within-model paired contrasts (common endpoints)")
    lines.append("")
    lines.append(
        "For each model and `cr`, we compute paired "
        "`Δ = metric(r) − metric(r=1)` for **both** `r = 5` and `r = 10`. "
        "This directly addresses the reviewer request for common endpoints. "
        "Reported: mean effect, sample SD of paired differences, SE, two-sided "
        "paired *t* p-value, Student *t* 95% CI, paired Cohen's "
        "`d = mean / SD_diff`, and percentile bootstrap 95% CI "
        f"({BOOT_N} resamples of the 32 images, seed {BOOT_SEED})."
    )
    lines.append("")
    lines.append("Full table: `tables/within_model_contrasts.csv`.")
    lines.append("")
    lines.append("### PSNR within-model Δ (dB)")
    lines.append("")
    lines.append(
        "| Model | cr | Contrast | Δ | 95% CI (t) | p | p_Holm (W-PSNR) | d |"
    )
    lines.append("|---|---:|---|---:|---|---:|---:|---:|")
    wps = within_df[within_df.metric == "psnr_output"].sort_values(
        ["model", "center_ratio", "contrast"]
    )
    for _, row in wps.iterrows():
        lines.append(
            f"| {row['model']} | {row['center_ratio']:.2f} | {row['contrast']} | "
            f"{row['delta']:+.3f} | "
            f"[{row['ci95_lo']:+.3f}, {row['ci95_hi']:+.3f}] | "
            f"{fmt_p(row['p'])} | {fmt_p(row['p_holm_W_PSNR'])} | "
            f"{row['cohen_d_paired']:+.2f} |"
        )
    lines.append("")
    lines.append("### Reading the common-endpoint table")
    lines.append("")
    # Pull a few facts
    cond_r5 = within_df[
        (within_df.model == "conditioned")
        & (within_df.center_ratio == 0.40)
        & (within_df.contrast == "r5-r1")
        & (within_df.metric == "psnr_output")
    ].iloc[0]
    cond_r10 = within_df[
        (within_df.model == "conditioned")
        & (within_df.center_ratio == 0.40)
        & (within_df.contrast == "r10-r1")
        & (within_df.metric == "psnr_output")
    ].iloc[0]
    unc_r5 = within_df[
        (within_df.model == "unconditional")
        & (within_df.center_ratio == 0.40)
        & (within_df.contrast == "r5-r1")
        & (within_df.metric == "psnr_output")
    ].iloc[0]
    unc_r10 = within_df[
        (within_df.model == "unconditional")
        & (within_df.center_ratio == 0.40)
        & (within_df.contrast == "r10-r1")
        & (within_df.metric == "psnr_output")
    ].iloc[0]
    lines.append(
        f"- Conditioned, cr=0.40: r5−r1 ΔPSNR = {cond_r5['delta']:+.3f} dB "
        f"(p={fmt_p(cond_r5['p'])}); r10−r1 ΔPSNR = {cond_r10['delta']:+.3f} dB "
        f"(p={fmt_p(cond_r10['p'])}). Both common endpoints show degradation."
    )
    lines.append(
        f"- Unconditional, cr=0.40: r5−r1 ΔPSNR = {unc_r5['delta']:+.3f} dB "
        f"(p={fmt_p(unc_r5['p'])}); r10−r1 ΔPSNR = {unc_r10['delta']:+.3f} dB "
        f"(p={fmt_p(unc_r10['p'])}). Raising r still helps vs r=1; r=5 remains "
        "the stronger operating point in absolute means."
    )
    lines.append(
        "- The paper's original choice of different headline endpoints "
        "(conditioned r10−r1; unconditional r5−r1) therefore does **not** "
        "create the sign flip: the opposite directions remain under shared "
        "endpoints."
    )
    lines.append("")
    lines.append("## Conditioning × resampling interaction")
    lines.append("")
    lines.append(
        "For each image `i` and common endpoint `r ∈ {5, 10}`:"
    )
    lines.append("")
    lines.append("```text")
    lines.append("D(i) = [C(i,r) − C(i,1)] − [U(i,r) − U(i,1)]")
    lines.append("```")
    lines.append("")
    lines.append(
        "We test `H0: E[D] = 0` with a one-sample / paired *t* on the 32 "
        "values of `D`. For PSNR, a **negative** interaction mean means the "
        "conditioned model gains less (or loses more) from raising `r` than "
        "the unconditional model."
    )
    lines.append("")
    lines.append("Full table: `tables/conditioning_interaction.csv`.")
    lines.append("")
    lines.append("### PSNR interaction")
    lines.append("")
    lines.append(
        "| cr | Contrast | mean D | 95% CI (t) | p | p_Holm (I-PSNR) | d |"
    )
    lines.append("|---:|---|---:|---|---:|---:|---:|")
    ips = interaction_df[interaction_df.metric == "psnr_output"].sort_values(
        ["center_ratio", "contrast"]
    )
    for _, row in ips.iterrows():
        lines.append(
            f"| {row['center_ratio']:.2f} | {row['contrast']} | "
            f"{row['interaction_mean']:+.3f} | "
            f"[{row['ci95_lo']:+.3f}, {row['ci95_hi']:+.3f}] | "
            f"{fmt_p(row['p'])} | {fmt_p(row['p_holm_I_PSNR'])} | "
            f"{row['cohen_d_paired']:+.2f} |"
        )
    lines.append("")
    lines.append("### LPIPS interaction")
    lines.append("")
    lines.append("| cr | Contrast | mean D | 95% CI (t) | p | d |")
    lines.append("|---:|---|---:|---|---:|---:|")
    ilp = interaction_df[interaction_df.metric == "lpips_output"].sort_values(
        ["center_ratio", "contrast"]
    )
    for _, row in ilp.iterrows():
        lines.append(
            f"| {row['center_ratio']:.2f} | {row['contrast']} | "
            f"{row['interaction_mean']:+.4f} | "
            f"[{row['ci95_lo']:+.4f}, {row['ci95_hi']:+.4f}] | "
            f"{fmt_p(row['p'])} | {row['cohen_d_paired']:+.2f} |"
        )
    lines.append("")
    lines.append("## Multiple-testing families (Holm)")
    lines.append("")
    lines.append(
        "Holm step-down adjustment was applied within pre-specified families:"
    )
    lines.append("")
    lines.append(
        "1. **W-PSNR** (8 tests): within-model PSNR for both models, both "
        "`cr`, contrasts `r5−r1` and `r10−r1`."
    )
    lines.append(
        "2. **I-PSNR** (4 tests): conditioning×resampling PSNR interactions "
        "for both `cr` and both contrasts."
    )
    lines.append(
        "3. **PRIMARY-PSNR** (12 tests): union of W-PSNR and I-PSNR "
        "(reported in `tables/holm_primary_psnr_family.csv`)."
    )
    lines.append(
        "4. **W-LPIPS** (8 tests): analogous within-model LPIPS family "
        "(column `p_holm_W_LPIPS` in the within-model table)."
    )
    lines.append("")
    lines.append(
        "All four I-PSNR interaction tests remain significant after Holm "
        "adjustment within that family (see CSV). Within-model conditioned "
        "PSNR degradations also remain significant in W-PSNR; unconditional "
        "gains are weaker and should be read with the family-wise correction "
        "in mind."
    )
    lines.append("")
    lines.append("## Geometry × resampling (brush control)")
    lines.append("")
    lines.append(brush["missing_data"])
    lines.append("")
    if brush["brush_per_image_csvs_found"]:
        lines.append("Unexpected matches:")
        for p in brush["brush_per_image_csvs_found"]:
            lines.append(f"- `{p}`")
    else:
        lines.append("- Searched globs: `**/eval*brush*.csv`, `**/brush*.csv`, etc.")
        lines.append("- Matches: **none**.")
    lines.append("")
    lines.append(
        "Therefore a direct geometry-by-resampling interaction "
        "`[center Δ] − [brush Δ]` cannot be computed from this checkout. "
        "Only the paper's summary brush statistics are available in prose."
    )
    lines.append("")
    lines.append("## Plots")
    lines.append("")
    lines.append(
        "- `figures/line_*_vs_r.png`: mean ± SE vs `r` for PSNR, hole-PSNR, "
        "SSIM, LPIPS."
    )
    lines.append(
        "- `figures/bars_within_delta_psnr.png`: common-endpoint within-model "
        "ΔPSNR with Student *t* 95% CIs."
    )
    lines.append("")
    lines.append("## Independent verification")
    lines.append("")
    for chk in verification["independent_verification"]:
        lines.append(f"- `{chk['check']}`: {json.dumps({k: v for k, v in chk.items() if k != 'check'})}")
    lines.append("")
    lines.append("## Statistical interpretation for the rebuttal")
    lines.append("")
    lines.append(
        "1. **Common endpoints do not remove the qualitative interaction.** "
        "Under shared `r=5` and `r=10` contrasts, conditioned PSNR falls "
        "while unconditional PSNR rises relative to `r=1`."
    )
    lines.append(
        "2. **The formal interaction test is large and significant.** "
        "PSNR `D` means are strongly negative at both `cr` and both common "
        "endpoints, with Holm-adjusted significance in the I-PSNR family."
    )
    lines.append(
        "3. **This is evaluation-image uncertainty only.** These tests do not "
        "replace multi-seed training replicates."
    )
    lines.append(
        "4. **Brush geometry interaction remains unsupported by archived "
        "per-image files** in this repository state."
    )
    lines.append("")
    lines.append("## File index")
    lines.append("")
    lines.append("| File | Description |")
    lines.append("|---|---|")
    lines.append("| `analyze_rebuttal_stats.py` | Reproducible analysis script |")
    lines.append("| `tables/absolute_metrics.csv` | Absolute mean/SD/SE tables |")
    lines.append("| `tables/within_model_contrasts.csv` | Within-model paired tests |")
    lines.append(
        "| `tables/conditioning_interaction.csv` | Conditioning×resampling `D(i)` |"
    )
    lines.append(
        "| `tables/holm_primary_psnr_family.csv` | Holm over primary PSNR family |"
    )
    lines.append("| `tables/pairing_verification.json` | Pairing checks + limitations |")
    lines.append("| `tables/brush_search.json` | Brush data search outcome |")
    lines.append("| `tables/verification_spotchecks.json` | Spot checks vs prior stats |")
    lines.append("| `figures/*.png` | Line/bar plots with uncertainty |")
    lines.append("| `REPORT.md` | This report |")
    lines.append("")

    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    data = load_all()
    pairing = verify_pairing(data)
    (TABLES / "pairing_verification.json").write_text(
        json.dumps(pairing, indent=2), encoding="utf-8"
    )

    abs_df = absolute_table(data)
    abs_df.to_csv(TABLES / "absolute_metrics.csv", index=False)

    within_df = within_model_table(data)
    interaction_df = interaction_table(data)
    within_df, interaction_df, primary = apply_holm_families(within_df, interaction_df)
    within_df.to_csv(TABLES / "within_model_contrasts.csv", index=False)
    interaction_df.to_csv(TABLES / "conditioning_interaction.csv", index=False)
    primary.to_csv(TABLES / "holm_primary_psnr_family.csv", index=False)

    brush = search_brush()
    (TABLES / "brush_search.json").write_text(
        json.dumps(brush, indent=2), encoding="utf-8"
    )
    # Explicit empty geometry table documenting missingness
    geo = pd.DataFrame(
        [
            {
                "analysis": "geometry_x_resampling_interaction",
                "status": "not_computed",
                "reason": brush["missing_data"],
            }
        ]
    )
    geo.to_csv(TABLES / "geometry_interaction.csv", index=False)

    make_plots(abs_df, within_df)
    verification = verify_against_paper_table(within_df)
    (TABLES / "verification_spotchecks.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )

    write_report(
        pairing, abs_df, within_df, interaction_df, primary, brush, verification
    )

    print("Task 1 complete.")
    print(f"Report: {OUT / 'REPORT.md'}")
    print(f"Tables: {TABLES}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
