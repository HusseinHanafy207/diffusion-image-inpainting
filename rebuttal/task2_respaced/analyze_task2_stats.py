#!/usr/bin/env python
"""Analyze completed Task 2 respaced T=250 runs and compare to paper T=1000."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rebuttal.task1_statistics.analyze_rebuttal_stats import load_all as load_t1000
from rebuttal.task2_respaced.lib.eval_protocol import dump_json
from rebuttal.task2_respaced.lib.stats import (
    CRS,
    METRICS,
    MODELS,
    RS,
    analyze_grid,
    compare_to_full_t,
    discover_task2_csvs,
    load_task2_csv,
    verify_input_metric_agreement,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS = PACKAGE_DIR / "runs"


def main(runs_dir: Path | None = None) -> None:
    runs_dir = Path(runs_dir or DEFAULT_RUNS)
    # Prefer writing next to the runs directory (Kaggle working tree).
    out_root = runs_dir.parent if runs_dir.name == "runs" else PACKAGE_DIR
    tables = out_root / "tables"
    figures = out_root / "figures"
    report_path = out_root / "REPORT.md"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    csv_map = discover_task2_csvs(runs_dir)
    expected = {(m, cr, r) for m in MODELS for cr in CRS for r in RS}
    missing = sorted(expected - set(csv_map))
    if missing:
        dump_json(
            tables / "incomplete_grid.json",
            {"missing": [{"model": m, "cr": cr, "r": r} for m, cr, r in missing]},
        )
        raise SystemExit(
            f"Task 2 grid incomplete ({len(csv_map)}/12). Missing: {missing}"
        )

    data = {k: load_task2_csv(p) for k, p in csv_map.items()}

    # Pairing / identity vs paper T=1000 inputs
    t1000 = load_t1000()
    pairing = []
    for cr in CRS:
        for model in MODELS:
            for r in RS:
                pairing.append(
                    {
                        "model": model,
                        "center_ratio": cr,
                        "r": r,
                        **verify_input_metric_agreement(data[(model, cr, r)], t1000[(model, cr, r)]),
                    }
                )
    dump_json(tables / "input_metric_agreement_vs_t1000.json", pairing)

    abs_df, within_df, inter_df = analyze_grid(data)
    abs_df.to_csv(tables / "absolute_metrics_T250.csv", index=False)
    within_df.to_csv(tables / "within_model_contrasts_T250.csv", index=False)
    inter_df.to_csv(tables / "conditioning_interaction_T250.csv", index=False)

    compare_df = compare_to_full_t(data, t1000)
    compare_df.to_csv(tables / "compare_T250_vs_T1000.csv", index=False)

    # Plots
    for metric in ("psnr_output", "lpips_output"):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
        for ax, cr in zip(axes, CRS):
            for model, color, marker in (
                ("conditioned", "#1f77b4", "o"),
                ("unconditional", "#d62728", "s"),
            ):
                xs, ys, yes = [], [], []
                for r in RS:
                    row = abs_df[
                        (abs_df.model == model)
                        & (abs_df.center_ratio == cr)
                        & (abs_df.r == r)
                    ].iloc[0]
                    xs.append(r)
                    ys.append(row[f"{metric}_mean"])
                    yes.append(row[f"{metric}_se"])
                ax.errorbar(
                    xs, ys, yerr=yes, label=model, color=color, marker=marker, capsize=3
                )
            ax.set_title(f"cr={cr:.2f}")
            ax.set_xlabel("r")
            ax.set_xticks(list(RS))
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel(f"{metric} mean ± SE (T=250)")
        axes[1].legend(frameon=False)
        fig.suptitle("Task 2 respaced schedule")
        fig.tight_layout()
        fig.savefig(figures / f"line_{metric}_T250.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Report
    lines = [
        "# Task 2 Report: Respaced T=250 RePaint Evaluation",
        "",
        "Schedule: properly respaced `T=250` from trained `T=1000` "
        "(no unsafe truncation). Jump length `j=10`, `r∈{1,5,10}`, "
        "`cr∈{0.40,0.50}`, `n=32`, seed `42` with per-image reseeding.",
        "",
        "## Caveat on jump length",
        "",
        "`j=10` is measured in **local** respaced steps. Under `T=250` that "
        "covers a larger fraction of the original diffusion-time axis than "
        "the same `j` under full `T=1000`. Results should be interpreted with "
        "that schedule difference in mind.",
        "",
        "## Uncertainty scope",
        "",
        "All p-values/CIs are across the 32 paired evaluation images, not "
        "across independently trained model seeds.",
        "",
        "## Absolute metrics",
        "",
        "See `tables/absolute_metrics_T250.csv`.",
        "",
        "## Within-model common endpoints",
        "",
        "See `tables/within_model_contrasts_T250.csv`.",
        "",
        "## Conditioning × resampling interaction",
        "",
        "```text",
        "D(i) = [C(i,r) − C(i,1)] − [U(i,r) − U(i,1)]",
        "```",
        "",
        "See `tables/conditioning_interaction_T250.csv`.",
        "",
        "### PSNR interaction (T=250)",
        "",
        "| cr | contrast | mean D | p | p_Holm | d |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    ips = inter_df[inter_df.metric == "psnr_output"].sort_values(
        ["center_ratio", "contrast"]
    )
    for _, row in ips.iterrows():
        lines.append(
            f"| {row.center_ratio:.2f} | {row.contrast} | "
            f"{row.interaction_mean:+.3f} | {row.p:.4g} | "
            f"{row.p_holm_I_PSNR:.4g} | {row.cohen_d_paired:+.2f} |"
        )
    lines.extend(
        [
            "",
            "## Comparison to paper T=1000",
            "",
            "See `tables/compare_T250_vs_T1000.csv` and "
            "`tables/input_metric_agreement_vs_t1000.json`.",
            "",
            "This report does **not** assume the T=1000 findings replicate. "
            "Read the tables for the empirical outcome.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUNS
    main(runs)
