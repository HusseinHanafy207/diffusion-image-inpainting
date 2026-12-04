#!/usr/bin/env python
"""Analyze Task 3 epoch-40 runs vs Task 2 epoch-30 T=250 reference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rebuttal.task3_checkpoint_robustness.lib.protocol import dump_json
from rebuttal.task3_checkpoint_robustness.lib.stats import (
    FAMILY_ABS,
    FAMILY_DDIFF,
    FAMILY_INTER40,
    FAMILY_WITHIN,
    load_and_analyze,
)
from rebuttal.task3_checkpoint_robustness.lib.task2_loader import resolve_task2_runs_dir

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS = PACKAGE_DIR / "runs"
QUAL_INDICES = list(range(8))


def _plot_lines(abs_df: pd.DataFrame, figures: Path) -> None:
    for metric in ("psnr_output", "lpips_output"):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
        for ax, cr in zip(axes, (0.40, 0.50)):
            for model, color, marker in (
                ("conditioned", "#1f77b4", "o"),
                ("unconditional", "#d62728", "s"),
            ):
                xs, ys, yes = [], [], []
                for r in (1, 5, 10):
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
            ax.set_xticks([1, 5, 10])
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel(f"{metric} mean ± SE (epoch 40, T=250)")
        axes[1].legend(frameon=False)
        fig.suptitle("Task 3 checkpoint robustness")
        fig.tight_layout()
        fig.savefig(figures / f"line_{metric}_epoch40_T250.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def _qualitative_grid(runs_dir: Path, figures: Path) -> None:
    """Predetermined samples 0–7 for selected configs."""
    configs = [
        ("eval_center_cr040_epoch_040_j10r1_T250_cond", "cond r=1"),
        ("eval_center_cr040_epoch_040_j10r10_T250_cond", "cond r=10"),
        ("eval_center_cr040_epoch_040_j10r1_T250_uncond", "uncond r=1"),
        ("eval_center_cr040_epoch_040_j10r10_T250_uncond", "uncond r=10"),
    ]
    n = len(QUAL_INDICES)
    fig, axes = plt.subplots(
        len(configs), n, figsize=(1.4 * n, 1.4 * len(configs)), squeeze=False
    )
    for row, (run_id, label) in enumerate(configs):
        preview = runs_dir / run_id / "previews"
        for col, si in enumerate(QUAL_INDICES):
            ax = axes[row][col]
            path = preview / f"sample_{si:02d}_prediction.png"
            if path.is_file():
                ax.imshow(np.asarray(Image.open(path)))
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
            if row == 0:
                ax.set_title(f"i={si}", fontsize=8)
    fig.suptitle("Task 3 qualitative grid (samples 0–7, cr=0.40)", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / "qualitative_grid_samples_0_7.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(task3_runs: Path, task2_results: Path) -> None:
    task3_runs = Path(task3_runs)
    out_root = task3_runs.parent if task3_runs.name == "runs" else PACKAGE_DIR
    tables = out_root / "tables"
    figures = out_root / "figures"
    report_path = out_root / "REPORT.md"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    results = load_and_analyze(task3_runs, task2_results)
    for name, df in results.items():
        if name == "input_metric_agreement_vs_task2":
            dump_json(tables / f"{name}.json", df.to_dict(orient="records"))
        df.to_csv(tables / f"{name}.csv", index=False)

    _plot_lines(results["absolute_metrics_epoch40"], figures)
    try:
        _qualitative_grid(task3_runs, figures)
    except Exception as exc:  # noqa: BLE001
        print(f"qualitative grid skipped: {exc}")

    inter = results["interaction_epoch40"]
    ddiff = results["interaction_D40_minus_D30"]
    lines = [
        "# Task 3 Report: Checkpoint Robustness (Epoch 40 vs Epoch 30, T=250)",
        "",
        "Same protocol as Task 2: properly respaced `T=250`, `j=10`, "
        "`r∈{1,5,10}`, `cr∈{0.40,0.50}`, `n=32`, seed `42` with per-image "
        "reseeding, identical CelebA indices/masks as Task 2.",
        "",
        "## Limitations",
        "",
        "- 32 evaluation images.",
        "- One inference realization per image/configuration.",
        "- Epoch-40 checkpoints are later points of the **same** training runs "
        "(not independent training-seed replication).",
        "",
        "## Correction families (Holm, per metric)",
        "",
        f"- `{FAMILY_WITHIN}`: 8 within-model contrasts (r5−r1, r10−r1).",
        f"- `{FAMILY_INTER40}`: 4 epoch-40 interactions.",
        f"- `{FAMILY_DDIFF}`: 4 direct `D40−D30` comparisons.",
        f"- `{FAMILY_ABS}`: 12 absolute epoch40−epoch30 config comparisons.",
        "",
        "Confidence intervals are **unadjusted** 95% paired-t intervals; "
        "bootstrap intervals use 10,000 resamples with seed 2027.",
        "",
        "Do **not** infer checkpoint differences from “significant here, "
        "nonsignificant there.” Use the direct `D40−D30` and absolute "
        "epoch40−epoch30 tables. A nonsignificant difference is **not** "
        "equivalence.",
        "",
        "## Absolute metrics (epoch 40)",
        "",
        "See `tables/absolute_metrics_epoch40.csv`.",
        "",
        "## Within-model contrasts (epoch 40)",
        "",
        "See `tables/within_model_contrasts_epoch40.csv`.",
        "",
        "## Interaction D40",
        "",
        "```text",
        "D40(i) = [C40(i,r) − C40(i,1)] − [U40(i,r) − U40(i,1)]",
        "```",
        "",
        "### PSNR interaction (epoch 40)",
        "",
        "| cr | contrast | mean D40 | p | p_Holm | d |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    ips = inter[inter.metric == "psnr_output"].sort_values(["center_ratio", "contrast"])
    holm_col = f"p_holm_{FAMILY_INTER40}"
    for _, row in ips.iterrows():
        lines.append(
            f"| {row.center_ratio:.2f} | {row.contrast} | "
            f"{row.interaction_mean:+.3f} | {row.p:.4g} | "
            f"{row[holm_col]:.4g} | {row.cohen_d_paired:+.2f} |"
        )

    lines.extend(
        [
            "",
            "## Direct comparison D40 − D30",
            "",
            "| cr | contrast | mean(D40−D30) | p | p_Holm | d |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    dps = ddiff[ddiff.metric == "psnr_output"].sort_values(["center_ratio", "contrast"])
    holm_d = f"p_holm_{FAMILY_DDIFF}"
    for _, row in dps.iterrows():
        lines.append(
            f"| {row.center_ratio:.2f} | {row.contrast} | "
            f"{row.delta:+.3f} | {row.p:.4g} | "
            f"{row[holm_d]:.4g} | {row.cohen_d_paired:+.2f} |"
        )

    lines.extend(
        [
            "",
            "## Tables",
            "",
            "- `tables/interaction_epoch30_task2.csv`",
            "- `tables/interaction_D40_minus_D30.csv`",
            "- `tables/absolute_epoch40_minus_epoch30.csv`",
            "- `tables/input_metric_agreement_vs_task2.json`",
            "",
            f"Task 2 reference: `{resolve_task2_runs_dir(task2_results)}`",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: analyze_task3_stats.py <task3_runs_dir> <task2_results_dir>"
        )
    main(Path(sys.argv[1]), Path(sys.argv[2]))
