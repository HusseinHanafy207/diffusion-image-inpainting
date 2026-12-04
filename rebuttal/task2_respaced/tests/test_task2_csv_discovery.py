from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rebuttal.task2_respaced.lib.stats import discover_task2_csvs


def test_discover_parses_cond_and_uncond(tmp_path: Path) -> None:
    runs = tmp_path
    cases = [
        ("conditioned", 0.4, 1, "eval_center_cr040_epoch_030_j10r1_T250_cond"),
        ("unconditional", 0.4, 5, "eval_center_cr040_epoch_030_j10r5_T250_uncond"),
        ("conditioned", 0.5, 10, "eval_center_cr050_epoch_030_j10r10_T250_cond"),
    ]
    for model, cr, r, run_id in cases:
        d = runs / run_id
        d.mkdir(parents=True)
        (d / f"{run_id}.csv").write_text("x\n1\n", encoding="utf-8")
    found = discover_task2_csvs(runs)
    assert found[("conditioned", 0.4, 1)].name.endswith("_cond.csv")
    assert found[("unconditional", 0.4, 5)].name.endswith("_uncond.csv")
    assert ("conditioned", 0.5, 10) in found
