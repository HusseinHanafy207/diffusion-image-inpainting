"""CPU tests for Task 3 protocol / store / stats (no CelebA / no checkpoints)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rebuttal.task3_checkpoint_robustness.lib.protocol import (
    RunConfig,
    build_run_grid,
    load_task2_eval_indices,
    resolve_task2_runs_dir,
)
from rebuttal.task3_checkpoint_robustness.lib.stats import analyze_task3
from rebuttal.task3_checkpoint_robustness.lib.store import RunStore


def _fake_df(seed: int, offset: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 32
    ds = np.arange(1000, 1000 + n)
    masks = [f"mask{i:02d}" for i in range(n)]
    return pd.DataFrame(
        {
            "sample_index": np.arange(n),
            "dataset_index": ds,
            "mask_sha256": masks,
            "psnr_input": 20 + rng.normal(0, 0.01, n),
            "ssim_input": 0.8 + rng.normal(0, 1e-4, n),
            "psnr_hole_input": 15 + rng.normal(0, 0.01, n),
            "psnr_output": 25 + offset + rng.normal(0, 1.0, n),
            "ssim_output": 0.7 + rng.normal(0, 0.02, n),
            "psnr_hole_output": 20 + offset + rng.normal(0, 1.0, n),
            "lpips_output": 0.2 + rng.normal(0, 0.02, n),
        }
    )


def test_run_grid_epoch40_and_order() -> None:
    runs = build_run_grid(
        conditioned_ckpt="c.pt",
        unconditional_ckpt="u.pt",
        conditioned_config="c.yaml",
        unconditional_config="u.yaml",
        data_dir="data/raw",
    )
    assert len(runs) == 12
    assert all(r.epoch == 40 for r in runs)
    assert all("epoch_040" in r.run_id for r in runs)
    assert all(r.center_ratio == 0.40 for r in runs[:6])
    assert all(r.center_ratio == 0.50 for r in runs[6:])
    assert "epoch_030" not in runs[0].run_id


def test_runconfig_rejects_wrong_epoch() -> None:
    try:
        RunConfig(
            model="conditioned",
            center_ratio=0.4,
            jump_length=10,
            jump_n_sample=1,
            num_timesteps=250,
            allow_unsafe_timesteps=False,
            seed=42,
            max_samples=32,
            checkpoint_path="c.pt",
            config_path="c.yaml",
            data_dir="d",
            epoch=30,
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "epoch=40" in str(exc)


def test_store_saves_arrays_and_blocks_overwrite(tmp_path: Path) -> None:
    run = RunConfig(
        model="conditioned",
        center_ratio=0.4,
        jump_length=10,
        jump_n_sample=1,
        num_timesteps=250,
        allow_unsafe_timesteps=False,
        seed=42,
        max_samples=32,
        checkpoint_path="c.pt",
        config_path="c.yaml",
        data_dir="d",
        checkpoint_sha256="abc",
    )
    store = RunStore(tmp_path, run)
    orig = torch.rand(1, 3, 8, 8)
    mask = torch.ones(1, 1, 8, 8)
    pred = torch.rand(1, 3, 8, 8)
    store.save_sample(
        sample_index=0,
        dataset_index=7,
        metrics={
            "psnr_input": 1.0,
            "ssim_input": 0.9,
            "psnr_hole_input": 1.1,
            "psnr_output": 2.0,
            "ssim_output": 0.8,
            "psnr_hole_output": 1.5,
            "lpips_output": 0.1,
        },
        mask_hash="deadbeef",
        nfe=250,
        wall_time_s=1.2,
        original=orig,
        mask=mask,
        prediction=pred,
        extra={"seed": 42},
    )
    assert store.is_complete(0)
    assert store.arrays_path(0).is_file()
    assert (store.preview_dir / "sample_00_prediction.png").is_file()
    try:
        store.save_sample(
            sample_index=0,
            dataset_index=7,
            metrics={
                "psnr_input": 1.0,
                "ssim_input": 0.9,
                "psnr_hole_input": 1.1,
                "psnr_output": 2.0,
                "ssim_output": 0.8,
                "psnr_hole_output": 1.5,
                "lpips_output": 0.1,
            },
            mask_hash="deadbeef",
            nfe=250,
            wall_time_s=1.2,
            original=orig,
            mask=mask,
            prediction=pred,
        )
        raise AssertionError("expected FileExistsError")
    except FileExistsError:
        pass


def test_load_task2_eval_indices(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    indices = list(range(32))
    payload = {
        "seed": 42,
        "max_samples": 32,
        "dataset_len": 19867,
        "indices": indices,
        "index_sha256": __import__("hashlib")
        .sha256(__import__("json").dumps(indices).encode())
        .hexdigest(),
    }
    (runs / "eval_indices.json").write_text(json.dumps(payload), encoding="utf-8")
    # create dummy run dirs so resolve works
    (runs / "eval_center_cr040_epoch_030_j10r1_T250_cond").mkdir()
    got = load_task2_eval_indices(resolve_task2_runs_dir(tmp_path))
    assert got["indices"] == indices


def test_align_and_analyze_synthetic() -> None:
    task3 = {}
    task2 = {}
    for model_i, model in enumerate(("conditioned", "unconditional")):
        for cr_i, cr in enumerate((0.40, 0.50)):
            for r in (1, 5, 10):
                # Interaction: conditioned improves with r more than uncond at e40.
                off40 = (0.5 * (r - 1) if model == "conditioned" else 0.1 * (r - 1)) + cr_i
                off30 = (1.5 * (r - 1) if model == "conditioned" else 0.1 * (r - 1)) + cr_i
                task3[(model, cr, r)] = _fake_df(10 + model_i * 100 + int(cr * 100) + r, off40)
                task2[(model, cr, r)] = _fake_df(10 + model_i * 100 + int(cr * 100) + r, off30)
                # Shared inputs / identity.
                task2[(model, cr, r)][ ["psnr_input", "ssim_input", "psnr_hole_input", "dataset_index", "mask_sha256"] ] = \
                    task3[(model, cr, r)][ ["psnr_input", "ssim_input", "psnr_hole_input", "dataset_index", "mask_sha256"] ]

    out = analyze_task3(task3, task2)
    assert len(out["absolute_metrics_epoch40"]) == 12
    assert len(out["within_model_contrasts_epoch40"]) == 32  # 2*2*2*4 metrics
    assert len(out["interaction_epoch40"]) == 16  # 2*2*4
    assert len(out["interaction_D40_minus_D30"]) == 16
    assert len(out["absolute_epoch40_minus_epoch30"]) == 48  # 12*4
    # Holm family sizes
    w = out["within_model_contrasts_epoch40"]
    assert w[w.metric == "psnr_output"][f"p_holm_{'within_model_epoch40'}"].notna().sum() == 8


def test_checkpoint_hash_mismatch_blocks_resume(tmp_path: Path) -> None:
    run_a = RunConfig(
        model="conditioned",
        center_ratio=0.4,
        jump_length=10,
        jump_n_sample=1,
        num_timesteps=250,
        allow_unsafe_timesteps=False,
        seed=42,
        max_samples=32,
        checkpoint_path="c.pt",
        config_path="c.yaml",
        data_dir="d",
        checkpoint_sha256="aaa",
    )
    RunStore(tmp_path, run_a)
    run_b = RunConfig(**{**run_a.to_dict(), "checkpoint_sha256": "bbb"})
    try:
        RunStore(tmp_path, run_b)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "hash mismatch" in str(exc).lower()
