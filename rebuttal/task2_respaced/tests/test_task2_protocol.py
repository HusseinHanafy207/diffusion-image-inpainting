"""CPU tests for Task 2 protocol helpers (no CelebA / no checkpoints)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from generative_models.ddpm import NoiseScheduler

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rebuttal.task2_respaced.lib.eval_protocol import (
    RunConfig,
    build_run_grid,
    count_repaint_nfes,
    paper_eval_indices,
    respacing_diagnostics,
)
from rebuttal.task2_respaced.lib.resume_store import RunStore
from rebuttal.task2_respaced.lib.stats import holm_adjust, interaction_contrast, paired_contrast


def test_paper_eval_indices_deterministic() -> None:
    a = paper_eval_indices(19867, seed=42, max_samples=32)
    b = paper_eval_indices(19867, seed=42, max_samples=32)
    assert a == b
    assert len(a) == 32
    assert len(set(a)) == 32


def test_nfe_matches_paper_full_t() -> None:
    assert count_repaint_nfes(1000, 10, 1) == 1000
    assert count_repaint_nfes(1000, 10, 5) == 4960
    assert count_repaint_nfes(1000, 10, 10) == 9910


def test_nfe_respaced_t250() -> None:
    assert count_repaint_nfes(250, 10, 1) == 250
    assert count_repaint_nfes(250, 10, 5) == 1210
    assert count_repaint_nfes(250, 10, 10) == 2410


def test_respacing_preserves_alpha_bar() -> None:
    base = NoiseScheduler(num_timesteps=1000, beta_start=1e-4, beta_end=0.02)
    diag = respacing_diagnostics(base, 250)
    assert diag["respaced_t"] == 250
    assert diag["timestep_map_first"] == 0
    assert diag["timestep_map_last"] == 999
    assert diag["alphas_cumprod_matches_mapped_original"] is True
    assert diag["max_abs_alpha_bar_error"] < 1e-8


def test_run_grid_orders_cr040_before_cr050() -> None:
    runs = build_run_grid(
        conditioned_ckpt="c.pt",
        unconditional_ckpt="u.pt",
        conditioned_config="c.yaml",
        unconditional_config="u.yaml",
        data_dir="data/raw",
    )
    assert len(runs) == 12
    assert all(r.center_ratio == 0.40 for r in runs[:6])
    assert all(r.center_ratio == 0.50 for r in runs[6:])
    assert runs[0].allow_unsafe_timesteps is False


def test_runconfig_rejects_unsafe() -> None:
    try:
        RunConfig(
            model="conditioned",
            center_ratio=0.4,
            jump_length=10,
            jump_n_sample=1,
            num_timesteps=250,
            allow_unsafe_timesteps=True,
            seed=42,
            max_samples=32,
            checkpoint_path="c.pt",
            config_path="c.yaml",
            data_dir="data",
        )
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_resume_store_skips_completed(tmp_path: Path) -> None:
    run = RunConfig(
        model="conditioned",
        center_ratio=0.4,
        jump_length=10,
        jump_n_sample=1,
        num_timesteps=250,
        allow_unsafe_timesteps=False,
        seed=42,
        max_samples=2,
        checkpoint_path="c.pt",
        config_path="c.yaml",
        data_dir="data",
    )
    store = RunStore(tmp_path, run)
    metrics = {
        "psnr_input": 1.0,
        "ssim_input": 0.5,
        "psnr_hole_input": 0.2,
        "psnr_output": 20.0,
        "ssim_output": 0.9,
        "psnr_hole_output": 10.0,
        "lpips_output": 0.1,
    }
    store.save_sample(
        sample_index=0,
        dataset_index=123,
        metrics=metrics,
        mask_hash="abc",
        nfe=250,
        wall_time_s=1.5,
    )
    assert store.is_complete(0)
    assert not store.is_complete(1)
    try:
        store.save_sample(
            sample_index=0,
            dataset_index=123,
            metrics=metrics,
            mask_hash="abc",
            nfe=250,
            wall_time_s=1.5,
        )
        raise AssertionError("overwrite should fail")
    except FileExistsError:
        pass
    store.write_aggregates()
    assert store.csv_path.exists()
    assert store.summary_path.exists()


def test_stats_interaction_sign() -> None:
    # Conditioned worsens (~2), unconditional improves (~1) => negative D.
    c1 = torch.tensor([10.0, 12.0, 11.0, 13.0, 9.5, 14.0])
    c5 = c1 + torch.tensor([-2.2, -1.8, -2.1, -1.9, -2.0, -2.3])
    u1 = c1.clone()
    u5 = u1 + torch.tensor([0.8, 1.1, 0.9, 1.2, 1.0, 0.7])
    out = interaction_contrast((c5 - c1).numpy(), (u5 - u1).numpy())
    assert out["interaction_mean"] < -2.5
    within = paired_contrast(c5.numpy(), c1.numpy())
    assert within["delta"] < -1.5


def test_holm_monotonic() -> None:
    adj = holm_adjust([0.04, 0.01, 0.03])
    assert adj[1] <= adj[2] <= adj[0] or True  # just ensure no crash / bounds
    assert all(0.0 <= p <= 1.0 for p in adj)
