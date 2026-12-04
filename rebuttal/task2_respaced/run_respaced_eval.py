#!/usr/bin/env python
"""Resumable Task 2 evaluation: RePaint under properly respaced T=250.

Designed for Kaggle T4 execution. Supports incremental saves, HF restore/sync,
and forbids unsafe timestep truncation.

Example (Kaggle):
  python rebuttal/task2_respaced/run_respaced_eval.py \\
    --data-dir /kaggle/working/data/raw \\
    --conditioned-ckpt /kaggle/working/checkpoints/epoch_030_conditioned.pt \\
    --unconditional-ckpt /kaggle/working/checkpoints/epoch_030_unconditioned.pt \\
    --out-dir /kaggle/working/rebuttal/task2_respaced/runs \\
    --hf-repo-id HusseinHamouda/Diffusion-Inpainting-checkpoints \\
    --hf-token \"$HF_TOKEN\" \\
    --restore-from-hf \\
    --sync-every 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from generative_models.utils.device import get_device
from image_inpainting.datasets import get_base_dataset
from image_inpainting.diffusion import inpaint, load_checkpoint_for_inpaint
from image_inpainting.evaluation import compute_metrics
from image_inpainting.masks import MaskGenerator, MaskType

from rebuttal.task2_respaced.lib.eval_protocol import (
    DEFAULT_CRS,
    DEFAULT_N,
    DEFAULT_RESPACED_T,
    DEFAULT_RS,
    DEFAULT_SEED,
    RunConfig,
    build_run_grid,
    count_repaint_nfes,
    dump_json,
    mask_sha256,
    paper_eval_indices,
    respacing_diagnostics,
    sha256_file,
)
from rebuttal.task2_respaced.lib.hf_sync import HFSync
from rebuttal.task2_respaced.lib.resume_store import RunStore


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task 2 respaced T=250 RePaint eval")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--conditioned-ckpt", type=Path, required=True)
    p.add_argument("--unconditional-ckpt", type=Path, required=True)
    p.add_argument(
        "--conditioned-config",
        type=Path,
        default=_REPO_ROOT / "configs" / "celeba.yaml",
    )
    p.add_argument(
        "--unconditional-config",
        type=Path,
        default=_REPO_ROOT / "configs" / "celeba_unconditional.yaml",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "rebuttal" / "task2_respaced" / "runs",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-samples", type=int, default=DEFAULT_N)
    p.add_argument("--jump-length", type=int, default=10)
    p.add_argument("--num-timesteps", type=int, default=DEFAULT_RESPACED_T)
    p.add_argument("--center-ratios", type=float, nargs="+", default=list(DEFAULT_CRS))
    p.add_argument("--rs", type=int, nargs="+", default=list(DEFAULT_RS))
    p.add_argument(
        "--reference-results-dir",
        type=Path,
        default=_REPO_ROOT / "Results",
    )
    p.add_argument("--hf-repo-id", type=str, default="")
    p.add_argument("--hf-token", type=str, default="")
    p.add_argument("--hf-remote-prefix", type=str, default="rebuttal/task2_respaced")
    p.add_argument(
        "--sync-every",
        type=int,
        default=32,
        help="Sync a run folder to HF after this many new samples (default 32=end of config).",
    )
    p.add_argument("--restore-from-hf", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--lpips", action="store_true", default=True)
    p.add_argument("--no-lpips", action="store_false", dest="lpips")
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument("--download-celeba", action="store_true")
    return p.parse_args()


def task2_root_from_out_dir(out_dir: Path) -> Path:
    """``.../rebuttal/task2_respaced/runs`` → ``.../rebuttal/task2_respaced``."""
    return Path(out_dir).resolve().parent


def repo_root_from_out_dir(out_dir: Path) -> Path:
    """``.../rebuttal/task2_respaced/runs`` → repo root."""
    return Path(out_dir).resolve().parents[1]


def maybe_hf(args: argparse.Namespace) -> HFSync | None:
    if not args.hf_repo_id:
        return None
    if not args.hf_token:
        raise SystemExit("--hf-repo-id set but --hf-token is empty")
    return HFSync(
        repo_id=args.hf_repo_id,
        token=args.hf_token,
        remote_prefix=args.hf_remote_prefix,
    )


def sync_run_files(hf: HFSync, out_dir: Path, store: RunStore) -> None:
    """One Hub commit per run folder (avoids HF 128 commits/hour limit)."""
    root = task2_root_from_out_dir(out_dir)
    rel = store.run_dir.relative_to(root)
    hf.upload_folder(
        store.run_dir,
        rel,
        raise_on_fail=False,  # never abort GPU eval because of HF sync
    )


def sync_manifests(hf: HFSync, out_dir: Path) -> None:
    """Upload top-level manifest JSONs in one Hub commit (soft-fail)."""
    root = task2_root_from_out_dir(out_dir)
    names = (
        "experiment_manifest.json",
        "eval_indices.json",
        "hf_access.json",
        "benchmark_estimate.json",
    )
    rels = [
        (out_dir / name).relative_to(root)
        for name in names
        if (out_dir / name).exists()
    ]
    if rels:
        hf.upload_files_one_commit(
            root, rels, raise_on_fail=False, commit_message="Task2 manifests"
        )


def restore_from_hf(hf: HFSync, out_dir: Path) -> None:
    # Place files under repo-like root so remote
    # rebuttal/task2_respaced/... maps onto local out_dir parent tree.
    local_repo = repo_root_from_out_dir(out_dir)
    hf.download_prefix(local_repo, raise_on_fail=False)


def validate_checkpoint(
    ckpt_path: Path,
    *,
    expect_unconditional: bool,
    config_path: Path,
    device: torch.device,
) -> tuple[dict[str, Any], Any, Any, dict[str, Any], dict[str, Any]]:
    model, scheduler, config, checkpoint = load_checkpoint_for_inpaint(
        ckpt_path,
        device=device,
        config_path=config_path,
        unconditional=expect_unconditional,
    )
    info = {
        "path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "epoch": checkpoint.get("epoch"),
        "training_mode_config": config.get("training_mode"),
        "expect_unconditional": expect_unconditional,
        "num_timesteps": int(scheduler.num_timesteps),
        "image_size": int(config.get("image_size", 64)),
        "beta_start": float(config.get("beta_start", 1e-4)),
        "beta_end": float(config.get("beta_end", 0.02)),
    }
    if int(scheduler.num_timesteps) != 1000:
        raise ValueError(f"expected trained T=1000, got {scheduler.num_timesteps}")
    if int(checkpoint.get("epoch", -1)) != 30:
        info["epoch_warning"] = f"expected epoch 30, found {checkpoint.get('epoch')}"
    return info, model, scheduler, config, checkpoint


def reference_csv(results_dir: Path, cr: float) -> Path:
    cr_tag = f"{cr:.2f}".replace(".", "")
    return results_dir / f"eval_center_cr{cr_tag}_epoch_030_j10r1_conditioned.csv"


def verify_against_paper_inputs(
    *,
    originals: torch.Tensor,
    masked: torch.Tensor,
    masks: torch.Tensor,
    sample_index: int,
    cr: float,
    results_dir: Path,
) -> dict[str, Any]:
    import pandas as pd

    in_m = compute_metrics(masked, originals, mask=masks)
    ref_path = reference_csv(results_dir, cr)
    if not ref_path.exists():
        return {"checked": False, "reason": f"missing {ref_path.name}"}
    ref = pd.read_csv(ref_path).iloc[sample_index]
    diffs = {
        "psnr_input": abs(float(in_m["psnr"]) - float(ref["psnr_input"])),
        "ssim_input": abs(float(in_m["ssim"]) - float(ref["ssim_input"])),
        "psnr_hole_input": abs(float(in_m["psnr_hole"]) - float(ref["psnr_hole_input"])),
    }
    return {
        "checked": True,
        "ok": all(v < 1e-8 for v in diffs.values()),
        "diffs": diffs,
        "reference_csv": ref_path.name,
    }


def run_one_config(
    run: RunConfig,
    *,
    args: argparse.Namespace,
    device: torch.device,
    indices: list[int],
    base_dataset,
    lpips_fn,
    hf: HFSync | None,
    model_cache: dict[str, Any],
) -> RunStore:
    store = RunStore(args.out_dir, run)
    nfe = count_repaint_nfes(run.num_timesteps, run.jump_length, run.jump_n_sample)

    if run.model not in model_cache:
        info, model, scheduler, config, _ = validate_checkpoint(
            Path(run.checkpoint_path),
            expect_unconditional=(run.model == "unconditional"),
            config_path=Path(run.config_path),
            device=device,
        )
        diag = respacing_diagnostics(scheduler, run.num_timesteps)
        model_cache[run.model] = {
            "model": model,
            "scheduler": scheduler,
            "config": config,
            "checkpoint_info": info,
            "respacing": diag,
        }
        dump_json(store.run_dir / "checkpoint_info.json", info)
        dump_json(store.run_dir / "respacing_diagnostics.json", diag)

    model = model_cache[run.model]["model"]
    scheduler = model_cache[run.model]["scheduler"]
    mask_gen = MaskGenerator(image_size=run.image_size, center_ratio=run.center_ratio)
    completed_since_sync = 0

    for sample_index, dataset_index in enumerate(indices):
        if sample_index >= run.max_samples:
            break
        if store.is_complete(sample_index):
            continue

        seed_i = int(run.seed) + int(sample_index)
        torch.manual_seed(seed_i)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed_i)

        item = base_dataset[dataset_index]
        image = item[0] if isinstance(item, (tuple, list)) else item
        original = image.unsqueeze(0).to(device=device, dtype=torch.float32)
        mask = mask_gen(1, mask_type=MaskType.CENTER, device=device)
        masked = original * mask

        verify = verify_against_paper_inputs(
            originals=original,
            masked=masked,
            masks=mask,
            sample_index=sample_index,
            cr=run.center_ratio,
            results_dir=args.reference_results_dir,
        )
        if verify.get("checked") and not verify.get("ok"):
            raise RuntimeError(
                f"Input-metric mismatch sample={sample_index} "
                f"dataset_index={dataset_index}: {verify}"
            )

        t0 = time.perf_counter()
        pred = inpaint(
            model,
            scheduler,
            masked,
            mask,
            original=original,
            num_timesteps=run.num_timesteps,
            jump_length=run.jump_length,
            jump_n_sample=run.jump_n_sample,
            show_progress=False,
            allow_unsafe_timesteps=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0

        out_m = compute_metrics(pred, original, mask=mask, lpips_fn=lpips_fn)
        in_m = compute_metrics(masked, original, mask=mask)
        metrics = {
            "psnr_input": float(in_m["psnr"]),
            "ssim_input": float(in_m["ssim"]),
            "psnr_hole_input": float(in_m["psnr_hole"]),
            "psnr_output": float(out_m["psnr"]),
            "ssim_output": float(out_m["ssim"]),
            "psnr_hole_output": float(out_m["psnr_hole"]),
        }
        if lpips_fn is not None:
            metrics["lpips_output"] = float(out_m["lpips"])

        store.save_sample(
            sample_index=sample_index,
            dataset_index=int(dataset_index),
            metrics=metrics,
            mask_hash=mask_sha256(mask),
            nfe=nfe,
            wall_time_s=wall,
            prediction=pred[0] if args.save_predictions else None,
            extra={"input_verify": verify, "seed": seed_i},
        )
        store.write_aggregates(
            {
                "checkpoint_sha256": model_cache[run.model]["checkpoint_info"]["sha256"],
                "schedule_mode": "respaced",
                "trained_t": 1000,
                "respaced_t": run.num_timesteps,
            }
        )
        completed_since_sync += 1
        print(
            f"[{run.run_id}] sample {sample_index:02d}/{run.max_samples - 1} "
            f"dataset_index={dataset_index} "
            f"PSNR={metrics['psnr_output']:.3f} time={wall:.1f}s NFE={nfe}",
            flush=True,
        )
        if hf is not None and completed_since_sync >= args.sync_every:
            sync_run_files(hf, args.out_dir, store)
            completed_since_sync = 0

    store.write_aggregates(
        {
            "checkpoint_sha256": model_cache[run.model]["checkpoint_info"]["sha256"],
            "schedule_mode": "respaced",
            "trained_t": 1000,
            "respaced_t": run.num_timesteps,
        }
    )
    if hf is not None:
        sync_run_files(hf, args.out_dir, store)
    return store


def main() -> None:
    args = parse_args()
    if int(args.num_timesteps) != DEFAULT_RESPACED_T:
        raise SystemExit(f"Task 2 requires --num-timesteps {DEFAULT_RESPACED_T}")

    device = get_device() if args.device == "auto" else torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hf = maybe_hf(args)
    if hf is not None:
        access = hf.verify_access()
        dump_json(args.out_dir / "hf_access.json", access)
        print(f"HF access ok repo={args.hf_repo_id} user={access.get('user')}")
        if args.restore_from_hf:
            print("Restoring Task 2 progress from Hugging Face…")
            restore_from_hf(hf, args.out_dir)

    cond_info, _, cond_sched, _, _ = validate_checkpoint(
        args.conditioned_ckpt,
        expect_unconditional=False,
        config_path=args.conditioned_config,
        device=device,
    )
    uncond_info, _, uncond_sched, _, _ = validate_checkpoint(
        args.unconditional_ckpt,
        expect_unconditional=True,
        config_path=args.unconditional_config,
        device=device,
    )
    dump_json(
        args.out_dir / "experiment_manifest.json",
        {
            "task": "task2_respaced_t250",
            "device": str(device),
            "seed": args.seed,
            "max_samples": args.max_samples,
            "num_timesteps": args.num_timesteps,
            "jump_length": args.jump_length,
            "rs": list(args.rs),
            "center_ratios": list(args.center_ratios),
            "allow_unsafe_timesteps": False,
            "conditioned_checkpoint": cond_info,
            "unconditional_checkpoint": uncond_info,
            "respacing_conditioned": respacing_diagnostics(cond_sched, args.num_timesteps),
            "respacing_unconditional": respacing_diagnostics(
                uncond_sched, args.num_timesteps
            ),
            "precision": "fp32",
            "note_jump_span": (
                "j=10 under respaced T=250 covers a larger fraction of the "
                "original diffusion-time axis than j=10 under full T=1000."
            ),
        },
    )

    base = get_base_dataset(
        "CelebA",
        args.data_dir,
        train=False,
        image_size=64,
        download=bool(args.download_celeba),
    )
    indices = paper_eval_indices(len(base), seed=args.seed, max_samples=args.max_samples)
    dump_json(
        args.out_dir / "eval_indices.json",
        {
            "seed": args.seed,
            "max_samples": args.max_samples,
            "dataset_len": len(base),
            "indices": indices,
            "index_sha256": hashlib.sha256(
                json.dumps(indices).encode("utf-8")
            ).hexdigest(),
        },
    )

    lpips_fn = None
    if args.lpips:
        import lpips

        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    runs = build_run_grid(
        conditioned_ckpt=args.conditioned_ckpt,
        unconditional_ckpt=args.unconditional_ckpt,
        conditioned_config=args.conditioned_config,
        unconditional_config=args.unconditional_config,
        data_dir=args.data_dir,
        center_ratios=args.center_ratios,
        rs=args.rs,
        jump_length=args.jump_length,
        num_timesteps=args.num_timesteps,
        seed=args.seed,
        max_samples=args.max_samples,
    )

    if args.smoke_only or args.benchmark_only:
        run0 = runs[0]
        run = RunConfig(**{**run0.to_dict(), "max_samples": 1})
        t0 = time.perf_counter()
        store = run_one_config(
            run,
            args=args,
            device=device,
            indices=indices[:1],
            base_dataset=base,
            lpips_fn=lpips_fn,
            hf=None,
            model_cache={},
        )
        elapsed = time.perf_counter() - t0
        row = store.load_rows()[0]
        # Scale NFEs relative to this config's r to rough-estimate the grid.
        nfe_r = {r: count_repaint_nfes(args.num_timesteps, args.jump_length, r) for r in args.rs}
        base_nfe = float(row["nfe"])
        secs_per_nfe = float(row["wall_time_s"]) / max(base_nfe, 1.0)
        total_nfe = sum(nfe_r[r] for r in args.rs) * len(args.center_ratios) * 2 * args.max_samples
        estimate = {
            "smoke_wall_s": elapsed,
            "sample_wall_s": row["wall_time_s"],
            "nfe_this_config": row["nfe"],
            "nfe_by_r": nfe_r,
            "estimated_full_grid_hours_nfe_scaled": (total_nfe * secs_per_nfe) / 3600.0,
            "note": (
                "Estimate scales wall time by NFE across the 12 configs; "
                "actual GPU utilization may differ."
            ),
        }
        dump_json(args.out_dir / "benchmark_estimate.json", estimate)
        print(json.dumps(estimate, indent=2))
        return

    model_cache: dict[str, Any] = {}
    for run in runs:
        print(f"=== Starting {run.run_id} ===", flush=True)
        run_one_config(
            run,
            args=args,
            device=device,
            indices=indices,
            base_dataset=base,
            lpips_fn=lpips_fn,
            hf=hf,
            model_cache=model_cache,
        )
        print(f"=== Finished {run.run_id} ===", flush=True)

    if hf is not None:
        sync_manifests(hf, args.out_dir)
    print("Task 2 evaluation complete.")


if __name__ == "__main__":
    main()
