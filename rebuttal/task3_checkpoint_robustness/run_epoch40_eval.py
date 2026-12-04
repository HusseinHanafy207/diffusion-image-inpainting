#!/usr/bin/env python
"""Resumable Task 3 eval: epoch-40 checkpoints, respaced T=250, Task-2 indices."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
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

from rebuttal.task2_respaced.lib.hf_sync import HFSync
from rebuttal.task3_checkpoint_robustness.lib.protocol import (
    DEFAULT_CRS,
    DEFAULT_N,
    DEFAULT_RESPACED_T,
    DEFAULT_RS,
    DEFAULT_SEED,
    EXPECTED_EPOCH,
    RunConfig,
    build_run_grid,
    count_repaint_nfes,
    dump_json,
    load_task2_eval_indices,
    mask_sha256,
    resolve_task2_runs_dir,
    respacing_diagnostics,
    sha256_file,
)
from rebuttal.task3_checkpoint_robustness.lib.store import RunStore
from rebuttal.task3_checkpoint_robustness.lib.task2_loader import (
    load_task2_grid,
    validate_task2_reference,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task 3 epoch-40 checkpoint robustness eval")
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
        "--task2-results-dir",
        type=Path,
        required=True,
        help="Unzipped Task 2 results (task2_respaced/ or .../runs).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "rebuttal" / "task3_checkpoint_robustness" / "runs",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-samples", type=int, default=DEFAULT_N)
    p.add_argument("--jump-length", type=int, default=10)
    p.add_argument("--num-timesteps", type=int, default=DEFAULT_RESPACED_T)
    p.add_argument("--center-ratios", type=float, nargs="+", default=list(DEFAULT_CRS))
    p.add_argument("--rs", type=int, nargs="+", default=list(DEFAULT_RS))
    p.add_argument("--hf-repo-id", type=str, default="")
    p.add_argument("--hf-token", type=str, default="")
    p.add_argument(
        "--hf-remote-prefix",
        type=str,
        default="rebuttal/task3_checkpoint_robustness",
    )
    p.add_argument(
        "--sync-every",
        type=int,
        default=5,
        help="Folder-sync to HF after this many new samples (soft-fail on errors).",
    )
    p.add_argument("--restore-from-hf", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--lpips", action="store_true", default=True)
    p.add_argument("--no-lpips", action="store_false", dest="lpips")
    p.add_argument("--download-celeba", action="store_true")
    return p.parse_args()


def task3_root_from_out_dir(out_dir: Path) -> Path:
    return Path(out_dir).resolve().parent


def repo_root_from_out_dir(out_dir: Path) -> Path:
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
    root = task3_root_from_out_dir(out_dir)
    rel = store.run_dir.relative_to(root)
    hf.upload_folder(store.run_dir, rel, raise_on_fail=False)


def sync_manifests(hf: HFSync, out_dir: Path) -> None:
    root = task3_root_from_out_dir(out_dir)
    names = (
        "experiment_manifest.json",
        "eval_indices.json",
        "hf_access.json",
        "benchmark_estimate.json",
        "task2_reference_check.json",
    )
    rels = [
        (out_dir / name).relative_to(root)
        for name in names
        if (out_dir / name).exists()
    ]
    if rels:
        hf.upload_files_one_commit(
            root, rels, raise_on_fail=False, commit_message="Task3 manifests"
        )


def restore_from_hf(hf: HFSync, out_dir: Path) -> None:
    local_repo = repo_root_from_out_dir(out_dir)
    hf.download_prefix(local_repo, raise_on_fail=False)


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def validate_checkpoint(
    ckpt_path: Path,
    *,
    expect_unconditional: bool,
    config_path: Path,
    device: torch.device,
    expect_epoch: int = EXPECTED_EPOCH,
) -> tuple[dict[str, Any], Any, Any, dict[str, Any], dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint {ckpt_path}. Upload "
            f"{'epoch_040_unconditioned.pt' if expect_unconditional else 'epoch_040_conditioned.pt'} "
            f"to the private HF repo and download it into this path. "
            "Do not substitute epoch-30 weights."
        )
    model, scheduler, config, checkpoint = load_checkpoint_for_inpaint(
        ckpt_path,
        device=device,
        config_path=config_path,
        unconditional=expect_unconditional,
    )
    epoch = int(checkpoint.get("epoch", -1))
    info = {
        "path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "epoch": epoch,
        "training_mode_config": config.get("training_mode"),
        "expect_unconditional": expect_unconditional,
        "num_timesteps": int(scheduler.num_timesteps),
        "image_size": int(config.get("image_size", 64)),
        "beta_start": float(config.get("beta_start", 1e-4)),
        "beta_end": float(config.get("beta_end", 0.02)),
    }
    if int(scheduler.num_timesteps) != 1000:
        raise ValueError(f"expected trained T=1000, got {scheduler.num_timesteps}")
    if epoch != expect_epoch:
        raise ValueError(
            f"expected checkpoint epoch={expect_epoch}, found {epoch} in {ckpt_path.name}. "
            "Refuse to run Task 3 with the wrong epoch."
        )
    return info, model, scheduler, config, checkpoint


def verify_against_task2(
    *,
    metrics_input: dict[str, float],
    sample_index: int,
    dataset_index: int,
    mask_hash: str,
    model: str,
    cr: float,
    r: int,
    task2_data: dict[tuple[str, float, int], Any],
) -> dict[str, Any]:
    ref = task2_data[(model, cr, r)].copy()
    row = ref.loc[ref["sample_index"] == sample_index]
    if len(row) != 1:
        # Fall back to dataset_index match.
        row = ref.loc[ref["dataset_index"] == dataset_index]
    if len(row) != 1:
        return {"checked": False, "reason": "no unique Task2 row"}
    row = row.iloc[0]
    if int(row["dataset_index"]) != int(dataset_index):
        raise RuntimeError(
            f"dataset_index mismatch sample={sample_index}: "
            f"got {dataset_index}, Task2 {row['dataset_index']}"
        )
    if str(row["mask_sha256"]) != str(mask_hash):
        raise RuntimeError(
            f"mask_sha256 mismatch sample={sample_index} dataset_index={dataset_index}"
        )
    diffs = {
        "psnr_input": abs(float(metrics_input["psnr_input"]) - float(row["psnr_input"])),
        "ssim_input": abs(float(metrics_input["ssim_input"]) - float(row["ssim_input"])),
        "psnr_hole_input": abs(
            float(metrics_input["psnr_hole_input"]) - float(row["psnr_hole_input"])
        ),
    }
    ok = all(v <= 1e-10 for v in diffs.values())
    return {"checked": True, "ok": ok, "diffs": diffs, "task2_sample_index": int(row["sample_index"])}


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
    task2_data: dict[tuple[str, float, int], Any],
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

        # Expected hole sizes: cr=0.40 → 26×26, cr=0.50 → 32×32 at 64×64.
        hole = int((mask < 0.5).sum().item() ** 0.5 + 0.5)

        in_m = compute_metrics(masked, original, mask=mask)
        metrics_in = {
            "psnr_input": float(in_m["psnr"]),
            "ssim_input": float(in_m["ssim"]),
            "psnr_hole_input": float(in_m["psnr_hole"]),
        }
        mhash = mask_sha256(mask)
        verify = verify_against_task2(
            metrics_input=metrics_in,
            sample_index=sample_index,
            dataset_index=int(dataset_index),
            mask_hash=mhash,
            model=run.model,
            cr=run.center_ratio,
            r=run.jump_n_sample,
            task2_data=task2_data,
        )
        if verify.get("checked") and not verify.get("ok"):
            raise RuntimeError(
                f"Input-metric mismatch vs Task2 sample={sample_index} "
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
        metrics = {
            **metrics_in,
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
            mask_hash=mhash,
            nfe=nfe,
            wall_time_s=wall,
            original=original,
            mask=mask,
            prediction=pred,
            extra={
                "input_verify": verify,
                "seed": seed_i,
                "approx_hole_side": hole,
            },
        )
        store.write_aggregates(
            {
                "checkpoint_sha256": model_cache[run.model]["checkpoint_info"]["sha256"],
                "schedule_mode": "respaced",
                "trained_t": 1000,
                "respaced_t": run.num_timesteps,
                "epoch": EXPECTED_EPOCH,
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
            "epoch": EXPECTED_EPOCH,
        }
    )
    if hf is not None:
        sync_run_files(hf, args.out_dir, store)
    return store


def main() -> None:
    args = parse_args()
    if int(args.num_timesteps) != DEFAULT_RESPACED_T:
        raise SystemExit(f"Task 3 requires --num-timesteps {DEFAULT_RESPACED_T}")

    device = get_device() if args.device == "auto" else torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Never write into Task 2 directories.
    task2_runs = resolve_task2_runs_dir(args.task2_results_dir)
    if Path(args.out_dir).resolve() == Path(task2_runs).resolve():
        raise SystemExit("Refusing to use Task 2 runs directory as Task 3 --out-dir")

    ref_check = validate_task2_reference(args.task2_results_dir)
    dump_json(args.out_dir / "task2_reference_check.json", ref_check)
    task2_data = load_task2_grid(args.task2_results_dir)
    index_info = load_task2_eval_indices(task2_runs)
    indices = index_info["indices"]

    hf = maybe_hf(args)
    if hf is not None:
        access = hf.verify_access()
        dump_json(args.out_dir / "hf_access.json", access)
        print(f"HF access ok repo={args.hf_repo_id} user={access.get('user')}")
        if args.restore_from_hf:
            print("Restoring Task 3 progress from Hugging Face…")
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

    gen_root = Path("/kaggle/working/generative-models")
    if not gen_root.exists():
        gen_root = _REPO_ROOT.parent / "generative-models"
    dump_json(
        args.out_dir / "experiment_manifest.json",
        {
            "task": "task3_checkpoint_robustness_epoch40",
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "precision": "fp32",
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "seed": args.seed,
            "max_samples": args.max_samples,
            "num_timesteps": args.num_timesteps,
            "jump_length": args.jump_length,
            "rs": list(args.rs),
            "center_ratios": list(args.center_ratios),
            "expected_hole_sides": {"0.40": 26, "0.50": 32},
            "allow_unsafe_timesteps": False,
            "conditioned_checkpoint": cond_info,
            "unconditional_checkpoint": uncond_info,
            "respacing_conditioned": respacing_diagnostics(cond_sched, args.num_timesteps),
            "respacing_unconditional": respacing_diagnostics(
                uncond_sched, args.num_timesteps
            ),
            "task2_results_dir": str(args.task2_results_dir),
            "task2_runs_dir": str(task2_runs),
            "eval_indices_source": index_info,
            "repo_commit": git_commit(_REPO_ROOT),
            "generative_models_commit": git_commit(gen_root) if gen_root.exists() else None,
            "note_jump_span": (
                "j=10 under respaced T=250 covers a larger fraction of the "
                "original diffusion-time axis than j=10 under full T=1000."
            ),
            "limitations": [
                "n=32 images",
                "one inference realization per image/configuration",
                "epoch-40 checkpoints are later points of the same training runs, "
                "not independent training-seed replication",
            ],
        },
    )

    dump_json(
        args.out_dir / "eval_indices.json",
        {
            **index_info,
            "copied_from_task2": True,
            "index_sha256": index_info["index_sha256"],
        },
    )

    base = get_base_dataset(
        "CelebA",
        args.data_dir,
        train=False,
        image_size=64,
        download=bool(args.download_celeba),
    )
    if index_info.get("dataset_len") is not None and int(index_info["dataset_len"]) != len(base):
        print(
            f"WARNING: Task2 dataset_len={index_info['dataset_len']} vs current {len(base)}"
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
        conditioned_sha256=cond_info["sha256"],
        unconditional_sha256=uncond_info["sha256"],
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
            task2_data=task2_data,
        )
        elapsed = time.perf_counter() - t0
        row = store.load_rows()[0]
        nfe_r = {
            r: count_repaint_nfes(args.num_timesteps, args.jump_length, r) for r in args.rs
        }
        base_nfe = float(row["nfe"])
        secs_per_nfe = float(row["wall_time_s"]) / max(base_nfe, 1.0)
        total_nfe = (
            sum(nfe_r[r] for r in args.rs)
            * len(args.center_ratios)
            * 2
            * args.max_samples
        )
        estimate = {
            "smoke_wall_s": elapsed,
            "sample_wall_s": row["wall_time_s"],
            "nfe_this_config": row["nfe"],
            "nfe_by_r": nfe_r,
            "estimated_full_grid_hours_nfe_scaled": (total_nfe * secs_per_nfe) / 3600.0,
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
            task2_data=task2_data,
        )
        print(f"=== Finished {run.run_id} ===", flush=True)

    if hf is not None:
        sync_manifests(hf, args.out_dir)
    print("Task 3 evaluation complete.")


if __name__ == "__main__":
    main()
