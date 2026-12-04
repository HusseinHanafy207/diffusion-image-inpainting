"""Resumable per-image store with float arrays + PNG previews."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rebuttal.task3_checkpoint_robustness.lib.protocol import RunConfig, dump_json


def _to_uint8_preview(chw: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert CHW float [0,1] (or mask) to HWC uint8 RGB/L preview."""
    if isinstance(chw, torch.Tensor):
        arr = chw.detach().cpu().float().numpy()
    else:
        arr = np.asarray(chw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr, 0.0, 1.0)
    if arr.ndim == 2:
        return (arr * 255.0).round().astype(np.uint8)
    if arr.shape[2] == 1:
        return (arr[:, :, 0] * 255.0).round().astype(np.uint8)
    return (arr * 255.0).round().astype(np.uint8)


class RunStore:
    """Filesystem store for one Task 3 configuration."""

    def __init__(self, root: str | Path, run: RunConfig) -> None:
        self.root = Path(root)
        self.run = run
        self.run_dir = self.root / run.run_id
        self.per_image_dir = self.run_dir / "per_image"
        self.arrays_dir = self.run_dir / "arrays"
        self.preview_dir = self.run_dir / "previews"
        self.progress_path = self.run_dir / "progress.json"
        self.config_path = self.run_dir / "config.json"
        self.csv_path = self.run_dir / f"{run.run_id}.csv"
        self.summary_path = self.run_dir / f"{run.run_id}_summary.json"
        self.per_image_dir.mkdir(parents=True, exist_ok=True)
        self.arrays_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)

        if self.config_path.exists():
            existing = json.loads(self.config_path.read_text(encoding="utf-8"))
            for key in (
                "model",
                "center_ratio",
                "jump_length",
                "jump_n_sample",
                "num_timesteps",
                "epoch",
                "seed",
                "max_samples",
            ):
                if existing.get(key) != run.to_dict().get(key):
                    raise RuntimeError(
                        f"Incompatible resume in {self.run_dir}: "
                        f"stored {key}={existing.get(key)!r} vs run {run.to_dict().get(key)!r}"
                    )
            stored_sha = existing.get("checkpoint_sha256") or ""
            run_sha = run.checkpoint_sha256 or ""
            if stored_sha and run_sha and stored_sha != run_sha:
                raise RuntimeError(
                    f"Checkpoint hash mismatch in {self.run_dir}: "
                    f"stored {stored_sha[:12]}… vs current {run_sha[:12]}…"
                )
        dump_json(self.config_path, run.to_dict())

    def sample_path(self, sample_index: int) -> Path:
        return self.per_image_dir / f"sample_{sample_index:02d}.json"

    def arrays_path(self, sample_index: int) -> Path:
        return self.arrays_dir / f"sample_{sample_index:02d}.npz"

    def is_complete(self, sample_index: int) -> bool:
        path = self.sample_path(sample_index)
        if not path.exists():
            return False
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        required = {
            "sample_index",
            "dataset_index",
            "mask_sha256",
            "psnr_output",
            "ssim_output",
            "psnr_hole_output",
            "status",
        }
        if not (required.issubset(row.keys()) and row.get("status") == "ok"):
            return False
        return self.arrays_path(sample_index).is_file()

    def completed_indices(self) -> list[int]:
        done = []
        for path in sorted(self.per_image_dir.glob("sample_*.json")):
            try:
                idx = int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            if self.is_complete(idx):
                done.append(idx)
        return done

    def save_sample(
        self,
        *,
        sample_index: int,
        dataset_index: int,
        metrics: dict[str, float],
        mask_hash: str,
        nfe: int,
        wall_time_s: float,
        original: torch.Tensor,
        mask: torch.Tensor,
        prediction: torch.Tensor,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        if self.is_complete(sample_index):
            raise FileExistsError(
                f"refusing overwrite of completed sample {sample_index} in {self.run_dir}"
            )

        orig = original.detach().cpu().float()
        msk = mask.detach().cpu().float()
        pred = prediction.detach().cpu().float()
        if orig.ndim == 4:
            orig = orig[0]
        if msk.ndim == 4:
            msk = msk[0]
        if pred.ndim == 4:
            pred = pred[0]

        # NumPy appends ".npz" unless the path already ends with it.
        npz_tmp = self.arrays_dir / f"sample_{sample_index:02d}.tmp.npz"
        np.savez_compressed(
            npz_tmp,
            original=orig.numpy().astype(np.float32),
            mask=msk.numpy().astype(np.float32),
            prediction=pred.numpy().astype(np.float32),
        )
        npz_tmp.replace(self.arrays_path(sample_index))

        try:
            from PIL import Image
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Pillow is required for Task 3 PNG previews") from exc

        for name, tensor in (
            ("original", orig),
            ("mask", msk),
            ("prediction", pred),
        ):
            preview = _to_uint8_preview(tensor)
            img = Image.fromarray(preview)
            out = self.preview_dir / f"sample_{sample_index:02d}_{name}.png"
            img.save(out)

        payload = {
            "sample_index": int(sample_index),
            "dataset_index": int(dataset_index),
            "mask_sha256": mask_hash,
            "nfe": int(nfe),
            "wall_time_s": float(wall_time_s),
            "status": "ok",
            "saved_unix_time": time.time(),
            "arrays_file": self.arrays_path(sample_index).name,
            **{k: float(v) for k, v in metrics.items()},
        }
        if extra:
            payload["extra"] = extra
        tmp = self.sample_path(sample_index).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.sample_path(sample_index))
        self._rewrite_progress()
        return self.sample_path(sample_index)

    def load_rows(self) -> list[dict[str, Any]]:
        rows = []
        for idx in range(self.run.max_samples):
            if not self.is_complete(idx):
                continue
            rows.append(json.loads(self.sample_path(idx).read_text(encoding="utf-8")))
        rows.sort(key=lambda r: int(r["sample_index"]))
        return rows

    def write_aggregates(self, summary_extra: dict[str, Any] | None = None) -> None:
        rows = self.load_rows()
        if not rows:
            return
        fieldnames = [
            "sample_index",
            "dataset_index",
            "mask_sha256",
            "seed",
            "psnr_input",
            "ssim_input",
            "psnr_hole_input",
            "psnr_output",
            "ssim_output",
            "psnr_hole_output",
            "lpips_output",
            "nfe",
            "wall_time_s",
        ]
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                out = {k: row.get(k, "") for k in fieldnames}
                if not out.get("seed") and isinstance(row.get("extra"), dict):
                    out["seed"] = row["extra"].get("seed", "")
                writer.writerow(out)

        def mean_std(key: str) -> tuple[float, float]:
            vals = [float(r[key]) for r in rows if key in r]
            t = torch.tensor(vals, dtype=torch.float64)
            return float(t.mean().item()), float(t.std(unbiased=True).item() if len(vals) > 1 else 0.0)

        summary: dict[str, Any] = {
            "run_id": self.run.run_id,
            "config": self.run.to_dict(),
            "num_completed": len(rows),
            "num_expected": self.run.max_samples,
            "complete": len(rows) == self.run.max_samples,
        }
        for key in (
            "psnr_input",
            "ssim_input",
            "psnr_output",
            "ssim_output",
            "psnr_hole_output",
            "lpips_output",
            "wall_time_s",
        ):
            if any(key in r for r in rows):
                m, s = mean_std(key)
                summary[f"{key}_mean"] = m
                summary[f"{key}_std"] = s
        if rows:
            summary["nfe"] = int(rows[0]["nfe"])
        if summary_extra:
            summary.update(summary_extra)
        dump_json(self.summary_path, summary)
        self._rewrite_progress()

    def _rewrite_progress(self) -> None:
        done = self.completed_indices()
        dump_json(
            self.progress_path,
            {
                "run_id": self.run.run_id,
                "completed_sample_indices": done,
                "num_completed": len(done),
                "num_expected": self.run.max_samples,
                "complete": len(done) == self.run.max_samples,
                "updated_unix_time": time.time(),
            },
        )
