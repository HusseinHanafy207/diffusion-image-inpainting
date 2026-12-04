"""Incremental per-image result store with resume support."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Iterable

import torch

from rebuttal.task2_respaced.lib.eval_protocol import RunConfig, dump_json


class RunStore:
    """Filesystem store for one experimental configuration."""

    def __init__(self, root: str | Path, run: RunConfig) -> None:
        self.root = Path(root)
        self.run = run
        self.run_dir = self.root / run.run_id
        self.per_image_dir = self.run_dir / "per_image"
        self.pred_dir = self.run_dir / "predictions"
        self.progress_path = self.run_dir / "progress.json"
        self.config_path = self.run_dir / "config.json"
        self.csv_path = self.run_dir / f"{run.run_id}.csv"
        self.summary_path = self.run_dir / f"{run.run_id}_summary.json"
        self.per_image_dir.mkdir(parents=True, exist_ok=True)
        self.pred_dir.mkdir(parents=True, exist_ok=True)
        dump_json(self.config_path, run.to_dict())

    def sample_path(self, sample_index: int) -> Path:
        return self.per_image_dir / f"sample_{sample_index:02d}.json"

    def prediction_path(self, sample_index: int) -> Path:
        return self.pred_dir / f"sample_{sample_index:02d}.pt"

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
            "psnr_output",
            "ssim_output",
            "psnr_hole_output",
            "status",
        }
        return required.issubset(row.keys()) and row.get("status") == "ok"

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
        prediction: torch.Tensor | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        if self.is_complete(sample_index):
            raise FileExistsError(
                f"refusing overwrite of completed sample {sample_index} "
                f"in {self.run_dir}"
            )
        payload = {
            "sample_index": int(sample_index),
            "dataset_index": int(dataset_index),
            "mask_sha256": mask_hash,
            "nfe": int(nfe),
            "wall_time_s": float(wall_time_s),
            "status": "ok",
            "saved_unix_time": time.time(),
            **{k: float(v) for k, v in metrics.items()},
        }
        if extra:
            payload["extra"] = extra
        tmp = self.sample_path(sample_index).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.sample_path(sample_index))
        if prediction is not None:
            pred_tmp = self.prediction_path(sample_index).with_suffix(".pt.tmp")
            torch.save(prediction.detach().cpu(), pred_tmp)
            pred_tmp.replace(self.prediction_path(sample_index))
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
                writer.writerow({k: row.get(k, "") for k in fieldnames})

        def mean_std(key: str) -> tuple[float, float]:
            vals = [float(r[key]) for r in rows if key in r]
            t = torch.tensor(vals, dtype=torch.float64)
            return float(t.mean().item()), float(t.std(unbiased=False).item())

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


def merge_completed_from_remote_files(
    store: RunStore,
    remote_sample_json_paths: Iterable[Path],
) -> int:
    """Copy verified remote sample JSON files into a local store. Returns count."""
    copied = 0
    for src in remote_sample_json_paths:
        try:
            row = json.loads(Path(src).read_text(encoding="utf-8"))
            idx = int(row["sample_index"])
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            continue
        if store.is_complete(idx):
            continue
        if row.get("status") != "ok":
            continue
        dest = store.sample_path(idx)
        dest.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
        copied += 1
    if copied:
        store.write_aggregates()
    return copied
