"""Task 3 evaluation protocol: epoch-40, same indices as Task 2."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from rebuttal.task2_respaced.lib.eval_protocol import (
    DEFAULT_CRS,
    DEFAULT_J,
    DEFAULT_N,
    DEFAULT_RESPACED_T,
    DEFAULT_RS,
    DEFAULT_SEED,
    count_repaint_nfes,
    dump_json,
    mask_sha256,
    paper_eval_indices,
    respacing_diagnostics,
    sha256_file,
)

EXPECTED_EPOCH = 40
TASK2_EPOCH = 30


@dataclass(frozen=True)
class RunConfig:
    model: str
    center_ratio: float
    jump_length: int
    jump_n_sample: int
    num_timesteps: int
    allow_unsafe_timesteps: bool
    seed: int
    max_samples: int
    checkpoint_path: str
    config_path: str
    data_dir: str
    epoch: int = EXPECTED_EPOCH
    image_size: int = 64
    checkpoint_sha256: str = ""

    def __post_init__(self) -> None:
        if self.model not in {"conditioned", "unconditional"}:
            raise ValueError(f"unknown model={self.model!r}")
        if self.allow_unsafe_timesteps:
            raise ValueError("Task 3 forbids unsafe truncation; use proper respacing only.")
        if self.num_timesteps != DEFAULT_RESPACED_T:
            raise ValueError(
                f"Task 3 expects num_timesteps={DEFAULT_RESPACED_T}, got {self.num_timesteps}"
            )
        if int(self.epoch) != EXPECTED_EPOCH:
            raise ValueError(f"Task 3 expects epoch={EXPECTED_EPOCH}, got {self.epoch}")

    @property
    def run_id(self) -> str:
        cr = f"{self.center_ratio:.2f}".replace(".", "")
        mode = "cond" if self.model == "conditioned" else "uncond"
        return (
            f"eval_center_cr{cr}_epoch_{self.epoch:03d}_j{self.jump_length}"
            f"r{self.jump_n_sample}_T{self.num_timesteps}_{mode}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_run_grid(
    *,
    conditioned_ckpt: str | Path,
    unconditional_ckpt: str | Path,
    conditioned_config: str | Path,
    unconditional_config: str | Path,
    data_dir: str | Path,
    conditioned_sha256: str = "",
    unconditional_sha256: str = "",
    center_ratios: Sequence[float] = DEFAULT_CRS,
    rs: Sequence[int] = DEFAULT_RS,
    jump_length: int = DEFAULT_J,
    num_timesteps: int = DEFAULT_RESPACED_T,
    seed: int = DEFAULT_SEED,
    max_samples: int = DEFAULT_N,
    epoch: int = EXPECTED_EPOCH,
) -> list[RunConfig]:
    """Ordered grid: finish all cr=0.40 before cr=0.50; cond then uncond."""
    runs: list[RunConfig] = []
    for cr in center_ratios:
        for model, ckpt, cfg, sha in (
            ("conditioned", conditioned_ckpt, conditioned_config, conditioned_sha256),
            (
                "unconditional",
                unconditional_ckpt,
                unconditional_config,
                unconditional_sha256,
            ),
        ):
            for r in rs:
                runs.append(
                    RunConfig(
                        model=model,
                        center_ratio=float(cr),
                        jump_length=int(jump_length),
                        jump_n_sample=int(r),
                        num_timesteps=int(num_timesteps),
                        allow_unsafe_timesteps=False,
                        seed=int(seed),
                        max_samples=int(max_samples),
                        checkpoint_path=str(ckpt),
                        config_path=str(cfg),
                        data_dir=str(data_dir),
                        epoch=int(epoch),
                        checkpoint_sha256=str(sha),
                    )
                )
    return runs


def load_task2_eval_indices(task2_runs_dir: str | Path) -> dict[str, Any]:
    """Load Task 2 ``eval_indices.json`` (required; do not regenerate)."""
    root = Path(task2_runs_dir)
    path = root / "eval_indices.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Task 2 eval_indices.json not found under {task2_runs_dir}. "
            "Point --task2-results-dir at the unzipped task2_respaced folder "
            "or its runs/ subdirectory."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    indices = [int(i) for i in payload["indices"]]
    if len(indices) != DEFAULT_N:
        raise ValueError(f"expected {DEFAULT_N} indices, got {len(indices)}")
    if len(set(indices)) != len(indices):
        raise ValueError("Task 2 indices are not unique")
    expected_hash = hashlib.sha256(json.dumps(indices).encode("utf-8")).hexdigest()
    stored = payload.get("index_sha256")
    if stored and stored != expected_hash:
        raise ValueError("Task 2 index_sha256 does not match indices payload")
    return {
        "path": str(path),
        "seed": int(payload.get("seed", DEFAULT_SEED)),
        "max_samples": int(payload.get("max_samples", DEFAULT_N)),
        "dataset_len": payload.get("dataset_len"),
        "indices": indices,
        "index_sha256": expected_hash,
    }


def resolve_task2_runs_dir(task2_results_dir: str | Path) -> Path:
    """Accept either ``task2_respaced/`` or ``task2_respaced/runs/``."""
    root = Path(task2_results_dir)
    if (root / "eval_indices.json").is_file() and any(root.glob("eval_center_*")):
        return root
    if (root / "runs" / "eval_indices.json").is_file():
        return root / "runs"
    if (root / "eval_indices.json").is_file():
        return root
    raise FileNotFoundError(
        f"Cannot locate Task 2 runs under {root}. Expected eval_indices.json "
        "and eval_center_* run folders."
    )


__all__ = [
    "EXPECTED_EPOCH",
    "TASK2_EPOCH",
    "RunConfig",
    "build_run_grid",
    "count_repaint_nfes",
    "dump_json",
    "load_task2_eval_indices",
    "mask_sha256",
    "paper_eval_indices",
    "resolve_task2_runs_dir",
    "respacing_diagnostics",
    "sha256_file",
    "DEFAULT_CRS",
    "DEFAULT_J",
    "DEFAULT_N",
    "DEFAULT_RESPACED_T",
    "DEFAULT_RS",
    "DEFAULT_SEED",
]
