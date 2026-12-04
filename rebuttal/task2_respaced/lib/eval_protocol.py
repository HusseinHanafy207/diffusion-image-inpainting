"""Shared evaluation protocol for Task 2 respaced experiments.

Matches ``scripts/evaluate.py``:
- seed 42 index permutation of the validation set
- per-image reseeding ``42 + i`` with batch size 1
- center masks deterministic given ``cr``
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from image_inpainting.diffusion.inpaint_sampler import get_repaint_schedule

INPUT_METRIC_KEYS = ("psnr_input", "ssim_input", "psnr_hole_input")
OUTPUT_METRIC_KEYS = (
    "psnr_output",
    "ssim_output",
    "psnr_hole_output",
    "lpips_output",
)

DEFAULT_SEED = 42
DEFAULT_N = 32
DEFAULT_J = 10
DEFAULT_RESPACED_T = 250
DEFAULT_TRAINED_T = 1000
DEFAULT_RS = (1, 5, 10)
DEFAULT_CRS = (0.40, 0.50)


@dataclass(frozen=True)
class RunConfig:
    model: str  # conditioned | unconditional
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
    image_size: int = 64

    def __post_init__(self) -> None:
        if self.model not in {"conditioned", "unconditional"}:
            raise ValueError(f"unknown model={self.model!r}")
        if self.allow_unsafe_timesteps:
            raise ValueError(
                "Task 2 forbids unsafe truncation; use proper respacing only."
            )
        if self.num_timesteps != DEFAULT_RESPACED_T:
            raise ValueError(
                f"Task 2 expects num_timesteps={DEFAULT_RESPACED_T}, "
                f"got {self.num_timesteps}"
            )

    @property
    def run_id(self) -> str:
        cr = f"{self.center_ratio:.2f}".replace(".", "")
        mode = "cond" if self.model == "conditioned" else "uncond"
        return (
            f"eval_center_cr{cr}_epoch_030_j{self.jump_length}"
            f"r{self.jump_n_sample}_T{self.num_timesteps}_{mode}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paper_eval_indices(
    dataset_len: int,
    *,
    seed: int = DEFAULT_SEED,
    max_samples: int = DEFAULT_N,
) -> list[int]:
    """Reproduce the index order used by ``scripts/evaluate.py``."""
    if dataset_len < 1:
        raise ValueError(f"dataset_len must be >= 1, got {dataset_len}")
    n = min(int(max_samples), int(dataset_len))
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randperm(int(dataset_len), generator=generator)[:n].tolist()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def mask_sha256(mask: torch.Tensor) -> str:
    """Hash a binary mask tensor for identity logging."""
    arr = mask.detach().to(dtype=torch.uint8, device="cpu").contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def count_repaint_nfes(
    num_timesteps: int,
    jump_length: int,
    jump_n_sample: int,
) -> int:
    """Count U-Net reverse steps in the RePaint schedule (forward jumps free)."""
    times = get_repaint_schedule(
        int(num_timesteps),
        jump_length=int(jump_length),
        jump_n_sample=int(jump_n_sample),
    )
    return sum(1 for t_last, t_cur in zip(times[:-1], times[1:]) if t_cur < t_last)


def respacing_diagnostics(base_scheduler: Any, num_steps: int = 250) -> dict[str, Any]:
    """Summarize ᾱ preservation and original-t mapping for the respaced chain."""
    from image_inpainting.diffusion.respace import create_respaced_scheduler

    spaced = create_respaced_scheduler(base_scheduler, int(num_steps))
    map_ = list(spaced.timestep_map)
    # ᾱ at each local step equals ᾱ of the mapped original step.
    alpha_ok = True
    max_abs = 0.0
    for local_t, orig_t in enumerate(map_):
        a_local = float(spaced.alphas_cumprod[local_t].item())
        a_orig = float(base_scheduler.alphas_cumprod[orig_t].item())
        err = abs(a_local - a_orig)
        max_abs = max(max_abs, err)
        if err > 1e-8:
            alpha_ok = False
    j = DEFAULT_J
    # Local jump of j steps spans this many original trained steps at the end
    # of the chain (worst-case informative example near mid schedule).
    mid = len(map_) // 2
    local_span = min(j, mid)
    orig_span = map_[mid] - map_[mid - local_span] if local_span > 0 else 0
    return {
        "trained_t": int(base_scheduler.num_timesteps),
        "respaced_t": int(spaced.num_timesteps),
        "timestep_map_first": map_[0],
        "timestep_map_last": map_[-1],
        "alphas_cumprod_matches_mapped_original": alpha_ok,
        "max_abs_alpha_bar_error": max_abs,
        "note_jump_span": (
            f"Under T={spaced.num_timesteps}, jump_length={j} is {j} *local* "
            f"steps. Near mid-schedule that spans ~{orig_span} original trained "
            f"timesteps (vs ~{j} under full T={base_scheduler.num_timesteps})."
        ),
        "nfe_by_r": {
            str(r): count_repaint_nfes(spaced.num_timesteps, j, r)
            for r in DEFAULT_RS
        },
    }


def build_run_grid(
    *,
    conditioned_ckpt: str | Path,
    unconditional_ckpt: str | Path,
    conditioned_config: str | Path,
    unconditional_config: str | Path,
    data_dir: str | Path,
    center_ratios: Sequence[float] = DEFAULT_CRS,
    rs: Sequence[int] = DEFAULT_RS,
    jump_length: int = DEFAULT_J,
    num_timesteps: int = DEFAULT_RESPACED_T,
    seed: int = DEFAULT_SEED,
    max_samples: int = DEFAULT_N,
) -> list[RunConfig]:
    """Ordered grid: finish all cr=0.40 configs before cr=0.50."""
    runs: list[RunConfig] = []
    for cr in center_ratios:
        for model, ckpt, cfg in (
            ("conditioned", conditioned_ckpt, conditioned_config),
            ("unconditional", unconditional_ckpt, unconditional_config),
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
                    )
                )
    return runs


def _json_default(obj: Any) -> Any:
    """Convert NumPy / Path values so json.dumps never fails on bool_/float64."""
    if isinstance(obj, Path):
        return str(obj)
    # NumPy scalars / 0-d arrays expose .item()
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:  # noqa: BLE001
            pass
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            return tolist()
        except Exception:  # noqa: BLE001
            pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dump_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
