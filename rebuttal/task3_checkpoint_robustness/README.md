# Task 3 — Checkpoint robustness (epoch 40 vs Task 2 epoch 30)

Compares conditioned/unconditional **epoch-40** checkpoints under the same
respaced `T=250` RePaint protocol as Task 2, using the **identical** 32 CelebA
indices and masks.

## Layout

| Path | Role |
|---|---|
| `run_epoch40_eval.py` | Resumable GPU eval (Kaggle) |
| `analyze_task3_stats.py` | Stats + `REPORT.md` vs Task 2 |
| `lib/` | Protocol, store, Task 2 loader, stats |
| `notebooks/Task3_Checkpoint_Robustness_Kaggle.ipynb` | End-to-end Kaggle flow |

Outputs go under `rebuttal/task3_checkpoint_robustness/` and never overwrite Task 2.

## Required uploads

Private HF repo `HusseinHamouda/Diffusion-Inpainting-checkpoints`:

- `epoch_040_conditioned.pt`
- `epoch_040_unconditioned.pt`

Plus the unzipped Task 2 results tree (or upload it as a Kaggle dataset).

See `KAGGLE_INSTRUCTIONS.md`.
