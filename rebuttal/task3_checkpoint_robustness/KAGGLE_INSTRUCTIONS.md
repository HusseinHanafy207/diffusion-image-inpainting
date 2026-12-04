# Task 3 — What to do on Kaggle

Local implementation is done. **You** run data/checkpoint download and the
12 GPU evaluations on a Kaggle T4 notebook.

## Uploads / secrets required

1. HF private repo must contain:
   - `epoch_040_conditioned.pt`
   - `epoch_040_unconditioned.pt`  
   Do **not** substitute epoch-30 weights; the runner refuses the wrong epoch.
2. Kaggle secret: `HF_INPAINTING_TOKEN` (write access).
3. CelebA via existing Drive secret / dataset path (same as Task 2).
4. Task 2 results: upload `task2_respaced_results.zip` as a Kaggle dataset
   **or** copy it into `/kaggle/working/task2_respaced_results`.

## Notebook cells (in order)

1. Environment / GPU check  
2. Clone + `git fetch/reset` repos (so Task 3 code is present)  
3. Load secrets  
4. CelebA setup  
5. Download **epoch-40** checkpoints from HF  
6. Point `TASK2_RESULTS` at the unzipped Task 2 tree  
7. Validate checkpoints + Task 2 reference completeness  
8. Smoke / timing estimate  
9. Full eval (`run_epoch40_eval.py`, `--sync-every 5`, folder uploads, soft-fail)  
10. `analyze_task3_stats.py`  
11. Zip `/kaggle/working/rebuttal/task3_checkpoint_robustness` for download  

Complete all six `cr=0.40` configs before `cr=0.50` (runner already orders this).

## Resume

Re-run the eval cell with `--restore-from-hf`. Completed samples are skipped
when config + checkpoint SHA-256 match. Never overwrites Task 2.
