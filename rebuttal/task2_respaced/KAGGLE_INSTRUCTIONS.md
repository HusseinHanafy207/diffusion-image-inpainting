# Task 2 — What you need to do on Kaggle

Local implementation is done. **You** run dataset/checkpoint download and the
12 GPU evaluations on a Kaggle NVIDIA T4 notebook.

## 0. Make the new code available on Kaggle

The notebook clones GitHub. So either:

### Option A (recommended): push this branch to GitHub
1. Commit the Task 2 files locally (when you are ready).
2. Push to `https://github.com/HusseinHanafy207/diffusion-image-inpainting.git`.
3. In the notebook clone cell, clone that repo (default) or your branch:
   ```bash
   git clone -b YOUR_BRANCH https://github.com/HusseinHanafy207/diffusion-image-inpainting.git
   ```

### Option B: upload a code zip as a Kaggle Dataset
1. Zip the repo (or at least `src/`, `configs/`, `rebuttal/`, `Results/`, `scripts/`).
2. Upload as a Kaggle Dataset.
3. In the notebook, copy it into `/kaggle/working/diffusion-image-inpainting`
   instead of cloning.

`Results/` must be present (for input-metric identity checks against the paper
T=1000 CSVs).

## 1. Hugging Face prep (before starting the notebook)
1. Create private model repo: `HusseinHamouda/Diffusion-Inpainting-checkpoints`.
2. Upload:
   - `epoch_030_conditioned.pt`
   - `epoch_030_unconditioned.pt`
3. Create an access token with read+write.
4. In Kaggle → Add-ons → Secrets, create:
   - `HF_INPAINTING_TOKEN` = that token
   - `CELEBA_GDRIVE_JSON` = JSON object with your Drive file IDs (see example
     in `configs/kaggle_private_config.example.json`)

## 2. Import the notebook
1. Upload / open `notebooks/Task2_Respaced_RePaint_Kaggle.ipynb`.
2. Accelerator: GPU (T4).
3. Internet: **on**.
4. Attach secrets above.

## 3. Cell order
Run top to bottom:

1. Environment / GPU check  
2. Clone + install repos (or copy from Dataset)  
3. Load secrets (HF + Drive JSON) — never print tokens  
4. Download CelebA from Drive into `/kaggle/working/data/raw/celeba`  
5. HF login + download checkpoints  
6. Validate checkpoints + respacing diagnostics  
7. Smoke test + timing estimate  
8. Full evaluation (`run_respaced_eval.py` with `--restore-from-hf`)  
9. Statistical analysis (`analyze_task2_stats.py`)  
10. Final HF sync of tables/figures/REPORT.md  

Complete **all six `cr=0.40` configs before `cr=0.50`** — the runner already
orders the grid that way.

## 4. Monitoring
- Per-image logs print PSNR / wall time / NFE.
- Local progress: `/kaggle/working/rebuttal/task2_respaced/runs/<run_id>/progress.json`
- HF remote tree: `rebuttal/task2_respaced/runs/...`
- Sync cadence: default every 32 samples (≈ once per config) via **folder
  upload** (one Hub commit). Do **not** use `--sync-every 5` — that burned the
  HF commit rate limit (128/hour) when older code committed per file.
- If HF returns 429, eval continues locally; re-sync later when the limit resets.

## 5. Resume after disconnect / HF 429
1. Re-run setup + secrets + dataset (skip if still present).
2. **Pull latest Task 2 code** (folder sync + soft-fail on HF errors).
3. Re-run the eval cell with `--restore-from-hf` (and `--sync-every 32`).
4. Completed samples under `/kaggle/working/.../runs/` are skipped.
5. If the HF rate limit is still hot, omit `--hf-token` temporarily so GPU
   work finishes; push once with a final folder sync after ~1 hour.

**Security:** if a token ever appears in a Kaggle traceback, revoke it on
Hugging Face and put a new value in the `HF_INPAINTING_TOKEN` secret.

## 6. Retrieve final results
From the HF repo under `rebuttal/task2_respaced/`:
- `runs/*/…csv` / `…summary.json` / `per_image/`
- `tables/`
- `figures/`
- `REPORT.md`

Or download `/kaggle/working/rebuttal/task2_respaced/` from the Kaggle output.

## Hard rules already enforced in code
- No `--allow-unsafe-timesteps`
- FP32
- batch size 1, seed 42, reseed `42+i`
- Proper respacing `T=250`
