# Task 2 — Respaced T=250 evaluation

Investigate whether the conditioning×resampling interaction persists under a
**properly respaced** reverse schedule (`T=250` from trained `T=1000`).

## Layout

| Path | Role |
|---|---|
| `run_respaced_eval.py` | Resumable GPU eval (Kaggle) |
| `analyze_task2_stats.py` | Stats + T=1000 comparison |
| `lib/` | Protocol, resume store, HF sync, stats |
| `tests/` | CPU unit tests |
| `configs/kaggle_private_config.example.json` | Secret schema (no real Drive IDs) |
| `KAGGLE_INSTRUCTIONS.md` | Exact steps for you on Kaggle |
| `../../notebooks/Task2_Respaced_RePaint_Kaggle.ipynb` | Ready-to-run notebook |

## Local tests only

```bash
pytest -q rebuttal/task2_respaced/tests tests/test_inpaint.py
```

Do **not** run the full CelebA grid locally in this workflow.
