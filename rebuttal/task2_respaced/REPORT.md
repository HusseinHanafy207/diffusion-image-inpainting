# Task 2 Report: Respaced T=250 RePaint Evaluation

Schedule: properly respaced `T=250` from trained `T=1000` (no unsafe truncation). Jump length `j=10`, `r∈{1,5,10}`, `cr∈{0.40,0.50}`, `n=32`, seed `42` with per-image reseeding.

## Caveat on jump length

`j=10` is measured in **local** respaced steps. Under `T=250` that covers a larger fraction of the original diffusion-time axis than the same `j` under full `T=1000`. Results should be interpreted with that schedule difference in mind.

## Uncertainty scope

All p-values/CIs are across the 32 paired evaluation images, not across independently trained model seeds.

## Absolute metrics

See `tables/absolute_metrics_T250.csv`.

## Within-model common endpoints

See `tables/within_model_contrasts_T250.csv`.

## Conditioning × resampling interaction

```text
D(i) = [C(i,r) − C(i,1)] − [U(i,r) − U(i,1)]
```

See `tables/conditioning_interaction_T250.csv`.

### PSNR interaction (T=250)

| cr | contrast | mean D | p | p_Holm | d |
|---:|---|---:|---:|---:|---:|
| 0.40 | r10-r1 | -3.460 | 3.852e-05 | 7.704e-05 | -0.85 |
| 0.40 | r5-r1 | -3.469 | 3.6e-06 | 1.08e-05 | -0.99 |
| 0.50 | r10-r1 | -3.777 | 2.3e-07 | 9.199e-07 | -1.17 |
| 0.50 | r5-r1 | -2.555 | 6.627e-05 | 7.704e-05 | -0.81 |

## Comparison to paper T=1000

See `tables/compare_T250_vs_T1000.csv` and `tables/input_metric_agreement_vs_t1000.json`.

This report does **not** assume the T=1000 findings replicate. Read the tables for the empirical outcome.
