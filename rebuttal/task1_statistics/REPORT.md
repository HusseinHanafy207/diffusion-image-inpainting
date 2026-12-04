# Task 1: Statistical Reanalysis for ICASSP 2027 Rebuttal

Paper: *Resampling Is Not Always Better: Conditioning Flips the Effect of RePaint Jumps*.

## Scope and non-claims

- Uses **only** existing per-image CSVs under `Results/` for epoch-30 conditioned and unconditional models.
- Settings: center masks `cr ∈ {0.40, 0.50}`, `r ∈ {1, 5, 10}`, `j = 10`, full `T = 1000`, `n = 32` images.
- **No** new training or inference.
- All standard errors, confidence intervals, and p-values quantify **uncertainty across the 32 paired evaluation images**, not across independently trained model seeds. With one checkpoint per regime, model-training uncertainty is not estimated.

## How the original evaluation was paired

`scripts/evaluate.py` draws a fixed length-32 permutation of the CelebA validation set with seed 42, then optionally reseeds `torch` with `42 + sample_index` before each image (`--reseed-per-sample`). The released summary JSONs for these CSVs record `seed: 42` and `reseed_per_sample: true`. Center masks are deterministic given `cr`, so image identity and mask geometry are shared across `r` when the same index order is used.

### Pairing verification from CSVs

The CSVs do **not** store dataset indices. Pairing was verified by exact equality of input metrics `['psnr_input', 'ssim_input', 'psnr_hole_input']` across all twelve center-mask files within each `cr` (conditioned and unconditional; `r = 1, 5, 10`). Those quantities depend only on the damaged input vs.\ ground truth, so bit-identical rows imply the same image+mask order.

- Pairing verified: **True**
- Cross-`cr` sanity check: input metrics differ between 0.40 and 0.50 (expected).
- Limitations:
  - Per-image CSVs do not store CelebA validation indices.
  - Pairing is inferred from exact agreement of input metrics across runs.
  - This verifies same image+mask order, not the numeric index itself.
  - x_T pairing cannot be checked from CSVs; summaries report reseed_per_sample=true.

## Absolute metrics

Table: `tables/absolute_metrics.csv`. Means use the sample mean; `std` is sample SD (`ddof=1`); `std_pop` matches the evaluation script / summary JSON (`ddof=0`); `se = std / sqrt(n)`.

### PSNR (dB), mean ± sample SD

| Model | cr | r=1 | r=5 | r=10 |
|---|---:|---:|---:|---:|
| conditioned | 0.40 | 28.39 ± 3.21 | 27.00 ± 3.84 | 25.66 ± 4.58 |
| conditioned | 0.50 | 23.48 ± 3.23 | 22.43 ± 3.88 | 20.75 ± 3.89 |
| unconditional | 0.40 | 24.73 ± 3.91 | 26.96 ± 4.31 | 26.52 ± 4.37 |
| unconditional | 0.50 | 21.28 ± 3.35 | 22.86 ± 4.04 | 22.77 ± 3.86 |

### LPIPS, mean ± sample SD (lower better)

| Model | cr | r=1 | r=5 | r=10 |
|---|---:|---:|---:|---:|
| conditioned | 0.40 | 0.0231 ± 0.0130 | 0.0299 ± 0.0148 | 0.0465 ± 0.0305 |
| conditioned | 0.50 | 0.0464 ± 0.0191 | 0.0569 ± 0.0227 | 0.0804 ± 0.0371 |
| unconditional | 0.40 | 0.0395 ± 0.0172 | 0.0289 ± 0.0293 | 0.0335 ± 0.0266 |
| unconditional | 0.50 | 0.0633 ± 0.0262 | 0.0472 ± 0.0392 | 0.0549 ± 0.0353 |

## Within-model paired contrasts (common endpoints)

For each model and `cr`, we compute paired `Δ = metric(r) − metric(r=1)` for **both** `r = 5` and `r = 10`. This directly addresses the reviewer request for common endpoints. Reported: mean effect, sample SD of paired differences, SE, two-sided paired *t* p-value, Student *t* 95% CI, paired Cohen's `d = mean / SD_diff`, and percentile bootstrap 95% CI (10000 resamples of the 32 images, seed 2027).

Full table: `tables/within_model_contrasts.csv`.

### PSNR within-model Δ (dB)

| Model | cr | Contrast | Δ | 95% CI (t) | p | p_Holm (W-PSNR) | d |
|---|---:|---|---:|---|---:|---:|---:|
| conditioned | 0.40 | r10-r1 | -2.727 | [-3.641, -1.814] | 9.53e-07 | 6.671e-06 | -1.08 |
| conditioned | 0.40 | r5-r1 | -1.396 | [-2.073, -0.718] | 0.0002074 | 0.001244 | -0.74 |
| conditioned | 0.50 | r10-r1 | -2.732 | [-3.582, -1.881] | 2.58e-07 | 2.063e-06 | -1.16 |
| conditioned | 0.50 | r5-r1 | -1.057 | [-1.713, -0.402] | 0.002509 | 0.01254 | -0.58 |
| unconditional | 0.40 | r10-r1 | +1.790 | [+0.226, +3.353] | 0.02622 | 0.03767 | +0.41 |
| unconditional | 0.40 | r5-r1 | +2.224 | [+0.665, +3.782] | 0.006627 | 0.02618 | +0.51 |
| unconditional | 0.50 | r10-r1 | +1.490 | [+0.264, +2.717] | 0.01884 | 0.03767 | +0.44 |
| unconditional | 0.50 | r5-r1 | +1.585 | [+0.476, +2.693] | 0.006545 | 0.02618 | +0.52 |

### Reading the common-endpoint table

- Conditioned, cr=0.40: r5−r1 ΔPSNR = -1.396 dB (p=0.0002074); r10−r1 ΔPSNR = -2.727 dB (p=9.53e-07). Both common endpoints show degradation.
- Unconditional, cr=0.40: r5−r1 ΔPSNR = +2.224 dB (p=0.006627); r10−r1 ΔPSNR = +1.790 dB (p=0.02622). Raising r still helps vs r=1; r=5 remains the stronger operating point in absolute means.
- The paper's original choice of different headline endpoints (conditioned r10−r1; unconditional r5−r1) therefore does **not** create the sign flip: the opposite directions remain under shared endpoints.

## Conditioning × resampling interaction

For each image `i` and common endpoint `r ∈ {5, 10}`:

```text
D(i) = [C(i,r) − C(i,1)] − [U(i,r) − U(i,1)]
```

We test `H0: E[D] = 0` with a one-sample / paired *t* on the 32 values of `D`. For PSNR, a **negative** interaction mean means the conditioned model gains less (or loses more) from raising `r` than the unconditional model.

Full table: `tables/conditioning_interaction.csv`.

### PSNR interaction

| cr | Contrast | mean D | 95% CI (t) | p | p_Holm (I-PSNR) | d |
|---:|---|---:|---|---:|---:|---:|
| 0.40 | r10-r1 | -4.517 | [-5.907, -3.126] | 2.10e-07 | 8.41e-07 | -1.17 |
| 0.40 | r5-r1 | -3.619 | [-5.249, -1.990] | 8.212e-05 | 8.212e-05 | -0.80 |
| 0.50 | r10-r1 | -4.222 | [-5.738, -2.706] | 3.067e-06 | 9.2e-06 | -1.00 |
| 0.50 | r5-r1 | -2.642 | [-3.653, -1.630] | 8.401e-06 | 1.68e-05 | -0.94 |

### LPIPS interaction

| cr | Contrast | mean D | 95% CI (t) | p | d |
|---:|---|---:|---|---:|---:|
| 0.40 | r10-r1 | +0.0294 | [+0.0181, +0.0407] | 8.589e-06 | +0.94 |
| 0.40 | r5-r1 | +0.0174 | [+0.0073, +0.0276] | 0.001377 | +0.62 |
| 0.50 | r10-r1 | +0.0424 | [+0.0288, +0.0559] | 4.14e-07 | +1.13 |
| 0.50 | r5-r1 | +0.0266 | [+0.0155, +0.0377] | 2.798e-05 | +0.87 |

## Multiple-testing families (Holm)

Holm step-down adjustment was applied within pre-specified families:

1. **W-PSNR** (8 tests): within-model PSNR for both models, both `cr`, contrasts `r5−r1` and `r10−r1`.
2. **I-PSNR** (4 tests): conditioning×resampling PSNR interactions for both `cr` and both contrasts.
3. **PRIMARY-PSNR** (12 tests): union of W-PSNR and I-PSNR (reported in `tables/holm_primary_psnr_family.csv`).
4. **W-LPIPS** (8 tests): analogous within-model LPIPS family (column `p_holm_W_LPIPS` in the within-model table).

All four I-PSNR interaction tests remain significant after Holm adjustment within that family (see CSV). Within-model conditioned PSNR degradations also remain significant in W-PSNR; unconditional gains are weaker and should be read with the family-wise correction in mind.

## Geometry × resampling (brush control)

No brush-mask per-image CSV/JSON files were found under the repository (including Results/). The paper reports a brush null (ΔPSNR=+0.30 dB, p=0.51 at matched coverage), but the underlying per-image rows needed for a geometry×resampling interaction are not present in this checkout. Geometry interaction is therefore not computed.

- Searched globs: `**/eval*brush*.csv`, `**/brush*.csv`, etc.
- Matches: **none**.

Therefore a direct geometry-by-resampling interaction `[center Δ] − [brush Δ]` cannot be computed from this checkout. Only the paper's summary brush statistics are available in prose.

## Plots

- `figures/line_*_vs_r.png`: mean ± SE vs `r` for PSNR, hole-PSNR, SSIM, LPIPS.
- `figures/bars_within_delta_psnr.png`: common-endpoint within-model ΔPSNR with Student *t* 95% CIs.

## Independent verification

- `paper_cond_cr040_r10_psnr_delta`: {"computed_delta": -2.7272898137078774, "paper_approx": -2.73, "abs_err_vs_paper_round": 0.002710186292122607, "computed_p": 9.529506806527717e-07}
- `match_paired_r_stats_cond_cr040_psnr`: {"computed_delta": -2.7272898137078774, "reference_delta": -2.7272898137078774, "abs_err": 0.0, "computed_p": 9.529506806527717e-07, "reference_p": 9.529506806527718e-07}

## Statistical interpretation for the rebuttal

1. **Common endpoints do not remove the qualitative interaction.** Under shared `r=5` and `r=10` contrasts, conditioned PSNR falls while unconditional PSNR rises relative to `r=1`.
2. **The formal interaction test is large and significant.** PSNR `D` means are strongly negative at both `cr` and both common endpoints, with Holm-adjusted significance in the I-PSNR family.
3. **This is evaluation-image uncertainty only.** These tests do not replace multi-seed training replicates.
4. **Brush geometry interaction remains unsupported by archived per-image files** in this repository state.

## File index

| File | Description |
|---|---|
| `analyze_rebuttal_stats.py` | Reproducible analysis script |
| `tables/absolute_metrics.csv` | Absolute mean/SD/SE tables |
| `tables/within_model_contrasts.csv` | Within-model paired tests |
| `tables/conditioning_interaction.csv` | Conditioning×resampling `D(i)` |
| `tables/holm_primary_psnr_family.csv` | Holm over primary PSNR family |
| `tables/pairing_verification.json` | Pairing checks + limitations |
| `tables/brush_search.json` | Brush data search outcome |
| `tables/verification_spotchecks.json` | Spot checks vs prior stats |
| `figures/*.png` | Line/bar plots with uncertainty |
| `REPORT.md` | This report |
