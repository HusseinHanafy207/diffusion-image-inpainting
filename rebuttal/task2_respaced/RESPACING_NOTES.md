# Respacing verification notes (Task 2)

Inspected `src/image_inpainting/diffusion/respace.py` and
`inpaint_sampler.resolve_inpaint_scheduler`.

## Behavior for `num_timesteps=250` (default path)

1. `space_timesteps(1000, 250)` selects 250 original indices in `[0, 999]`.
2. `SpacedNoiseScheduler` rebuilds a local β chain so that
   \(\bar\alpha^{\text{local}}_j = \bar\alpha^{\text{original}}_{t_j}\) for each
   mapped original timestep \(t_j\).
3. U-Net conditioning uses `map_timesteps(local_t) → original_t`.
4. Forward (`q_sample`) / reverse (`p_sample_step`) use the **local** β chain.
5. Unsafe truncation (`allow_unsafe_timesteps=True`) is a different path that
   keeps the original scheduler and only walks the first N indices. **Task 2
   forbids this path.**

## Jump length caveat

RePaint `j=10` counts **local** steps. Under `T=250`, those 10 local steps span
more of the original diffusion-time axis than 10 steps under full `T=1000`.
The runner records this in `experiment_manifest.json` /
`respacing_diagnostics.json`.

## NFE (U-Net calls)

| Schedule | r=1 | r=5 | r=10 |
|---|---:|---:|---:|
| T=1000 | 1000 | 4960 | 9910 |
| T=250 | 250 | 1210 | 2410 |
