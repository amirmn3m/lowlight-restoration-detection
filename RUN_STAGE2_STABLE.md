# The strong recipe destabilised: what the checks returned

**Read this first.** The diagnosis in this file is superseded. The destabiliser was
mixed precision, not the recipe: the same config and seed on a T4 gave gradient norms of
21 to 253 with `amp: true` and 0.65 to 1.21 with `amp: false`, and validation rising to
17.719 dB in ten epochs with it off against a 100-epoch best of 15.503 dB with it on.
`amp` is now false in every training config, and the SSIM term is computed in fp32 even
under autocast. This file is kept for its records and its reasoning, not as a fix.


`configs/stage2_strong.yaml` diverged on the T4 (ae, seed 0): raw training loss
0.6737 at epoch 1, 0.5009 at 8, 0.5233 at 13, 0.5865 at 15, 0.6228 at 18, with
validation swinging from 14.94 dB at epoch 13 to 9.01 dB at 17. The base recipe
never left 12.5-15.5 dB in 100 epochs. `configs/stage2_strong_stable.yaml` is the
stabilised variant; this note records what each check returned, including the ones
that came back negative.

## 1. Target corruption: ruled out

All 440 training pairs through the real strong-recipe pipeline (rotation, scale,
crop, flip, brightness, contrast, colour), recording both frames after augmentation:

| quantity | min | p05 | median | p95 | max |
| --- | --- | --- | --- | --- | --- |
| low frame mean | 0.0034 | 0.0107 | 0.0455 | 0.1124 | 0.3450 |
| high frame mean | 0.1768 | 0.2553 | 0.4415 | 0.6466 | 0.8433 |
| high frame max | 0.4706 | 0.6549 | 0.9255 | 1.0000 | 1.0000 |
| fraction of target pinned at 0 or 1 | 0.0000 | 0.0000 | 0.0000 | 0.0518 | 0.2438 |
| fraction of target near-black | 0.0000 | 0.0000 | 0.0000 | 0.0079 | 0.3510 |

No pair's target collapses (none below 0.02 mean), no pair loses the low-to-high
relation, and no rotation fill reaches a crop. What the scan did find: 53 of 440
pairs have more than 2 percent of their target pixels pinned at 0 or 1, the worst
pair 24 percent. That is a target the network cannot reach, and it comes from
contrast and colour compounding with brightness.

## 2. The optimiser: ruled out

Rate at epochs 10-12 is 9.84e-5, 9.80e-5, 9.75e-5, i.e. the peak; warmup is one
epoch (55 steps); `grad_clip_norm` is 1.0 and does bind; AdamW's weight decay is
decoupled, so 0.01 does not raise the step size. The loss rises while the rate
decays, which the optimiser alone cannot produce. Gradient norms were not logged
before; they are now, every epoch, as `train_grad_norm` in `history.json`.

## 3. Dropout before BatchNorm: measured, and it is not the discriminator

Dropout sits on the bottleneck, upstream of the decoder's `BatchNorm2d` layers.
Scoring the validation set with batch statistics instead of the running statistics
shows how far the running statistics are from the activations the network actually
produces:

| epoch | gap, dropout 0.1 | gap, dropout 0.0 |
| --- | --- | --- |
| 1 | 1.02 dB | 0.98 dB |
| 2 | 0.01 | 0.83 |
| 3 | 0.72 | 0.70 |
| 4 | 0.58 | 1.24 |
| 5 | 1.40 | 1.26 |

The gap is there with dropout and without it, so it is a property of evaluating a
BatchNorm network on 45 frames, not the cause of the collapse. Dropout is still
removed in the stabilised file, because it is the one change that touches the
normalisation statistics and it costs nothing to take out.

## 3a. The SSIM term under mixed precision

The objective is L1 + SSIM, and the SSIM map divides by a local variance. Measured
on a 64x64 crop, per precision, with the project's own formula:

| case | fp32 loss | fp32 grad max | fp16 loss | fp16 grad max | fp16 negative-variance pixels |
| --- | --- | --- | --- | --- | --- |
| constant 0.01 vs itself | 0.00000 | 1.75e-10 | 0.00000 | **nan** | 0.0% |
| constant 0.01 vs 0.012 | 0.01141 | 5.18e-04 | 0.00000 | **nan** | 0.0% |
| near-constant, 1e-4 noise | 0.00001 | 4.47e-05 | 0.00000 | **nan** | **21.8%** |
| all zeros vs all zeros | 0.00000 | 0.0 | 0.00000 | **nan** | 0.0% |

In fp16 the variance is E[x^2] - E[x]^2 on values around 1e-2, where the
cancellation is total: 21.8 percent of pixels come out with a *negative* variance
(minimum -1.19e-07), and the backward pass returns NaN in every case, including
two identical constant frames. In fp32 the same cases are finite and small
(variance minimum +2.85e-09, gradients 1e-10 to 5e-4).

The stabilising constant is C2 = (0.03 * range)^2 = 9e-04, so the SSIM gradient
scales like 1/(local variance + 9e-04): on a near-constant dark crop the term is
amplified by roughly 1/C2, about 1100x, against a textured one. L1 has no such
term: against a fully clipped target its gradient is exactly 1/N per pixel
(measured 4.07e-05 for a 2x3x64x64 batch), bounded by construction.

That is a mechanism for what the T4 shows: the gradient norm grows while the
learning rate decays, and with Adam capping each parameter's step at about the
learning rate, a noisy direction becomes a random walk at lr-sized steps, so the
training loss rises.

## 4. What the stabilised file changes

- `dropout` 0.1 -> 0.0.
- `contrast` 0.2 -> 0.1, `colour` 0.05 -> 0.02, against the clipping measured above.
- `grad_clip_norm` 1.0 -> 0.5. **This does not do what the line first claimed.**
  With AdamW the clip runs before the step, and Adam then divides by the root mean
  square of the very gradient that was just clipped, so a uniform rescale cancels:
  measured on identical gradients, one AdamW step moved the weights by 6.4014e-03
  with no clip and 6.4014e-03 with a clip at 0.5, a ratio of 1.000, and the same at
  a gradient norm of 429. A gradient clip under Adam bounds nothing about the step
  size; it changes direction, and only where the rescale is not uniform across
  parameters. It stays as a NaN/inf guard, not as a stabiliser.
- Everything that defines the comparison unchanged: 100-epoch budget, EMA, the
  committed 440/45 split, clean eval15, the three objectives, the parameter parity.

## 5. The crossing test, and why it does not settle the question

**The T4 disproved this file as a fix.** Run with it on the T4 (ae, seed 0), the
gradient norm per epoch was 21.7, 26.8, 60.5, 190.8, 123.0, 210.5, 252.8: it does
not settle, it grows. Validation peaked at 14.518 dB at epoch 6 and fell 2.9 dB by
epoch 10 with the training loss turning up. Same signature as
`stage2_strong.yaml`, only later. So the CPU crossing below is **not** evidence
that this recipe is stable: the 16.4-18.0 dB band it showed was an artefact of
that harness (a quarter of the training crop, 16 px instead of 256, and no mixed
precision), not a property of the recipe. It is kept only as a record of what was
measured and why it misled.

## 5a. The CPU crossing (superseded)

CPU, patch 16, batch 8, the real 100-epoch schedule, ae seed 0, stopped at epoch
20 (the live failure crossed at 11 and again at 15-19):

| epoch | train loss | grad norm | val PSNR | SSIM |
| --- | --- | --- | --- | --- |
| 1 | 0.4887 | 1.716 | 13.928 | 0.4186 |
| 5 | 0.3247 | 0.926 | 16.664 | 0.7007 |
| 10 | 0.3017 | 1.237 | 18.022 | 0.7603 |
| 11 | 0.3003 | 1.530 | 16.945 | 0.7186 |
| 15 | 0.2895 | 1.978 | 17.250 | 0.7433 |
| 19 | 0.2659 | 2.025 | 17.446 | 0.7470 |
| 20 | 0.2855 | 2.435 | 17.179 | 0.7537 |

The training loss falls throughout, the validation stays in a 16.4-18.0 dB band
across the epochs where the strong recipe collapsed, and no epoch is marked by the
divergence guard. This is a CPU run at a quarter of the training crop, so it is
evidence that the recipe no longer diverges in this harness, not proof about the
T4. Gradient norms climb to about 2.4, so the 0.5 clip binds on most steps; if a
T4 run shows the same, the next knob is the rate, not the clip.
