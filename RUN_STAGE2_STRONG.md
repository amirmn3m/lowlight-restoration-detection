# Stage 2, stronger recipe: what changed and why

**Read this first.** The diagnosis in this file is superseded. The destabiliser was
mixed precision, not the recipe: the same config and seed on a T4 gave gradient norms of
21 to 253 with `amp: true` and 0.65 to 1.21 with `amp: false`, and validation rising to
17.719 dB in ten epochs with it off against a 100-epoch best of 15.503 dB with it on.
`amp` is now false in every training config, and the SSIM term is computed in fp32 even
under autocast. This file is kept for its records and its reasoning, not as a fix.


`configs/stage2_strong.yaml` extends `configs/stage2.yaml`. It exists because the
first real run overfits: **ae, seed 0 on a T4** reached 14.09 dB validation PSNR
around epoch 20 and decayed to 12.68 dB by epoch 43, while the training loss went
flat from about epoch 20. 440 training pairs is a small set for 1.56 M parameters,
and after epoch 20 every further epoch fitted the training pairs better and the
held-out 45 worse.

`configs/stage2.yaml` is untouched, so the run that is training now stays exactly
reproducible. This is a second recipe, not an edit.

## The four knobs that changed

| knob | was | now | why it should reduce overfitting here |
| --- | --- | --- | --- |
| `stage2.restoration.optimizer.weight_decay` | 0.0001 | **0.01** | 100x stronger decoupled L2. With 440 pairs the unregularised solution keeps weights that fit the training pairs and drops the ones the held-out 45 need. 1e-4 was chosen for a comparison of objectives, not tuned; 1e-2 is a common starting point for a small paired dataset. |
| `stage2.restoration.dropout` | 0.0 | **0.1** | Spatial dropout on the bottleneck, before the latent head. The bottleneck is an eighth of the input resolution, which is where pair-specific content survives; dropping whole channels there forces redundant codes instead of one memorised one. |
| `stage2.restoration.data.rotate` | 0.0 | **5.0** degrees | The network currently sees the same square from the same frame at the same orientation every epoch. Rotation gives a different view per epoch. Capped per frame so the crop never contains the black triangles a rotation leaves in the corners. |
| `stage2.restoration.data.scale` | 0.0 | **0.15** | Same argument on scale: a 15 percent zoom range makes each epoch a different view of the scene, at no cost in correspondence. |
| `stage2.restoration.data.contrast` | 0.0 | **0.2** | Exposure varies between night photos. The pivot is the **dark** frame's own per-channel mean, used for both frames, so the two move together. |
| `stage2.restoration.data.colour` | 0.0 | **0.05** | One per-channel gain, drawn once per pair. This is the colour jitter; the three channels move together in both frames. |

Kept as they were: `flip` 0.5, `brightness` 0.1, the fixed 100-epoch budget, EMA
reporting (`ema_decay` 0.999), the committed 440/45 split, `eval15` as the
untouched test set, the three objectives and their weights, the 70x70 PatchGAN,
the learning rate, and the 5 percent parameter-parity check.

## Why this does not break the comparison

Every knob applies identically to `ae`, `vae` and `gan`:

* dropout sits in the trunk all three share, and it has **no parameters**, so the
  parity check that guards the comparison cannot move (there is a test for this);
* weight decay is one number, read by all three;
* the augmentation is in the data loader, upstream of the model.

And nothing is drawn per frame. Each transform is sampled once per pair and applied
to the dark frame and to its bright reference with the same parameters, so a pair
stays a pair. The per-frame variants (independent jitter per frame) are not offered
at all, which is the failure this design is built to make impossible.

## How to run the grid

```bash
# one family and one seed per session; the config is the only thing that changes
python scripts/train_restoration.py --config configs/stage2_strong.yaml --family ae   --seed 0
python scripts/train_restoration.py --config configs/stage2_strong.yaml --family vae  --seed 0
python scripts/train_restoration.py --config configs/stage2_strong.yaml --family gan  --seed 0

# score the test split once per trained model, exactly as before
python scripts/evaluate_stage2.py
```

`evaluate_stage2.py` reads each run's own `config.yaml` snapshot, so runs of the
two recipes can sit in the same `outputs/runs` and the table names the recipe each
row came from.

## Cost

The augmentation is done in the loader, on the CPU: rotating and rescaling a
600x400 frame before the crop costs roughly a third more per sample than the crop
and flip alone (measured here: 20 s per epoch before, 27 s after, same patch size
and batch). On a T4 that can make the loader the bottleneck rather than the GPU.
If GPU utilisation drops below about 80 percent, raise `num_workers` (it is 2 in
`base.yaml`) rather than shrinking the augmentation.

## What is measured, and what is not

Measured here, on the real 485 pairs, 2 epochs each, CPU, patch 32, eval 64, seed 0,
everything else equal:

| recipe | epoch 1 val PSNR | epoch 2 val PSNR | train loss 1 -> 2 |
| --- | --- | --- | --- |
| `stage2.yaml` | 15.597 | 14.929 | 0.5566 -> 0.4183 |
| `stage2_strong.yaml` | 15.068 | **16.643** | 0.5379 -> 0.4093 |

The two curves point in opposite directions after two epochs. **Two epochs is not
evidence of anything.** The strong recipe starts lower (dropout and a stronger
decay slow the first epoch) and has not begun to overfit at all. Whether it holds
up over 100 epochs is exactly what the grid has to measure.

Pair correspondence, measured on real LOL pairs with every new knob on: fitting
`high = a*low + b` per pair before and after augmentation leaves the slope and
offset in the same range (for example 5.547/0.199 before and 5.606/0.254 after on
one pair, 2.418/0.406 before and 2.448/0.310 after on another) and the correlation
unchanged. The slope does move on some pairs, which is the exposure jitter doing
its job: the mapping between the two frames is allowed to vary, the pixel
correspondence is not.

Unit tests that lock this down (`tests/test_paired_augmentation.py`): identical
frames stay identical after every transform; a marker lands in the same place in
both frames; a white pair stays white, so no rotation fill reaches the crop; with
the new knobs at 0 the pipeline draws exactly the numbers it used to; and one
forward/loss/backward step of each family trains with the strong config.

**Unproven:** whether this reduces overfitting over the full budget. That needs the
three-family grid on his GPU, comparing last-epoch validation PSNR against the runs
that used `configs/stage2.yaml`. Until then this file is a hypothesis with a
mechanism, not a result.
