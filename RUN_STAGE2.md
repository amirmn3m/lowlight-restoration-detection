# Run Stage 2

If the runs overfit (validation PSNR peaking early and then decaying), `RUN_STAGE2_STRONG.md` describes a second recipe in `configs/stage2_strong.yaml` that adds paired-safe augmentation and stronger regularisation. This file describes the recipe that is running now and is unchanged.

## The numbers are pinned: determinism is on

Every training run sets `stage2.restoration.determinism: true`. What it does, and what it
cannot do:

- Seeds Python, NumPy, torch and CUDA from the run seed, and seeds every DataLoader worker
  from that seed plus its worker id. The shuffle order and the per-sample augmentation are
  both keyed on `(seed, epoch)`, not drawn from a generator that advances once per epoch:
  worker count and worker order cannot change which batches a run sees, and a run resumed
  at epoch 60 sees the batches the uninterrupted run saw at epoch 60.
- `cudnn.deterministic = True`, `cudnn.benchmark = False`, TF32 off, and
  `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- The run summary records the determinism state, every seed, the resolved config's
  sha256, the torch and CUDA versions and the device name, so a number can always be
  traced to the settings that produced it.
- **The limit, stated rather than implied.** CUDA has no deterministic implementation for
  a few ops: the bilinear `interpolate` backward, `index_put_` with accumulate, and some
  scatter paths. This project does not use the first (the U-Net upsamples with
  `ConvTranspose2d`) and the run raises if one is ever reached. cuBLAS reductions are
  deterministic once the workspace is fixed, but only for a given GPU model, driver and
  CUDA build: the same seed reproduces on the same card, not bit-identically across
  different cards.
- The cost on CPU, measured on this fixture: 0.74 s with determinism on against 0.75 s
  with it off for one epoch of two batches, which is noise. The T4 measurement is the
  Colab agent's.

## Mixed precision is off, and that is a measurement

Every training config sets `amp: false`. On a T4, one recipe, one seed, one variable:

| | gradient norm per epoch | validation PSNR |
| --- | --- | --- |
| amp on | 21, 27, 61, 191, 123, 211, 253 | 14.1 at epoch 5, 11.6 by epoch 10, training loss turning up |
| amp off | 1.213, 0.711, 0.652, 0.687, 0.690, 0.708, 0.824, 0.807, 0.799, 0.781 | rising to 17.719 at epoch 9, training loss monotone 0.5741 to 0.2879 |

The cause is the SSIM term, whose local variance cancels in half precision. The term is
now computed in fp32 even under autocast (`src/image_metrics.py`), which is defence in
depth: the primary fix is that the fast path is off.

It is off because it buys nothing here. Epoch times with amp off were 27.7, 28.2, 27.3,
26.4, 25.8 s, and with amp on 26.1, 23.8, 24.8, 23.8, 25.6 s. That is within noise of
each other on this workload. Do not turn it back on for speed.

**The base recipe's numbers were produced under this defect.** The 15.503 dB best and
12.485 dB last-epoch figures, and the late decay that was read as overfitting, all come
from runs with amp on. They have to be re-measured with amp off before anything is
concluded from them, and the control run that reproduces the old curve is the evidence
that the reading was the defect rather than the data.

Four commands, in this order. Each one is safe to re-run.

## Who writes the repository

The repository (`https://github.com/amirmn3m/lowlight-restoration-detection`) has **one
writer**. Every other contribution is merged into that writer's tree first and pushed from
there, never force-pushed over it. The delivery zip and its single Drive id are gone: a git
commit cannot be replaced by an incomplete one without leaving the old commit in the history,
which is what a zip on a Drive could not promise. On 2026-12-13 a stage 3/4 build was
overwritten by a Stage 2 build, and a separate packer bug shipped two archives without
`src/data`; `scripts/build_archive.py` still exists and still verifies a zip against the tree,
but nothing is delivered through it any more.

## A run directory with no `results.json` was interrupted

A run writes `results.json` only when its loop has finished (or the divergence guard
ended it). A directory that holds `last.pt`, `history.csv` and a config but no
`results.json` was cut short, and its timestamped name sorts *newer* than the run
that finished. S5 and S6 both skip such a directory and print why, instead of
resuming it: resuming it would silently continue an abandoned run from a few epochs
in. To continue one on purpose, name it:

    python scripts/train_restoration.py --family ae --seed 0 --resume outputs/runs/<stamp>_stage2-ae/last.pt
## 0. If the data is not on this machine yet

```powershell
python scripts/download_data.py
```

## 1. Check the 440 / 45 split

```powershell
python scripts/make_lol_split.py --check
```

**When it worked** it prints one line:

```
configs/lol_split_440_45.json matches the data: 440 train, 45 validation, fingerprint d06923c44fa27dbe...
```

**If it reports a mismatch**, your LOL files are not named the way the standard release is
(`our485/low/1.png` .. `485.png`). The committed file describes the standard release, so the
split no longer matches your frames. Regenerate it, which is deterministic and takes a second,
then commit the new file so the 45 held-out pairs are on record:

```powershell
python scripts/make_lol_split.py
git add configs/lol_split_440_45.json
```

`eval15` is the test set and is not in that file on purpose. Do not add it.

## 2. The dry run: 15 seconds on the CPU, no GPU, no data

```powershell
python scripts/dry_run_stage2.py
```

**When it worked** it ends with a table and one sentence:

```
family     params  last-epoch PSNR  input PSNR  best SSIM  epochs  seconds  run dir
ae      1,560,085      12.82        9.80      0.463       4        3  outputs/runs/...
vae     1,576,597      12.83        9.80      0.463       4        3  outputs/runs/...
gan     1,560,085      12.82        9.80      0.463       4        6  outputs/runs/...

all checks passed: forward, loss, backward, checkpoint, resume and figures for ae, vae, gan
```

The images are synthetic and the numbers mean nothing. What the run proves is that the forward
pass, the loss, the backward pass, the checkpoints, the resume and the figures all work on this
machine. The table above is what the dry run actually prints, measured twice on Python 3.11 with
the pins in `requirements.txt` and identical both times, because the fixture and the seeds are
fixed: a table that differs from it was measured with different code.

## 3. One real run

**The grid's recipe is `configs/stage2_strong_stable.yaml`.** That is the file `run_grid.py`
trains, and it is the one that produces a row: the grid selects a finished run by its recipe
fingerprint, so a run trained from another config is a real measurement the grid will not pick up.

```powershell
# the approved recipe, which is what the grid trains
python scripts/train_restoration.py --config configs/stage2_strong_stable.yaml --family ae --seed 0

# the base recipe: the default config, and not a grid row
python scripts/train_restoration.py --family ae --seed 0
```

**When it worked**, one line per epoch:

```
epoch 1/100 | train 0.8123 | val PSNR 13.412 dB (input 8.901) | SSIM 0.5312 | LPIPS 0.4821 | 11.4s | best
```

and at the end a run directory `outputs/runs/<stamp>_stage2-ae/` with `summary.md`,
`results.json`, `last.pt`, `best.pt` and two figures. Read `summary.md` first: it has the primary
result (the last epoch of the fixed 100), the best-by-validation result beside it, the dark-frame
baseline, and a line saying the numbers are measured with the EMA weights.

Stopping is safe at any point, and so is continuing:

```powershell
# Ctrl-C, then
python scripts/train_restoration.py --family ae --seed 0 --resume outputs/runs/<stamp>_stage2-ae/last.pt
```

On Colab a new session unpacks the project fresh, so the run only exists in the results folder
the notebook is configured with (section 1 of `colab_continue.ipynb`). The notebook's S5 cell
copies it back before looking for a checkpoint; on the command line, copy that folder into
`outputs/runs` first.

The run continues at the next epoch. It does not start over.

## 4. The test number, once per model

```powershell
python scripts/evaluate_stage2.py
```

**When it worked** it prints a table and writes it to `outputs/runs/<stamp>_stage2-test/`:

```
| family | seeds | PSNR (dB) | SSIM | LPIPS | dark frame PSNR (dB) |
| ae     | 0, 1, 2 | 18.412 ± 0.091 | 0.7124 ± 0.0031 | 0.2412 ± 0.0044 | 7.812 |
```

This is the only command that reads `eval15`. Training never touches it.

## The whole grid

```powershell
python scripts/train_restoration.py        # 3 families x 3 seeds, 100 epochs each
```

Nine runs, one directory each. On a 6 GB card that is a long night; on Colab, do one family and
one seed per session, copy `outputs/runs/` to Drive afterwards, and resume with `--resume` next
time.

## If something goes wrong

| Symptom | What to do |
| --- | --- |
| `CUDA was requested but PyTorch cannot see a GPU` | `python scripts/check_gpu.py`, then reinstall torch from the CUDA index (README step 2) |
| Out of memory on the 6 GB card | `--override stage2.restoration.batch=4`. Note it in the thesis: the batch is part of the recipe |
| `LPIPS needs the 'lpips' package` | `pip install lpips==0.1.4`. Without it PSNR and SSIM still work and `lpips` is recorded as null |
| The run hangs on Windows | `--override num_workers=0` |
| `budget_completed: false` in `results.json` | The divergence guard fired. That run is not a result: look at the log, fix what diverged, retrain |
| `the configured split file ... does not exist`, or `lists N pair(s), and the data on disk holds M` | Step 1 above: `scripts/make_lol_split.py` rewrites it, then commit the new file. A run never rewrites it for you |
