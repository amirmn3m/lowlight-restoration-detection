# Run Stage 6: protocol B, the detector trained on ExDark

This is **protocol B** of the proposal: the detector is **fine-tuned on ExDark** instead of being
applied frozen. Protocol A (Stages 1 and 3) asks what restoration does to a detector that never
saw ExDark; protocol B asks the other question - with a detector trained on the dataset, does
restoration still buy anything? For every arm a detector is trained on the ExDark training split,
validated on the validation split, and then evaluated **once** on the same 2,557-frame test split
protocol A reports, by the same scoring code, into the same row layout. Two protocols, two
questions, one table.

Where the stage sits, so a table can never be read as the wrong protocol:

* **Stage 2** trains the restoration networks. This stage consumes one checkpoint per family and
  turns it into an arm: every training and validation frame is restored with it once, and the
  detector is then trained on those frames.
* **Stage 3** is protocol A's measurement. This stage shares its evaluation path and its test
  split: the same `_predict_records` over the same ground truth, the same `score_records`. It does
  not change what protocol A measures; Stage 3's code and rows are untouched.
* **Stage 4** is the statistics. A protocol-B row carries `RESULT_COLUMNS` first, in order, so it
  concatenates with a Stage 1 or Stage 3 file, and carries a `protocol` column that says `B`.
* **`run_grid.py` does not run this stage.** The grid is protocol A's, and adding detector
  training to it would change the cost and the scope of the approved recipe.

## 1. The default run

```powershell
python scripts/run_stage6.py
```

Four arms per detector: the original frames (`none`) and one arm per restoration family
(`ae`, `vae`, `gan`), each trained behind the newest finished Stage 2 run of that family at
`stage6.restoration_seed`. Every arm is one detector training run, so the default is four runs.

```powershell
python scripts/run_stage6.py --override 'stage6.families=[ae]'      # two arms
python scripts/run_stage6.py --override 'stage6.arms=[none]' --override 'stage6.families=[]'   # one arm
python scripts/run_stage6.py --override 'stage6.models=[yolo26s, yolo11s]'  # the reference detector too
python scripts/run_stage6.py --epochs 30                            # a shorter budget per arm
python scripts/run_stage6.py --checkpoints outputs/runs/<stamp>_stage2-ae ...  # name the checkpoints
```

The run set is configuration, not code: `stage6.arms` (control arms, by name from
`evaluation.preprocessing`), `stage6.families`, `stage6.models` (by name from `baseline.models`)
and `stage6.seeds` multiply into the list of training runs, and a name nothing can build is
refused when the config is loaded rather than after an hour of training.

`gamma` and `clahe` are available arms and are **off by default**. Protocol A already answers the
preprocessing question on a frozen detector - its control rows are `none`, `gamma` and `clahe`
measured at the same working size - and each extra arm here is a full detector training run, so
switching them on spends two more runs per detector re-answering a question that has an answer.
Turn them on when the thesis wants the trained detector's own dose response, and say in the text
that they are a second measurement of the same three conditions, not a new comparison.

**When it worked** the log ends with the table, and `outputs/runs/<stamp>_stage6/stage6_table.md`
holds it: one line per arm and detector with mAP@0.5, mAP@0.5:0.95, the bootstrap interval, the
epochs run, the best epoch, whether early stopping fired, and the difference against the `none`
arm of the same detector and seed.

**Stopping is safe.** Each arm's training directory is complete when it holds `training.json`, and
its row when the row directory holds `row.json`; a re-run skips both and continues with the next
arm. `--force` re-trains and re-evaluates. `--keep-frames` keeps an arm's materialised frames
(about 2 GB per arm at 640 px) instead of deleting them once the detector has finished.

## 2. A smoke run, on any machine, in about fifteen seconds

```powershell
python scripts/run_stage6.py --smoke
```

It writes a synthetic tree under `<data-root>/smoke` (8 train, 4 val, 4 test frames, one box
each), materialises one arm, trains `yolo26s` for one epoch on the CPU, writes its history and
figures, evaluates the trained checkpoint on the synthetic test split and writes the table. Its
runs go under `<data-root>/smoke/outputs`, never into `outputs/runs`, and every row is marked
`subset` in `results.csv`, in its `row.json` and in the table. **No number from it is a result.**

`--smoke --checkpoints <a Stage 2 run>` adds a restoration arm, so the restore-and-materialise
path is exercised too; `scripts/dry_run_stage2.py --epochs 1 --keep` prints run directories that
work for that.

What the smoke exercises, and what it stands in for:

| exercised for real | stood in for |
| --- | --- |
| the config, the arm and trial plan, the membership check | the real ExDark split (synthetic frames, one class, one box per frame) |
| materialising an arm, labels copied, `data.yaml` written | the 3,000-frame training split and the 1,796-frame validation split |
| the restoration arm's frame path (with `--checkpoints`) | a Stage 2 checkpoint trained on LOL rather than on 100 epochs |
| the trainer, the history file, the figures, early stopping, the guard | 100 epochs, a GPU, mixed precision, and any number that means anything |
| evaluation through `_predict_records`/`score_records` into `RESULT_COLUMNS` | a detector that has learned anything: one epoch from a random init predicts nothing, so mAP is 0 |
| the run metadata, the config hash, the commit, the table | the published COCO checkpoint: the smoke initialises from a model yaml, because fetching and verifying the real weights needs the network |

## 3. What a run writes

```
outputs/runs/<stamp>_stage6/
  metadata.json          stage, command, seed, device, config hash, git commit, outcome
  config.yaml            the resolved config this run used (its sha256 is in metadata.json)
  arms.json              the arms and the trials the config produced
  membership.json        the train/val/test frame counts and digests, both converted trees
  frames.json            per arm: frames, working size, split digests, restore cost
  train/<detector>__<arm>/
    results.csv results.png BoxPR_curve.png BoxP_curve.png BoxR_curve.png BoxF1_curve.png
    confusion_matrix.png confusion_matrix_normalized.png val_batch0_labels.jpg
    val_batch0_pred.jpg labels.jpg train_batch0.jpg args.yaml weights/{best,last}.pt
    history.json history.csv early_stopping.json training.json
    figures/fig_training_curves.png
  eval/<detector>__<arm>/
    row.json results.csv results_strata.csv figures/fig_curves_* fig_confusion_*
  results.csv            every row, RESULT_COLUMNS then the protocol columns
  stage6_table.md/.csv   the table a reader opens first
  stage6.json            the completion marker
```

`history.json` is the per-epoch record: the trainer's own columns (`train/box_loss`,
`train/cls_loss`, `train/l1_loss`, `metrics/precision(B)`, `metrics/recall(B)`,
`metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `val/box_loss`, `val/cls_loss`, `val/l1_loss`, the
learning rates) plus the two sums the overfitting guard reads (`train_loss`, `val_loss`). Nothing
is recomputed a second way, and a figure can be redrawn from it without retraining.

**The detector reports an L1 loss, not a distribution-focal loss.** YOLO26's trainer writes
`train/l1_loss` and `val/l1_loss` where YOLO11's writes `train/dfl_loss` and `val/dfl_loss`: the
distribution-focal loss is part of the head YOLO26 replaced. So a per-epoch loss comparison between
the two detectors is **not** a comparison of the same quantity, every axis in every figure here is
labelled with the trainer's own name for the series it draws, and the two detectors are never
merged into one loss figure. The history reads whatever columns the trainer wrote instead of a
fixed list, so either detector records what it actually trained on.

## 4. The artifacts, and the ones this stage does not produce

One number, one figure, one place. Each line is a file that exists in a run directory, what it
shows, and which split it describes.

| artifact | where | what it tells a reader |
| --- | --- | --- |
| per-epoch summary panels | `train/<arm>/results.png` | the trainer's own ten series over the run: the three training losses, precision, recall, the three validation losses, mAP@0.5 and mAP@0.5:0.95 |
| train-versus-validation curves | `train/<arm>/figures/fig_training_curves.png` | each loss term with its training and validation series on **one** axis, so the gap is a distance; the four detection metrics as validation-only panels, titled as such. `results.png` lays precision and recall in the same row as the training losses; this figure is the one that cannot be misread as four training curves |
| precision-recall, precision-confidence, recall-confidence, F1-confidence | `train/<arm>/BoxPR_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`, `BoxF1_curve.png` | the standard detection curves, on the **validation** split, drawn by the trainer at the end of training |
| confusion matrix, raw and normalised | `train/<arm>/confusion_matrix.png`, `confusion_matrix_normalized.png` | which classes the trained detector confuses, **validation** split, with background |
| the same curves for the reported row | `eval/<arm>/figures/fig_curves_*`, `fig_confusion_*` | the same quantities on the **test** split, drawn by the code that produced the number the table quotes. Two sets, two splits: the validation ones are what model selection saw, the test ones are the result |
| boxes drawn on a validation batch | `train/<arm>/val_batch0_labels.jpg`, `val_batch0_pred.jpg` | what the detector found against what is there, side by side |
| label distribution | `train/<arm>/labels.jpg` | the trainer writes it (class counts, x-y and w-h density, a box overlay); it is **not** promoted to this stage's figures. The labels are the dataset's, identical for every arm, and the data card already owns that description (`fig_class_counts.png`, `fig_label_distribution.png`, `fig_box_density.png`) |
| the one-dimensional box histograms (x, y, width, height) | not produced | the same reason: a property of the dataset, identical for every arm. If the thesis wants them, they belong in the Stage 1 data card, drawn once - not once per arm |
| the per-image detections behind every row | not produced by this stage | the records exist in memory and are dropped when the row is scored; `scripts/run_stage6_images.py` re-runs the same detectors over the same frames and writes them, which is what Stage 4's paired tests read. Section 9 |
| training-batch mosaics | `train/<arm>/train_batch*.jpg` | kept because the trainer writes them; they show the augmentation the run actually used, and carry nothing about the comparison |

Two of Amir's requests are answered by **not** producing a figure: the ten separate per-epoch
metric files (the two summary figures above carry the same numbers), and the per-arm label
distribution (the data card carries it once, for the dataset). Both are named here rather than
silently dropped.

## 5. Overfitting, and what each guard is wired to

* **Early stopping** on the validation mAP@0.5:0.95 - `stage2.early_stopping.metric`, patience 15
  epochs, `min_delta` 0.001, from `configs/stage2.yaml`. The trainer's own stopper is disabled
  (`patience=0`) so this project's metric and patience are the ones that decide, and every
  decision is written to `early_stopping.json`: the value per epoch, the best epoch, the epochs
  since it, and the sentence that ended the run. A run that stops early says so in the table.
* **Weight decay** from `stage2.optimizer.weight_decay`, passed to the trainer.
* **EMA** is the trainer's own average; `stage2.optimizer.ema` and `ema_decay` are applied to it,
  and the checkpoint this stage evaluates is the averaged one. The record says what was applied.
* **The train/validation gap guard** is `src.diagnostics.diagnose_training`, read from the same
  history file, with its verdict in `training.json` (`diagnosis`, `diagnosis_warning`) and in the
  log. It reads `train_loss` and `val_loss`, which is why those two sums are written into
  `history.json`; `tests/test_stage6.py` fires it on a real run of this stage and shows that the
  trainer's own spellings alone fire nothing.
* **A short run's validation loss is nearly constant**, because the EMA has barely moved from its
  initial weights: over ten epochs of eight frames it is the same number every epoch. On a real
  100-epoch run it moves. This is why the smoke's numbers mean nothing and why a run's own
  history, not a smoke, is the evidence.

## 6. What it costs

The estimates below are arithmetic from the model's size, not measurements: this stage was built
on a machine with no GPU. A real run prints its own epoch times, and those replace these numbers.

| step | estimate on the RTX 3060 laptop (6 GB) |
| --- | --- |
| materialise the `none` arm (4,796 frames downscaled and written) | 1-2 min |
| materialise a restoration arm (4,796 frames restored, ~640 px) | 2-4 min |
| one training epoch, `yolo26s`, 3,000 frames at 640, batch 8 | 3-4 min, plus ~30 s of validation over 1,796 frames |
| a full 100-epoch arm | 6-7 h |
| an arm that early-stops after ~40-50 epochs | 3-4 h |
| the default four arms, one detector | 12-28 h, depending on how many arms stop early |
| evaluating a trained checkpoint on the 2,557 test frames | 1-2 min |

The batch size is `stage2.batch` (8), which is what the 6 GB card was chosen for. If an epoch runs
out of memory, lower `stage2.batch` and say so in the run: it is part of the recipe.

## 7. What the numbers mean

* **The only thing that differs between two arms is the frame that goes into training.** Same
  detector, same seed, same epochs, same augmentation, same validation split, same test split, same
  scoring. The frames are materialised at `stage3.working_size`, which is the size protocol A's
  control rows are measured at, so the arms differ in the pixels and not in the resolution.
* **The interval inside a row is a bootstrap over test images**, which describes the split, not
  the training run. A spread over seeds is a different quantity and is not reported here: the
  default is one seed per arm, and one seed has no spread.
* **`delta` in the table is a plain difference** against the same detector's `none` arm at the same
  seed. It is not a confidence interval and not a significance test; Stage 4 owns those.
* **The checkpoint evaluated is `best`** (the epoch with the best validation mAP@0.5:0.95), and
  `stage6.checkpoint: last` reports the epoch training stopped at instead. Both epochs and both
  digests are recorded, so the choice is visible rather than assumed. Stage 3 reports `last` for
  the opposite reason: the restoration arms train a fixed budget with no selection.

## 8. If something goes wrong

| Symptom | What to do |
| --- | --- |
| `no finished Stage 2 run for family ae at seed 0` | Train it: `python scripts/train_restoration.py --family ae --seed 0`, or drop it from `stage6.families` |
| `the trees protocol B trains on are not the split protocol A scores` | Re-run `scripts/convert_labels.py` so both converted trees come from the current split |
| `CUDA was requested but PyTorch cannot see a GPU` | `python scripts/check_gpu.py`, reinstall torch from the CUDA index (README step 2), or pass `--device cpu` |
| out of memory during training | Lower `stage2.batch`; it is part of the recipe, so record it |
| out of memory while restoring frames | Lower `stage3.working_size` (and say so: it changes what every arm sees) |
| an arm's frames are missing and the run re-materialises them | Expected with the default `stage6.keep_frames: false`: they are rebuilt from the source frames |
| the smoke's mAP is 0 | Expected: one epoch from a random initialisation on noise predicts nothing. The smoke proves the plumbing, not a result |

## 9. The per-image records, which this stage does not keep

Stage 4's paired tests need one detection per frame per arm: that is what makes a test a pair of
the same image rather than a pair of two seeds. Stage 3 writes those records - one cached chunk
per `stage3.chunk_images` frames plus a `per_image.json` that points at them - and this stage does
not: `evaluate_trial` hands the records straight to `score_records`, which writes the aggregate
tables, and the records die with the call. A `run_stats.py --stage3-run` pointed at a Stage 6 run
therefore stops with `no Stage 3 run with per_image.json`, which is a missing artifact rather than
a fault in the statistics.

`scripts/run_stage6_images.py` writes it. It re-runs inference for every detector this stage
trained, over the same test frames, through the same chunked and resumable cache Stage 3 uses,
and writes the same index and the same chunks into a run directory of its own. No model is
trained and nothing in the Stage 6 run is modified.

```powershell
# the newest Stage 6 run under outputs\runs; about 10-15 minutes on the RTX 3060
python scripts/run_stage6_images.py

# then the statistics it feeds - the path is printed when the pass finishes
python scripts\run_stats.py --stage3-run outputs\runs\<stamp>_stage6b
```

What it writes, and where:

```
outputs/runs/<stamp>_stage6b/
  per_image.json         one entry per arm: detector, preprocessing, family, seed, images, cache, kind
  results.csv            every row, RESULT_COLUMNS then the protocol columns, as the Stage 6 run writes them
  results_strata.csv     the per-brightness and per-size rows
  stage3.json            the row records, under the name run_stats.py reads them by
  stage6b_table.md/.csv  one line per arm: mAP, the delta against `none`, and the mAP this stage reported
  stage6b.json           the completion marker
outputs/cache/stage6b/<stage6 run>/<arm>/
  chunk_*.npz            the per-image detections, 512 frames per file
  row.json results.csv results_strata.csv figures/
```

Three things about it are worth knowing before reading the table.

**It is the same measurement, and it says so.** Each row records `map50_source`, the mAP the
Stage 6 row reported for the same detector, and `map50_source_delta`, the difference. The two are
the same quantity measured twice, so a difference is a finding - a different ultralytics version,
say - rather than a rounding, and the run prints the largest one.

**The replicate unit is the detector, not the restoration checkpoint.** In protocol A a family has
one row per restoration seed; here each arm is one trained detector, so `seed` in the index and in
`stage3.json` is the *detector* seed and `restoration_seed` says which Stage 2 checkpoint restored
that arm's training frames. One detector per arm means the headline comparison prints its mean
difference and no interval: the smallest two-sided p a single pair could produce is 1.000.

**There is no `quality.json`, so the transfer coefficient is not computed from these rows.** The
quality axis is BRISQUE on the frame the detector is shown, and every arm here is shown the same
raw test frame - what differs is the data the detector was trained on. Stage 4 says so and
withholds the coefficient rather than reporting a slope over nothing. The paired per-image
comparison, the dataset-level interval and the descriptive rows are all produced.

**Stopping is safe.** A chunk that exists is never recomputed and a finished arm is reused whole,
so an interrupted pass continues where it stopped. `--force` measures every arm again, `--limit N`
measures the first N frames only (marked as a subset everywhere, and given its own cache
directory so it cannot clear a full pass's chunks), and `--device cpu` runs without a GPU.
