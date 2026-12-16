# Run Stage 3

The measurement the thesis turns on: does a restoration network help the detector? One row per
trained checkpoint, in the same table as the baseline. Two commands, and both are safe to re-run.

Stage 3 needs what Stage 1 and Stage 2 produced: the converted ExDark test split (`data/`) and at
least one finished Stage 2 run under `outputs/runs/`.

## 1. One row, from one checkpoint

```powershell
python scripts/run_stage3.py --checkpoints outputs/runs/<stamp>_stage2-ae
```

**When it worked** the log ends with the row, in this shape:

```
ae(seed=0) on yolo26s: mAP@0.5 <mAP> [<low>, <high>], mAP@0.5:0.95 <mAP95>, row written to outputs/runs/<stamp>_stage2-ae/stage3/yolo26s__last/row.json
```

and `outputs/runs/<stamp>_stage3/stage3_table.md` holds the table. Read `stage3_table.md` first: the
control rows on top (`none`, `gamma` and `clahe`, measured by this run itself at the working size),
then one line per family with the mean and the spread over seeds, then the per-seed rows, then the
notes. The control rows are this run's own measurement, not a Stage 1 baseline run: a Stage 1 run
found under `outputs/runs` is compared against them field by field in
`baseline_reproduction.csv`, and a native-size Stage 1 row is never the same number as a control
row measured at 640.

## 2. The whole grid

```powershell
python scripts/run_stage3.py
```

Every finished Stage 2 run under `outputs/runs` is measured with the primary detector, and the table
comes out with `none / gamma / CLAHE` above `ae / vae / gan`. `--models yolo26s yolo11s` adds the
reference detector as a second set of rows.

**Stopping is safe at any point.** The split is processed in chunks of `stage3.chunk_images` images
(512 by default) and each chunk's detections are cached beside the checkpoint:

```
outputs/runs/<stamp>_stage2-ae/stage3/yolo26s__last/chunk_00000_00512.npz
```

The chunk files sit directly in the row's directory, beside `row.json` and the figures - there is
no `chunks/` subdirectory. `--cache-dir <path>` moves them; `ls <detector>__<checkpoint>/chunk_*.npz`
is how to see what a row has cached, and deleting those files is how to force a re-measure.

Re-running the same command skips every finished chunk. A session that dies loses at most one chunk.
`--no-cache` keeps nothing on disk, `--no-resume` recomputes, `--force` re-measures a row that
already exists, `--cache-dir <path>` keeps the cache somewhere else.

`--baseline-only` runs only the control rows' per-image pass and stops: it needs no Stage 2
checkpoint, it is chunked and resumable the same way, and it is the pass Stage 4 pairs the
restoration rows against. Every row records the per-image scores it was scored on and indexes them
in `per_image.json`, which `scripts/make_per_image_table.py` (one row per frame, arm, seed and
class) and `scripts/make_frame_list.py` (each row's frames with their sha256) read back from a
finished run without measuring anything again.

## 3. The figure

```powershell
python scripts/make_stage3_grid.py
```

The same scenes raw, raw with the detector's boxes, and restored with the boxes, one column per
family and seed. It reads the same deterministic scene sample the Stage 1 grid uses, so the two
figures line up.

```powershell
python scripts/make_stage3_grid.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv
```

The same figure for the frames the failure-case table ranks worst, written as
`fig_failure_grid.png` beside the sample: the sample is the typical case, and a null result needs
the frames where restoration cost the most. Each row's title carries what that frame lost, so the
figure cannot be read as a random selection. Run `scripts/find_failure_cases.py` first; it writes
the table from the same Stage 3 run.

## 4. The four tables a reader rebuilds afterwards

These read a finished run and write a run directory of their own. None of them is a step in
`run_grid.py`, and none of them measures anything: they exist so a reader can check a number
instead of taking it. Run them once the grid has finished, from the project root.

| what it writes | the command | what it is for |
| --- | --- | --- |
| `<stamp>_per_image_table/per_image_scores.csv` | `python scripts/make_per_image_table.py --stage3-run outputs/runs/<stamp>_stage3` | one row per frame, detector, arm, seed and class, scored with the report's own functions, so an interval can be recomputed in a spreadsheet |
| `<stamp>_frame_list/frames.csv` | `python scripts/make_frame_list.py --stage3-run outputs/runs/<stamp>_stage3` | each row's frames with their sha256, so membership can be diffed between two runs instead of trusted |
| `<stamp>_claim_index/claims.csv` | `python scripts/make_claim_index.py --run outputs/runs/<stamp>_stage4` | for every number a report prints, the artifact, row and field it came from; a number that matches nothing is listed as `unmatched` rather than dropped |
| `<stamp>_pixel-summary/pixel_summary.csv` | `python scripts/make_restoration_pixel_summary.py` | what each arm did to the pixels - luminance shift, share of pixels moved, the same over dark pixels - so two arms that are different treatments stop looking alike |

All four take the shared `--config` and `--override` flags. Each refuses rather than shortening its
table: a cache that is missing, unreadable or holds a different number of frames stops the run,
because a shorter table is a sample nobody chose. The first three need only the Stage 3 or Stage 4
run directory; the pixel summary re-reads the checkpoints, so it needs the Stage 2 runs on disk and
a GPU (`--allow-cpu` to do it anyway).

## 5. A smoke test, on any machine, in a minute

```powershell
python scripts/dry_run_stage2.py --epochs 1 --keep                # tiny throwaway checkpoints
python scripts/run_stage3.py --limit 12 --chunk-images 5 --device cpu `
    --checkpoints <the ae, vae and gan run directories the dry run printed> `
    --override stage3.max_restore_pixels=307200
```

Both flags are load-bearing. The dry run writes its run directories under a temporary tree of its
own, not under `outputs/runs`, so that its one-epoch checkpoints can never be picked up as a real
run by the test step or by a resume; without `--keep` that tree is deleted when it exits, and
without `--checkpoints` the second command scans `outputs/runs`, finds no Stage 2 run and stops
with `no Stage 2 run directories found under outputs/runs` (measured on 2026-12-15 with the pins
in `requirements.txt`). The dry run prints the three paths in its summary table; copy them in.

The checkpoints are one-epoch runs on synthetic data, so the numbers mean nothing; the paths, the
row layout, the cache and the table are what it proves. A `--limit` row is marked as a subset in
every table and in its `row.json`, so it cannot be mistaken for a result.

## What the numbers mean

* **The only thing that changes between a baseline row and a Stage 3 row is the frame that goes into
  the detector.** Same weights, same `imgsz`, `conf`, `iou`, `max_det`, same scoring code, same
  bootstrap, same strata, same frame size. Section 6 of the README says how that is enforced.
* **A restoration line is a mean and a standard deviation over seeds.** The interval inside a single
  row is a bootstrap over images, which describes the test split, not the training run. Do not mix
  the two in a sentence.
* **A frame larger than `stage3.max_restore_pixels`** (4 MP by default) is restored at its own
  resolution in overlapping 1024 px tiles with 128 px of context, never downscaled and never
  resized back. Tiling is exact except within the network's receptive field of a tile seam, which
  the margin covers, and `tests/test_stage3.py` pins bit-equality with a single pass for the
  shared backbone; a restorer that reads the whole frame at once (Retinexformer) is refused
  rather than tiled, because a tile is a different image for it, not a cheaper one. At the
  default working size no frame reaches the path at all: a frame whose long side is at most 2048
  has at most 2048^2 px, which is exactly the limit, so the count in `stage3_table.md` is
  normally zero.
  `--override stage3.max_restore_pixels=0` removes the limit if the card can take a 12-megapixel
  forward pass.
* **`restore ms/frame` is this machine's cost.** The detector's own timings in each row are the ones
  comparable with the baseline rows.

## If something goes wrong

| Symptom | What to do |
| --- | --- |
| `no Stage 2 run directories found` | Train one first: `python scripts/train_restoration.py --family ae --seed 0` |
| `skipping <run>: ... does not exist; has this Stage 2 run finished an epoch yet?` | That run has no `last.pt`. Measure a finished one, or use `--checkpoint best` if only `best.pt` exists |
| `CUDA was requested but PyTorch cannot see a GPU` | `python scripts/check_gpu.py`, then reinstall torch from the CUDA index (README step 2), or pass `--device cpu` |
| Out of memory during the restoration pass | Lower `stage3.max_restore_pixels` (e.g. `--override stage3.max_restore_pixels=1048576`). It is recorded in every row |
| `baseline_reproduction.csv` says there was no Stage 1 run to compare against | Expected on a machine that holds no Stage 1 run: the control rows are this run's own measurement and only the comparison is missing. Nothing needs running; do not quote a native-size Stage 1 row as the same number |
| A row's `metric_cross_check.within_tolerance` is `false` | The row's own mAP disagrees with Ultralytics' metric on the same detections. Do not use that row; the log names the difference |
| A row took much longer than the estimate | The first row restores every frame; later rows on the same machine reuse nothing, but a re-run does. Check `chunks.reused` in `row.json` |
