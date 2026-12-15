# TRUSTED.md

What we keep from the work so far, what the evidence is, how a fresh session re-proves it,
and what would make us throw it away.

This is not a list of things we believe are fine. Every entry names the artifact, the
evidence it is right now, the check that re-proves it in a new session, the condition that
makes it untrusted, and what the notebook does when that condition is met. The notebook
that runs this register is `notebooks/colab_continue.ipynb`, section 8.

The rule behind all of it: **a step may be skipped only because its output is verified by
content in this session. Never because it was run once.** If a check cannot run at all,
the notebook recomputes rather than skipping, and says which check it could not run.

---

## 1. The data and the split

**Keep.** The LOL pairs, the ExDark images and labels, and the committed split file
`configs/lol_split_440_45.json`: 485 training pairs split once into 440 train / 45
validation, with `eval15` (15 pairs) held out as the test set and never used for training
or selection.

**Evidence.** The split file records its own provenance (`scripts/make_lol_split.py`, seed
20261212, counts 440/45) and a fingerprint over the file lists:
`d06923c44fa27dbeb2809268b6c58fbf1247335dcd9a501b276800fd03288004`. The split is derived
from the pairs actually on disk, and the script refuses a split file that describes other
data, overlaps itself, or holds too few pairs.

**Re-proof.** `python scripts/make_lol_split.py --check` recomputes the split from the
stems on disk and compares it with the committed file. The notebook also compares the
recorded fingerprint against the expected one, so a split file swapped for another is
caught even if it is internally consistent.

**Untrusted if.** The fingerprint differs, the counts are not 440/45, or the check exits
non-zero. Also if `eval15` appears in the training list.

**Then what.** The notebook stops. Nothing downstream is meaningful with a different
split: every number in the thesis is tied to this one.

---

## 2. The Stage 1 baseline rows

**Keep.** Six rows: `none`, `gamma` and `clahe`, at both detectors (yolo26s primary,
yolo11s reference), measured on the ExDark test split: the 2,557 frames that membership
holds once the ten duplicate frames have left their splits
(`configs/exdark_excluded_images.json`). These are the numbers every restoration result is
compared against, and a baseline row is comparable with a restored row only when both
cover the same test frames. So the baseline is measured on the same membership as every
other row - the split a run uses, not the download's 2,563. Rows measured on the
2,563-frame download are a different membership and are not used.

**Evidence.** Each row was written through the same `write_results` function the later
stages use, and its per-image detections are on disk as cached chunks, indexed by
`per_image.json` in the run directory. The Stage 3 baseline reproduction path scores a
baseline row with the same function that scores a restored row, and compares fourteen
columns (instances, precision, recall, ap50, ap50:0.95 and their low/high bounds, images)
with tolerances set from a measured one-patch-version drift: mAP@0.5 moved 0.0006,
mAP@0.5:0.95 0.001, the largest per-class AP 0.004, and the limits are about three times
that. Timings and parameter counts are excluded on purpose: they measure the machine, not
the detector.

**Where the records live, and how a fresh session gets them.** They are written to
`outputs/cache/stage3-baseline/<detector>-<preprocess>/chunk_*.npz`, which is outside
`outputs/runs` and so was never carried to the Drive by the original notebook's copy cell.
They belong in the results folder the notebook is configured with, at
`cache/stage3-baseline/` inside it, produced by the run `20261212-113742_baseline`. As of this
push that copy does **not** exist: the records were made in a Colab session and only the run
directory was copied back, so the first session that runs `colab_continue.ipynb` will find them
absent, recompute the baseline once, and then write the cache to that folder itself. After that
the restore step has something to restore and the baseline can be skipped.

**Re-proof in a fresh session.** Section 7 of the notebook restores the records from the
Drive into `outputs/cache/stage3-baseline/`, prints what it restored and from where, and
fails loudly, naming what is missing, when the Drive copy is absent. Section 8 then reads
the records back off disk and checks three things without touching the detector: every row
has its records, every row covers the same number of frames, and that number is the frames
the test split holds, 2,557 - read from the membership the converter and the verifier
compute, never from the download's 2,563. A row whose records are missing, unreadable or a
different size fails. A row measured on the 2,563-frame download is one of those: section 7
deletes it rather than reusing it, because the cache is keyed on the labels it was scored
against and those are not this membership's, and the baseline is measured once more -
about 21 minutes on a T4.

**If the restore cannot verify.** Section 9 recomputes the baseline with per-image
records on, re-checks them, and copies the new cache to the Drive. The notebook prints
which path it took: `restored`, `recomputed`, or a failure that stops it.

**Untrusted if.** A row has no per-image records (measured with caching off), the record
counts differ between rows, the count is not the 2,557 frames the split holds, or a chunk
will not load.

**Then what.** The notebook stops and says which row failed. The full AP-level re-proof,
which re-detects all 2,557 frames and compares the fourteen columns against the stored
summary, is available as `scripts/run_stage3.py --exact-baseline-check`; it needs the GPU
and about the time of a baseline run, so it is offered, not assumed.

**What is honestly not re-proved here.** The cheap check proves the records are present,
complete and consistent. It does not recompute AP, because AP is a dataset-level number
and needs the detector. That is a deliberate trade, stated so nobody mistakes the check for
more than it is.

---

## 3. Capacity parity across ae, vae, gan

**Keep.** The three generators are within 5 percent of each other in parameters, so the
comparison is about the objective and not about capacity.

**Evidence.** `parameter_table` builds each family on the shared backbone (three down and
three up stages, 32-64-128 channels, spatial attention after each stage) and counts
parameters; `check_parameter_budget` computes the spread and raises outside the tolerance.
The check runs at the start of every training run and its result is recorded in the run's
summary.

**Re-proof.** The notebook recomputes the table in the fresh session and prints the three
counts and the spread, then asserts the budget. Nothing is read from a stored file.

**Untrusted if.** The spread exceeds 5 percent, or the printed counts differ from the
recorded ones (a changed backbone).

**Then what.** The notebook stops. A capacity change invalidates the comparison.

---

## 4. The measurement machinery

**Keep.** The detector protocol, the per-image records, the paired statistics, the
tolerance checks and the ap95 fix.

**Evidence, item by item.**

- **Protocol.** One frozen detector per row, the Stage 1 settings, no fine-tuning. An
  identity restorer reproduces the baseline's `none` detections bit for bit, including on
  a frame whose size needs padding, which is the test that the frame path itself is right.
- **Per-image records.** Every row caches one record per image, chunked and resumable,
  indexed in `per_image.json`. Stage 4 reads those chunks rather than re-detecting, and a
  chunked cached collection is tested to produce exactly the records an unchunked one
  produces.
- **Paired statistics.** One pair per image, not per seed; paired tests with Holm
  correction and effect sizes; the bootstrap seeded so an interval can be reproduced.
- **The ap95 bug.** `run_stats.py` built the mAP@0.5:0.95 column from a second call that
  never passed the ten COCO thresholds and so defaulted to 0.5, duplicating mAP@0.5. It is
  fixed, and the fix is pinned by two tests. **It could not have touched the ap50 column:**
  the ap50 value came from the first call, which passed 0.5 explicitly, and the corrupted
  column was the second one. So the ap50 column is not a casualty of the bug: 0.6509 to
  0.2586 mAP@0.5 is what that run measured, and any ap95 figure from it is void and must be
  recomputed.

  **It is not a result this project reports, for a different reason.** The checkpoint behind
  it was trained with mixed precision on, which this project withdrew (D9, D10): fp16 changed
  the SSIM term and the training curve, so a checkpoint trained that way is not the checkpoint
  the approved recipe produces. The number describes that checkpoint, the measurement path
  around it is sound, and the amp-off re-run supersedes it as the project's result. The
  direction is also the published one - a frozen detector plus enhancement loses mAP - so what
  the re-run decides is the magnitude, not the sign. `docs/PAPER_NOTES.md` says the same thing
  in the paper's own words; `DEFECTS.md` part 2C says it about this checkpoint.

**Re-proof.** The notebook runs the archive gate, the ap95 tests and the run-classification
tests from the fresh checkout; it checks that the fixed code is the code present (see
entry 7); and the Stage 4 cell recomputes the statistics from the new Stage 3 rows.

**Untrusted if.** A per-image record set is missing or truncated, the identity test fails,
or any of those tests fail in the fresh session.

**Then what.** The notebook stops. The measurement path is not something to continue on
with a doubt in it.

---

## 5. The augmentation and crop tests

**Keep.** The paired augmentation (crop, flip, small rotation, scale jitter, colour and
contrast jitter applied identically to both frames) and the crop pipeline.

**Evidence.** A marker placed in the low frame appears in the same place in the high frame
after augmentation; the pair correspondence is asserted rather than assumed. The strong
recipe's augmentation was also scanned across all 440 real pairs: no collapsed targets, the
low-to-high relation intact everywhere. 53 pairs do have more than 2% of target pixels
pinned at 0 or 1 (worst 24%), which is a real hazard for a loss that divides by local
variance, and it is recorded rather than hidden.

**Re-proof.** `tests/test_paired_augmentation.py` runs in the fresh session with the rest
of the suite.

**Untrusted if.** A pairing test fails, or a scan of the real pairs shows a collapsed
target.

**Then what.** The notebook stops before training. An unpaired augmentation silently
teaches the model to hallucinate.

---

## 6. The archive gate and run classification

**Keep.** `scripts/build_archive.py` (refuses to finish unless every file in the tree is in
the zip byte for byte and the extracted archive imports every entry point) and the run
classification in `src/runs.py` (`RUN_MARKERS` per run type; a directory without its own
marker is interrupted and is never selected as the newest run).

**Evidence.** The packer once dropped `src/data` because of a filter on the path component
"data", and two bad zips reached the Drive. The gate now catches exactly that case, with a
test that reintroduces it. Run selection once took the newest directory by name, which
would have resumed a 3-epoch interrupted run instead of the finished one; the tests now
pin the correct behaviour, including "a completed run beats one the guard stopped".

**Re-proof.** The notebook runs `tests/test_archive_is_complete.py`,
`tests/test_report_fixes.py` and `tests/test_run_selection.py` from the fresh checkout.

**Untrusted if.** Any of them fails.

**Then what.** The notebook stops.

---

## 7. The fixed training code itself

**Keep.** The three fixes from today, because everything below them depends on them.

**Evidence.** `amp: false` in `configs/stage2.yaml` (with the epoch-time and
gradient-norm comparison as the reason); the SSIM term computed in fp32 with autocast
disabled around it; the skipped-step counter and AMP scale on the epoch line and in
`history.csv` and `results.json`. Measured: the fp16 SSIM backward returned NaN in 849 to
14,741 gradient entries on real dark crops where fp32 was finite; after the fix, fp32, fp16
and bfloat16 give identical values and identical gradients.

**Re-proof.** The notebook checks the three facts behaviourally out of the checkout it is about
to train with - it loads that checkout's config and asserts `amp` is false, runs the
autocast-disabled SSIM test and calls `format_epoch_line` - and runs the tests that pin them. It
does not grep the source (`HANDOFF.md` section 4, item 12).

**Untrusted if.** `amp: false` is absent, the autocast-disabled block is absent, or the
skip counter is absent. That means the checkout is not the fixed code, whatever its name.

**Then what.** The notebook stops before training.

---

## What is deliberately NOT trusted

These are kept only as records, and no number from them goes into the thesis until it is
re-measured with mixed precision off:

- **Every Stage 2 checkpoint and every PSNR / SSIM / LPIPS number on the Drive.** All were
  trained with `amp: true`, which is the defect. The base recipe's 15.503 dB best and the
  strong recipe's 14.504 dB peak are both from contaminated runs.
- **The Stage 3 detection numbers on those checkpoints.** The measurement code is sound
  (entry 4), but it was measuring contaminated restorers.
- **The "overfitting" reading of the base recipe.** Withdrawn, not replaced: the control
  that reproduces the old curve with amp on is what would show the reading was the defect.
- **Any claim of stability from a CPU harness at patch 16 without autocast.** That harness
  cannot show the failure, so it cannot report that there is none.
