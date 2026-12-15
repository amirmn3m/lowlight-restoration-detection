# Stage 1 results archive, 12 December 2026

This directory holds the seven Stage 1 run directories produced on 12 December 2026, copied out of
the Google Drive results folder the project used at the time, so that the numbers and the figures
travel with the code that produced them. That folder belonged to another account and is no longer
read by anything; README section 16 says where a session keeps its results now.

**It is a record, not an input.** No script in this project resolves a path into `archive/`: every
number a session reports comes from running the scripts again. These files are here so a claim can
be checked against what was actually measured, and so a figure in the paper has a copy under
version control. They are not a dataset and not a cache, and they are not something to quote
without reading `TRUSTED.md` first.

## What produced them

Each directory is one run of one script, written the way `outputs/README.md` describes:

| Directory | Script | Holds |
| --- | --- | --- |
| `20261212-111151_download` | `scripts/download_data.py` | the download log and the mirrors it used |
| `20261212-113252_verify` | `scripts/verify_data.py` | `verification.json`: totals, split and per-class checks |
| `20261212-113259_convert` | `scripts/convert_labels.py` | the conversion report and the label samples |
| `20261212-113321_datacard` | `scripts/make_data_card.py` | the data card CSVs, the JSON and six figures on ExDark (the LOL pair figure was removed: see the licence section of the main README) |
| `20261212-113742_baseline` | `scripts/run_baseline.py` | `results.csv`, `results_strata.csv`, `results.json`, `summary.md` and the figures |
| `20261212-115436_benchmark` | `scripts/benchmark_latency.py` | `benchmark.csv`, `benchmark.json`, `benchmark.md` |
| `20261212-115610_detection_grid` | `scripts/make_detection_grid.py` | `figures/fig_detection_grid.png` |

Every directory carries the same six provenance files: `run.log`, `config.yaml` (the merged
configuration the run used), `config.source.yaml` (the stage file as it was on disk),
`metadata.json` (timestamps, command, seed, Python, torch and Ultralytics versions, GPU),
`pip-freeze.txt` (all 722 packages) and `git.json`.

## When and where

All seven ran on 12 December 2026 between 11:11 and 11:56 UTC, in one Colab session on a Tesla T4
(14.56 GB, CUDA 13.0, Linux 6.6.159+), Python 3.13.18, torch 2.14.1+cu130, ultralytics 8.4.233.
`metadata.json` holds the full environment of each run and `pip-freeze.txt` the exact package set.

## Which commit

Not recorded, and that is what `git.json` says in all seven directories:
`{"available": false, "reason": "not a git checkout, or git is not installed"}`. The tree was
unpacked in `/content` from the delivery zip, not cloned, so these runs cannot be tied to a commit
and cannot be reproduced bit for bit from one. The code they ran is the tree as delivered on
12 December; whether a later commit changes a measurement path is a claim to check, not provenance
this archive can supply.

## Mixed precision, and what TRUSTED.md withdraws

No run in this archive trains a model. The baseline, the latency benchmark and the detection grid
use the frozen pretrained detectors; the rest are data checks, a conversion and a data card. So no
mixed-precision checkpoint sits behind anything here. `TRUSTED.md` withdraws every Stage 2
checkpoint trained with `amp: true` (mixed precision on) and every PSNR / SSIM / LPIPS and Stage 3
detection number measured on one, and none of those is in this directory.

`TRUSTED.md` still decides what these numbers are worth, and it outranks this file. What it keeps
from these runs: the dataset checks, the data card, the manifest, the parameter counts, the
measurement machinery, and the baseline rows as Stage 1 measurements.

## The baseline here is not the paper's baseline

The rows in `20261212-113742_baseline` were measured on frames at their native size. The baseline a
restored row is compared against is re-measured at the working size of 640 inside Stage 3
(README section 6e), because a restored row at 640 beside a baseline at native size would differ in
geometry as well as in treatment, and `require_same_geometry` refuses to compute the statistics
while the two disagree. Read the 12 December baseline as the Stage 1 record of what the frozen
detector does on ExDark, and take the comparison baseline from the Stage 3 run.

## What is not here

* **No model weights.** The Drive folder held an empty `ultralytics/cross_check/` under the
  baseline run and nothing else: no `*.pt`, `*.pth` or checkpoint was in it, and none is here. The
  detector weights are re-fetched from their published release, not archived.
* **That empty directory is not here either.** Git does not store empty directories, so
  `20261212-113742_baseline/ultralytics/cross_check/` has no counterpart in this copy. Its absence
  loses no file.
* **Nothing was dropped for size.** All 114 files copied from the folder are present: 18,927,200 bytes, of which
  18,026,520 are 56 PNG figures and 900,680 are the numbers, the logs, the configs and the CSVs.

## The one edit made when copying

The ExDark annotation archive's Google Drive download URL appears in each run's `config.yaml` and
`config.source.yaml`, and in the download run's `run.log`. It carried a Drive file id, and
`tests/test_no_drive_ids.py` refuses Drive ids anywhere in the tree but `README.md`. The id was
replaced with `REDACTED-DRIVE-FILE-ID`, which is the only difference between these files and the
Drive copies. The URL pointed at the copy the ExDark authors' `Groundtruth/README.md` linked to,
which is gone; the Universiti Malaya deposit is the source `scripts/download_data.py` uses, and it
is listed in the same configuration block.

## How to check a claim against it

`results.csv` holds one row per model, preprocessing variant, level and class; `summary.md` holds
the same rows as tables; `results_strata.csv` holds mAP by brightness and object-size bin;
`results.json` holds the numbers with their bootstrap intervals and the cross-check.
`verification.json` holds every data check with its result. `benchmark.md` names the hardware it
timed on, and those timings are not comparable across hardware.
