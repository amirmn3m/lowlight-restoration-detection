# The project, described for someone picking it up cold

This is the standing description of the work: what it asks, what it measures, how it is built, and
what state it is in. It describes the tree at `ad83bcb` on `main`. Where this file and the code
disagree, the code is right and this file is the thing to fix.

The other documents, and what each is for:

| Document | What it holds |
| --- | --- |
| `README.md` | the long form: setup, every command, every artifact, the published conventions, the limits |
| `docs/PROJECT.md` | this file, the standing description |
| `docs/CHANGES.md` | what changed on `main` and why, grouped by theme |
| `RUN_STAGE1.md` to `RUN_STAGE6.md` | one runbook per stage: the commands, what a good run prints, what to do when it fails |
| `docs/PAPER_NOTES.md` | the protocol against the published conventions, and the design's limits in the paper's own terms |
| `docs/PAPER_ARTIFACTS.md` | every table and figure the paper needs, in order, with what produces it and its status |
| `DEFECTS.md` | the ledger of faults found while building this, each with the gate that now prevents it |
| `TRUSTED.md` | what may be used from the measurements so far, what is withdrawn, and how a fresh session re-proves it |

---

## 1. The question, and why it matters

Low-light images are dark, noisy and low in contrast, and object detectors trained on well-lit
pictures lose accuracy on them. A large literature proposes restoration networks that brighten and
denoise such frames. What that literature measures, almost always, is image quality: PSNR, SSIM,
LPIPS against a bright reference.

The question here is narrower and more useful: **does restoring a low-light frame actually improve
what a detector finds in it?** A restorer can improve every image-quality score and still hurt
detection, because a detector does not want a pretty picture. It wants the edges, textures and
contrast its training distribution gave it, and a restorer that smooths noise also smooths the
evidence.

The design is a controlled comparison, not a new architecture. Three restoration families share one
backbone, one data pipeline, one training budget and one parameter count, so the only thing that
differs between them is the training objective. The detector is frozen and identical across arms,
the test frames are identical, the scoring code is identical, and the frames are worked on at one
documented size. Two published restorers are measured through the same loop as a check on the
in-house families, and three training-free preprocessing operators sit in the baseline table so the
simplest explanation ("just brighten it") is measured rather than assumed.

A second protocol asks the complementary question: with a detector that was itself trained on the
low-light dataset, does restoration still buy anything? That is Stage 6.

The work is a master's thesis. Its output is a paper for a peer-reviewed journal, and every number
in it comes from a run of this code.

---

## 2. The two datasets, and exactly how each is used

### LOL

- **What it is.** 500 pairs of the same indoor scene, one dark and one bright. 485 pairs are
  released for training and 15 for testing.
- **Where it comes from.** Hugging Face `geekyrakshit/LoL-Dataset`, downloaded by
  `scripts/download_data.py`. The mirror declares `license: unknown` on its dataset card, so no
  permission is stated; this project uses it for non-commercial academic research and redistributes
  no image file. The one figure that carried LOL pixels was removed for that reason (see section 9).
- **What it is used for.** Training the three restoration families, and scoring them. A bright
  reference is what makes PSNR, SSIM and LPIPS defined at all, so LOL is the only dataset here that
  can train a supervised restorer.
- **The split.** The 485 training pairs are split once into **440 train / 45 validation** by
  `scripts/make_lol_split.py`, with a fixed seed (20261212) and a SHA-256 fingerprint over both
  lists. The result is committed as `configs/lol_split_440_45.json`. The 15 test pairs (`eval15`)
  are never opened during training; they are scored once per trained model by
  `scripts/evaluate_stage2.py`. Using the 15 to pick an epoch would be model selection on the test
  set.
- **How it is fed.** 256 px crops from the native 600x400 frames, horizontal flip and a plus or
  minus 10 percent brightness jitter applied identically to both frames of a pair. The 45
  validation pairs are scored whole, at native size, so the PSNR is comparable with published LOL
  numbers.

### ExDark

- **What it is.** 7,363 real low-light photographs in 12 object classes (bicycle, boat, bottle,
  bus, car, cat, chair, cup, dog, motorbike, people, table), with 23,710 bounding boxes.
- **Where it comes from.** Images from the Hugging Face mirror `fuhao7i/ExDark` (fallback
  `ShantyCam/exdark`); boxes from the authors' own `ExDark_Annno` release, fetched from the
  Universiti Malaya Research Data Repository (DOI `10.22452/RD/JUSQEK`, CC0), with the mirror's COCO
  copy as a fallback; the split list from the authors' `Groundtruth/imageclasslist.txt`.
- **What it is used for.** Detection, only. It has no bright reference, so no restoration family
  can be trained on it in a paired way: an autoencoder or a VAE trained to reconstruct its own input
  learns the identity. Protocol A (Stages 1 and 3) therefore applies a frozen COCO detector to
  ExDark frames. Protocol B (Stage 6) trains a detector on the ExDark training split.
- **The official split.** 3,000 train / 1,800 validation / 2,563 test.
- **The membership a run actually uses.** 3,000 / 1,796 / 2,557. Ten frames are the same photograph
  as a frame in another split, and each leaves its own split, listed in
  `configs/exdark_excluded_images.json`. Nothing is deleted: the frames stay in the raw download and
  in the published totals. The scan that found them compares pixels, not just names, and confirmed
  26 duplicate pairs, 10 of them crossing a split boundary (`DEFECTS.md` D48, D49).
- **The labels.** Converted to one YOLO text file per image, in the canonical ExDark class order,
  and separately into COCO label space for scoring a COCO detector: the twelve ExDark classes map
  onto twelve COCO classes, and predictions of the other 68 COCO classes are ignored rather than
  counted as false positives. Boxes that stick out of a frame are clipped and counted, boxes with no
  area are counted, and an image with no boxes is kept as a background image and reported.

---

## 3. The stages, in order

Every stage writes its own run directory under `outputs/runs/<timestamp>_<stage>/` and never
overwrites an earlier one. `outputs/` is git-ignored: a number lives in the run that produced it,
not in the repository.

### Stage 1: the data and the baseline

**The question it answers.** What does a frozen COCO detector do on ExDark as it is, and does
simply brightening the frame already close the gap?

**Inputs.** The two downloads. No training, no GPU needed for anything except the baseline.

**What it does, in order.** Download (resumable) and verify against the published totals, the
official split and the per-class image counts; convert the annotations to YOLO and to COCO label
space, drawing checkable samples; hash every image into `data/manifest.json`; build the data card
(per-class counts, brightness histogram, image sizes, box density, label distribution, lighting
distribution, LOL pair brightness); run the frozen detector on the test split for every
preprocessing variant.

**Outputs.** `<stamp>_verify/verification.json`; `<stamp>_convert/figures/label_samples/`;
`data/manifest.json`; `<stamp>_datacard/` with the CSVs, the summary JSON and seven figures;
`<stamp>_baseline/` with `results.csv`, `results_strata.csv`, `results.json`, `summary.md` and the
figures. The baseline rows carry mAP@0.5 and mAP@0.5:0.95 with percentile bootstrap intervals over
images (500 resamples), per-class AP, per-brightness and per-object-size bins (100 resamples), a
confusion matrix, and a cross-check against Ultralytics' own evaluator.

**The settings that make the numbers comparable.** Confidence 0.001, one NMS IoU of 0.6 for every
model and variant, 640 px input, detections capped at 1000 per image, detectors frozen at their
published COCO weights: YOLO26s as the primary and YOLO11s as the reference. Preprocessing variants
are `none`, `gamma` (0.6, applied through a 256-entry lookup table) and `clahe` (clip 2.0, 8x8
tiles, on the L channel of CIELAB), each one operator at one setting, chosen before the grid and
never tuned on the test split.

**The commands.** Inside the pipeline it is one step:

```bash
python run_grid.py              # the whole pipeline, Stage 1 as step 2
python run_grid.py --skip-stage1  # leave the data card and the baseline out
```

By hand, and in this order:

```bash
python scripts/download_data.py
python scripts/verify_data.py
python scripts/make_manifest.py
python scripts/convert_labels.py
python scripts/make_data_card.py
python scripts/run_baseline.py
python scripts/benchmark_latency.py     # latency and throughput, per model, per device
python scripts/make_detection_grid.py   # the side-by-side detection figure
```

**The run document.** `RUN_STAGE1.md`.

### Stage 2: restoration training

**The question it answers.** Which training objective produces the best low-light restorer, at
equal capacity and equal budget?

**Inputs.** The LOL pairs, split 440/45, and nothing else. ExDark does not enter this stage.

**The three families.** One backbone (`src/models/unet.py`): three down stages and three up stages
at 32-64-128 channels, a spatial attention block after each of the six stages, the bottleneck at an
eighth of the input resolution, and a sigmoid head so a restored frame is in `[0, 1]`.

| Family | What differs | Generator parameters | Objective |
| --- | --- | --- | --- |
| `ae` | a deterministic 1x1 latent code | 1,560,085 | L1 + (1 - SSIM) |
| `vae` | a mean map and a log-variance map | 1,576,597 | the same + 1.5e-4 x KL, summed over the latent |
| `gan` | the `ae` generator, trained adversarially | 1,560,085 | the same + 0.1 x perceptual(VGG16) + 0.1 x BCE |

The spread is 1.06 percent, against the 5 percent the proposal allows, and
`check_parameter_budget` raises before training starts if it moves. The GAN's conditional 70x70
PatchGAN discriminator is a training device outside the budget; "capacity matched" is a claim about
the three generators.

**The budget.** 100 epochs for every family and seed, and the last epoch is the primary result. A
run that stopped at epoch 62 is not comparable with one that ran to 91, so the only thing that can
end a run early is the divergence guard (a non-finite loss, a training loss more than 10x its best,
or a validation metric 5 dB below its best for 10 epochs). A plateau is not in that list. Best by
validation is kept as a secondary result. Every reported number is measured with the EMA average of
the weights, and the raw weights are scored in the same pass and recorded beside them.

**Determinism.** `stage2.restoration.determinism: true` seeds Python, NumPy, torch and CUDA, keys
the shuffle order and the augmentation on `(seed, epoch)`, and fixes the cuDNN and cuBLAS settings.
It reproduces on the same card, not bit-identically across cards, and the run summary says so.

**Mixed precision is off** in every training config. On a T4 the fp16 path destabilised the run
through the SSIM term's half-precision variance and bought no measurable time; `DEFECTS.md` D9 and
D10 carry the comparison.

**Outputs.** Per run: `history.csv` and `history.json` (every loss term, PSNR, SSIM, LPIPS, the
dark-frame baseline, the learning rate, seconds), `last.pt` and `best.pt`, the training and sample
figures, `results.json`, `summary.md`, and the six provenance files every run writes. The test step
writes `<stamp>_stage2-test/` with `test_table.csv`, `test_table.md` and `test_results.json`.

**The commands.**

```bash
python scripts/make_lol_split.py --check
python scripts/dry_run_stage2.py                     # CPU, synthetic, about 15 seconds
python scripts/train_restoration.py --config configs/stage2_strong_stable.yaml --family ae --seed 0
python scripts/train_restoration.py                  # the grid's 3 families x 3 seeds
python scripts/train_restoration.py --family ae --seed 0 --resume outputs/runs/<run>/last.pt
python scripts/evaluate_stage2.py                    # eval15, once per trained model
```

Useful flags: `--family`, `--seed`, `--epochs`, `--resume`, `--limit-batches`, `--device cpu`,
`--beta-kl` (the configured VAE ablation), `--trust-checkpoint`.

**The run document.** `RUN_STAGE2.md`, with `RUN_STAGE2_STRONG.md` and `RUN_STAGE2_STABLE.md` for
the two non-grid recipes and the records they produced.

### Stage 3: detection on restored frames

**The question it answers.** With the detector frozen, does a frame restored by a trained network
produce better detections than the raw frame, or than a brightened one?

**Inputs.** The converted ExDark test split and at least one finished Stage 2 run.

**What it does.** Restores each test frame with the checkpoint, runs the frozen detector on the
restored frame, and scores it with the code that produces a baseline row. One row per checkpoint,
in the baseline table's own columns, so a Stage 3 file concatenates with a Stage 1 file.

**What makes a row comparable, enforced rather than intended.** The same detector call, the same
scoring function, the same frame geometry, and two independent checks: the row re-scores its own
detections with Ultralytics' matcher and AP code, and an identity restorer reproduces the baseline's
`none` detections bit for bit in the test suite. The working size is one documented number (640 by
default), applied to every frame in every arm, **downscale only**: nothing is cropped, because a
crop changes which objects are in the frame, and nothing is upscaled, because a restorer scored on
invented pixels is a different experiment. Ground-truth boxes are scaled by the same factor. The
size is checked against the split's own dimension distribution before a run starts.

**The control rows are the run's own.** Every Stage 3 run re-measures `none`, `gamma` and `clahe` at
the working size and writes them to `baseline_reproduction.csv`. A native-size Stage 1 row is never
the comparison baseline, and `require_same_geometry` refuses to compute statistics over rows
measured at different sizes.

**Chunked and resumable.** The split is processed 512 images at a time; each chunk's per-image
detections are cached beside the checkpoint that produced them, with a fingerprint of the settings,
the labels and the frames behind them. Re-running skips finished chunks, and a chunk from another
detector, checkpoint, alpha or image size is discarded rather than mixed in. Nothing else is cached.

**Two extra measurements the same loop carries.** `--blend` measures `alpha * restored + (1 - alpha)
* raw` for each configured alpha (0.25, 0.5, 0.75, 1.0), which separates "this restorer's output is
wrong" from "any change to the frame hurts". `--external zero_dce retinexformer` measures the two
published restorers at their published weights, with their licences recorded verbatim on every row
and `amp` forced off. Every restored row records how many frames it actually changed, which is its
effective n.

**Outputs.** `<stamp>_stage3/` with `stage3_table.md`, `stage3_table.csv`, `results.csv`,
`results_strata.csv`, `stage3.json` and the provenance files; and per row, beside the checkpoint,
`row.json`, its own `results.csv` and `results_strata.csv`, its figures, its `quality.json` when the
quality observer is on, and the chunk cache.

**The commands.**

```bash
python scripts/run_stage3.py --checkpoints outputs/runs/<stamp>_stage2-ae
python scripts/run_stage3.py                       # every finished Stage 2 run
python scripts/run_stage3.py --baseline-only       # only the control rows, per-image
python scripts/run_stage3.py --blend
python scripts/run_stage3.py --external zero_dce retinexformer
python scripts/run_stage3.py --checkpoint best --models yolo26s yolo11s
python scripts/run_stage3.py --limit 12 --chunk-images 5 --device cpu
python scripts/make_stage3_grid.py
python scripts/make_stage3_grid.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv
```

Other flags: `--cache-dir`, `--no-cache`, `--no-resume`, `--force`, `--no-cross-check`,
`--no-baseline`, `--no-baseline-per-image`, `--exact-baseline-check`, `--allow-baseline-mismatch`,
`--any-recipe`, `--trust-checkpoint`.

**The run document.** `RUN_STAGE3.md`.

### Stage 4 and 5: the statistics

**The question they answer.** Is a difference in the detection table real, is it large, and does
image quality transfer to detection at all?

**Inputs.** A Stage 3 run directory and nothing else. No data, no detector, no GPU. An analysis that
can change what it analyses is not an analysis.

**Two levels, printed side by side, because they answer different questions.**

- **The headline: one point per training run.** The treatment was assigned to a run, so the run is
  the experimental unit. A family is compared with a baseline at each seed, and the interval is a
  percentile bootstrap over those points. At three runs no significance test is claimed (the
  smallest two-sided p three pairs can produce is 0.25), and the row says so in its verdict.
- **The description: one point per image.** The same comparison over the test frames, with the
  Wilcoxon signed-rank test, the matched-pairs rank-biserial correlation and Cohen's dz. The images
  of one arm were all produced by one training run and are not independent replicates, so the row is
  labelled descriptive, its p-value is printed uncorrected, and no claim rests on it.

**Stage 5, the transfer coefficient.** `image_level_transfer` regresses the per-image change in
detection score on the per-image change in BRISQUE, paired by image id over the 2,557 frames.
BRISQUE is the primary axis because it needs no reference frame; LPIPS between the raw and the
restored frame is the secondary axis and is labelled as an amount of change rather than a quality
score. Both slopes are printed, and if they disagree in sign the report says the coefficient is not
identified by these data rather than keeping whichever axis suits the argument.

**Refusals.** `require_same_frames` compares the frame ids of every row before a single test is
computed; `require_same_geometry` refuses rows measured at different working sizes; a row whose
per-image value is NaN is refused rather than given a finite interval around a NaN mean; and the
report states the units of analysis once, in `stats.json` under `unit_of_analysis`.

**Outputs.** `<stamp>_stage4/` with `stats.md`, `stats.csv` and `stats.json`.

**The command.**

```bash
python scripts/run_stats.py --stage3-run outputs/runs/<stamp>_stage3
```

Flags: `--detector`, `--iterations`, `--no-images`, `--no-dataset-level`,
`--allow-missing-caches`.

**The run document.** `RUN_STAGE4.md`. The settings are in `configs/stage4.yaml`: 1000 bootstrap
resamples, 0.95 coverage, `alpha` 0.05, `min_pairs` 6, `transfer_min_points` 3.

### Stage 6: protocol B, the detector trained on ExDark

**The question it answers.** With a detector that has been trained on ExDark, does restoration still
buy anything?

**Inputs.** The ExDark training and validation splits, and one Stage 2 checkpoint per restoration
family at `stage6.restoration_seed`.

**What it does.** For every arm (the original frames, and one per restoration family), materialises
the training and validation frames at the working size, trains the detector on them, and evaluates
the trained detector **once** on the same 2,557-frame test split, through the same
`_predict_records` and `score_records`, into the same row layout with a `protocol` column that says
`B`. The default is four arms on `yolo26s`: `none`, `ae`, `vae`, `gan`.

**What differs between arms.** Only the frame that goes into training. Same detector, same seed,
same epochs, same augmentation, same validation split, same test split, same scoring.

**The guards.** Early stopping on validation mAP@0.5:0.95 with patience 15 and `min_delta` 0.001,
from `configs/stage2.yaml`; weight decay; the trainer's EMA; and the train/validation gap guard from
`src/diagnostics.py`, which reads `train_loss` and `val_loss` out of the run's own `history.json`.
Every decision is written to `early_stopping.json`, and the guard's verdict to `training.json`.
The checkpoint evaluated is `best` by default, and both epochs and digests are recorded.

**Outputs.** `<stamp>_stage6/` with `metadata.json`, `config.yaml`, `arms.json`,
`membership.json`, `frames.json`, `results.csv`, `stage6_table.md` and `.csv`, `stage6.json`; and per
arm, `train/<detector>__<arm>/` (the trainer's own outputs, `history.json`, `history.csv`,
`early_stopping.json`, `training.json`, the training-curves figure) and
`eval/<detector>__<arm>/` (`row.json`, its CSVs, its figures).

**The commands.**

```bash
python scripts/run_stage6.py
python scripts/run_stage6.py --smoke
python scripts/run_stage6.py --override 'stage6.families=[ae]'
python scripts/run_stage6.py --override 'stage6.arms=[none]' --override 'stage6.families=[]'
python scripts/run_stage6.py --override 'stage6.models=[yolo26s, yolo11s]'
python scripts/run_stage6.py --epochs 30
python scripts/run_stage6.py --checkpoints outputs/runs/<stamp>_stage2-ae
```

Flags: `--smoke`, `--epochs`, `--limit`, `--force`, `--keep-frames`, `--data-root`.

**The run document.** `RUN_STAGE6.md`. The settings are in `configs/stage6.yaml`.

### The four tables a reader rebuilds afterwards

These read a finished run and write a run directory of their own. None of them measures anything, and
none is a step in `run_grid.py`. They exist so a number can be checked instead of taken.

| What it writes | The command | What it is for |
| --- | --- | --- |
| `<stamp>_per_image_table/per_image_scores.csv` | `python scripts/make_per_image_table.py --stage3-run <dir>` | one row per frame, detector, arm, seed and class |
| `<stamp>_frame_list/frames.csv` | `python scripts/make_frame_list.py --stage3-run <dir>` | each row's frames with their sha256 |
| `<stamp>_claim_index/claims.csv` | `python scripts/make_claim_index.py --run <dir>` | for every number a report prints, the artifact, row and field it came from |
| `<stamp>_pixel-summary/pixel_summary.csv` | `python scripts/make_restoration_pixel_summary.py` | what each arm did to the pixels: luminance shift, share of pixels moved, the same over dark pixels |

And four paper tables the run does not produce: `scripts/make_capacity_table.py` (parameters and
MACs), `scripts/make_mde.py` (minimum detectable effect), `scripts/find_failure_cases.py` (the
frames where restoration cost the most), `scripts/make_runtime_table.py` (what the study cost to
run), plus `scripts/make_recipe_table.py` (what each run trained with, one column per run).

---

## 4. The repository layout

```
run_grid.py            one command that runs the eight steps in order, as subprocesses of the
                       project's own scripts
configs/               base.yaml (machine settings), stage1.yaml, stage2.yaml, stage3.yaml,
                       stage4.yaml, stage6.yaml, the two non-grid Stage 2 recipes,
                       lol_split_440_45.json, exdark_excluded_images.json
src/
  config.py            typed, validated config loader; unknown keys are errors
  constants.py         the family list, the ExDark and COCO vocabulary, official totals
  cli.py               shared plumbing: --config, --override, the run directory
  logging_utils.py     logging and the atomic writers (write_json, write_text, write_frame_csv)
  runtime.py           device selection, seeding, environment metadata
  provenance.py        git commit, dirty flag, config digests, pip freeze
  preflight.py         the gates: approved recipe fingerprint, working size, free disk, GPU
  paths.py, imaging.py, visualize.py, plots.py, preprocess.py
  data/                download, verify, exclusions, duplicates, exdark_official,
                       exdark_to_yolo, lol_split, datamodule, synthetic
  models/              blocks, the shared U-Net, the PatchGAN discriminator
  vendor/              the two published architectures (zero_dce_model, retinexformer_arch)
  train.py, training.py, losses.py, ema.py, image_metrics.py, diagnostics.py, checkpoint.py
  evaluate.py          the Stage 1 baseline path
  metrics.py           matching, COCO AP, bootstrap, strata, confusion matrix
  stage3.py            restore, detect, score one row; the chunk cache; the restorer registry
  stats.py             the paired tests, effect sizes, the decision rule, transfer coefficients
  stage6.py            protocol B: arms, frames, training, evaluation
  quality.py           BRISQUE, pinned to the reference implementation
  external.py          published weights and the pinned detector weights, by size and sha256
  runs.py              run classification by completion marker
  datacard.py, manifest.py, benchmark.py, pixel_summary.py, crosscheck.py
scripts/               one command per stage and per artifact (see section 3)
notebooks/             colab_stage1.ipynb, colab_full_grid.ipynb (the grid the paper's numbers
                       come from, pinned to a commit), colab_continue.ipynb,
                       kaggle_stage1.ipynb, and the two helper modules
tests/                 the pytest suite, plus its fixtures and child-process helpers
app/streamlit_app.py   the dataset browser and statistics GUI
docs/                  PROJECT.md, CHANGES.md, PAPER_NOTES.md, PAPER_ARTIFACTS.md, figures/
archive/stage1-2026-12-12/  the seven Stage 1 runs of 12 December, frozen, with their own README
outputs/               run directories (git-ignored)
requirements.txt       the pins for Python 3.11
requirements-colab.txt the same pins minus torch and torchvision, which the platform provides
pytest.ini             testpaths, the slow marker deselected by default
LICENSE                MIT
```

---

## 5. Configuration, and which files extend which

One loader (`src/config.py`) reads a YAML file, follows its `extends` chain, resolves relative paths
against the project root, and validates the result into typed dataclasses. An unknown key is an
error, not a warning: a typo in a config cannot silently do nothing.

```
base.yaml
└── stage1.yaml
    ├── stage2.yaml
    │   ├── stage2_strong.yaml            (a record, not a grid recipe)
    │   ├── stage2_strong_stable.yaml     (the approved grid recipe)
    │   └── stage3.yaml
    │       └── stage6.yaml
    └── stage4.yaml
```

What each file owns:

| File | What it sets |
| --- | --- |
| `configs/base.yaml` | `seed`, `device`, `num_workers`, logging, `outputs.root`, `paths.data_root`. Nothing machine specific: every path is relative and resolved at load time |
| `configs/stage1.yaml` | the class order and the ExDark to COCO map, the dataset sources and their expected totals, the exclusions file, the conversion settings, the data card, `baseline.*` (detectors, `imgsz`, `conf`, `iou`, `batch`, `max_det`), `evaluation.*` (preprocessing variants, bootstrap, strata, `cross_check_tolerance`), `benchmark.*`, `figures.*` |
| `configs/stage2.yaml` | `stage2.*`: the detector-training controls (epochs, batch, imgsz, early stopping, mosaic and mixup, detector learning rate), and `stage2.restoration.*`: the backbone, the objectives and their weights, the optimiser, EMA, the guard, determinism, `amp`, `beta_kl`, the split seed and file, `param_tolerance` |
| `configs/stage2_strong.yaml` | the earlier strong recipe, kept for its records; its own header records that the overfitting it was designed against was a mixed-precision artefact |
| `configs/stage2_strong_stable.yaml` | the recipe `run_grid.py` trains: the strong recipe's intent with `amp: false` and determinism on. The grid refuses to start unless this file's fingerprint is `APPROVED_RECIPE_FINGERPRINT` in `src/preflight.py` |
| `configs/stage3.yaml` | `stage3.*`: `checkpoint`, `chunk_images`, `resume`, `max_restore_pixels`, `working_size`, `blend_alphas`, `amp` (false), `metric_cross_check`. It may not change any detector or scoring setting it inherits |
| `configs/stage4.yaml` | `stage4.*`: `iterations`, `confidence`, `alpha`, `min_pairs`, `transfer_min_points`. It extends `stage1.yaml`, so it inherits the data and evaluation settings and none of the training recipe |
| `configs/stage6.yaml` | `stage6.*`: `arms`, `families`, `restoration_seed`, `models`, `seeds`, `checkpoint`, `keep_frames`, `amp` (true, for the detector's own training pass), `determinism` |

Two rules the chain enforces. A stage that measures may not change a setting that makes a row
comparable: `stage3.yaml` and `stage6.yaml` inherit the detector, `imgsz`, `conf`, `iou`, `max_det`,
the bootstrap and the strata from the stages below them, and the documents say nothing in those
files may change them. And a run's own `config.yaml` is the record: every run copies the merged
configuration it used into its directory, next to the stage file as it was on disk.

Any value can be changed for one run with `--override key=value` (repeatable, later values win),
which every script accepts except `scripts/check_gpu.py`, which takes no arguments. An override is
recorded in the run's `config.yaml` and therefore in the config hash.

---

## 6. How a run records its own provenance

Every script that starts a run writes the same six entries, in this order, before it does anything
else (`scripts/check_gpu.py` starts no run):

| File | What it holds |
| --- | --- |
| `run.log` | the full log, including warnings, opened first |
| `config.yaml` | the merged, resolved configuration the run actually used |
| `config.source.yaml` | the stage file as it was on disk, untouched |
| `metadata.json` | the command, seed, requested device, Python and package versions, GPU name and VRAM, the provenance record, and at the end the duration and the outcome |
| `git.json` | commit, short commit, branch, describe, whether the tree was dirty, how many files were uncommitted |
| `pip-freeze.txt` | the exact package set of this run |

Inside `metadata.json`, `provenance.git` holds the git record, `provenance.config` holds the SHA-256
of the resolved `config.yaml` and of `config.source.yaml`, and the same digest is at the top level as
`config_hash`. A run that was not started from a git checkout writes
`{"available": false, "reason": ...}` rather than pretending, which is exactly what the seven
December runs in `archive/` do: they were unpacked from a zip, and no commit can be attached to
them.

Beyond the six, provenance reaches into the measurements themselves:

- `data/manifest.json` holds one SHA-256 and byte count per image, written by
  `scripts/make_manifest.py`; `--verify` reports missing, changed and extra files. Its staleness
  window is documented: a same-size, same-mtime rewrite is not noticed.
- Detector weights are resolved by byte size and SHA-256 against the published values before they
  are loaded (`src/external.py`), and the digest is recorded on every row, Stage 1 rows included.
- Every restored row records the SHA-256 of the weights that produced it, the frames it measured
  (a combined digest and, through `make_frame_list.py`, each frame's own hash), the working size,
  the count of frames it downscaled, and how many frames the restorer actually changed.
- Every cached chunk carries a fingerprint of the labels, the frames, the checkpoint and every
  detector setting behind it, so a cache is never served to a question it was not measured for.
- `per_image.json` indexes the per-image records of a row, and `make_claim_index.py` maps every
  number a report prints back to the artifact, row and column it came from. A number that matches
  nothing is listed as `unmatched` rather than dropped.
- Artifacts are written atomically (a temporary file and a rename, retried on Windows), so a run
  killed mid-write leaves the previous file rather than a truncated one.

---

## 7. The rules the code holds itself to

These are enforced somewhere in the tree, not written in a document and hoped for.

1. **No reported number may come from the archived December run.** `archive/stage1-2026-12-12/` is
   a record, not an input: no script resolves a path into it, `run_grid.py` does not read it, and the
   Stage 1 table a run reports is the one that run measured, on the split the config names. The
   archived baseline was measured at native frame size on the 2,563-frame split, so it is neither
   the comparison baseline nor the current membership. `TRUSTED.md` decides what may be used from
   it: the dataset checks, the data card, the manifest, the parameter counts and the measurement
   machinery are kept, and every Stage 2 checkpoint and every PSNR, SSIM, LPIPS and detection number
   taken from one is withdrawn, because those checkpoints were trained with mixed precision on.
2. **Every number comes from a run that wrote it.** `outputs/` is git-ignored, and a results file
   left in the tree would be a number nobody can re-derive from the code beside it.
3. **A run that cannot vouch for its inputs stops rather than producing a number.** A converted tree
   that disagrees with the split is rebuilt and, if it still disagrees, stops the run. A table that
   mixes frame sizes or frame sets is refused before a statistic is computed. A Stage 2 checkpoint
   that will not load fails the run instead of shrinking the table. A cache that is missing,
   unreadable or holds a different number of frames stops a table rebuild, because a shorter table
   is a sample nobody chose.
4. **Completion is defined per run type.** `src/runs.py` holds a completion marker for each kind of
   run directory; a directory without its own marker is an interrupted run and is never selected as
   the newest. Selection is by content, never by name or timestamp.
5. **The approved recipe is checked, not trusted.** `run_grid.py` refuses to start unless
   `configs/stage2_strong_stable.yaml` hashes to `APPROVED_RECIPE_FINGERPRINT`. A run trained from
   another recipe is a real measurement the grid will not select.
6. **A number carries its measurement path.** Every reported metric names its device, precision,
   frame set and working size, and any resizing or caching between the model and the metric.
7. **Unknown configuration keys are errors**, and a value that fails validation stops the run with
   the file and the key named.
8. **Nothing in the tree depends on a Google Drive id or an absolute home path.**
   `tests/test_no_drive_ids.py` reads every text file in the tree and fails on a Drive file id, a
   Drive download URL in a notebook, or an absolute path into somebody's home directory. The results
   folder is one setting the notebook asks for, not a folder it searches for.
9. **Every fix ships with the test that would have caught it.** The suite runs before every push;
   the count is deliberately not written into any document, because a number written into a document
   went stale exactly that way.
10. **No stability claim from a harness that cannot show instability.** A claim about training
    stability names the device, the precision and the patch size, and says so in the same sentence
    when that is not the target device.
11. **A gate fails; it does not warn.** The archive completeness check, the recipe check, the
    working-size check and the data gate all exit non-zero. A check that can only warn is ignored at
    the worst moment.
12. **One definition per idea.** The family list, the ExDark vocabulary, the COCO map, the bootstrap
    and the newest-run picker each have one home, because a copy that drifts produces a number
    nobody can explain.

---

## 8. Running the whole thing on a fresh machine

**What you need.** Python 3.11 (64-bit), git, and about 12 GB of free disk (`MIN_FREE_GB` in
`src/preflight.py`, which the notebooks check before they start). A CUDA GPU is the default and is
what the timings assume; the pipeline runs on the CPU with `--device cpu` and `--allow-cpu`,
slowly.

**Get the code.**

```bash
git clone https://github.com/amirmn3m/lowlight-restoration-detection.git
cd lowlight-restoration-detection
```

**Set up the environment.** Order matters twice: torch comes from the CUDA index, and exactly one
OpenCV distribution may be installed, the contrib one, installed last.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python==4.14.0.94
python -c "import cv2, cv2.quality; print(cv2.__version__)"
python scripts/check_gpu.py
```

On Linux the same sequence works; the activation line is `source .venv/bin/activate`, and on a
server or container with no `libGL`, install `opencv-contrib-python-headless==4.14.0.94` in the last
step instead, which carries the same `cv2.quality` and needs no window library. In VS Code the
whole setup is one task ("Setup: install everything (run once)") and `F5` runs the grid.

**Prove the machine before spending a GPU night on it.**

```bash
python -m pytest -q          # the fast suite: no data, no GPU, no downloads
python scripts/dry_run_stage2.py   # three families on synthetic data, CPU, about 15 seconds
python run_grid.py --smoke   # the whole pipeline on four synthetic frames, CPU, about a minute
```

**Run it.**

```bash
python run_grid.py
```

That runs the eight steps: the data (download when absent, verify, convert, hash into a manifest),
Stage 1 (the data card and the frozen baseline on the split the config names), a one-step VRAM probe
per family, training `ae`, `vae` and `gan` at seed 0 for 100 epochs each with resume, `eval15` once
per trained model, the detector on the raw, gamma, CLAHE and restored frames plus the two published
arms, the paired statistics, and the figures. It stops before training if the recipe is not the
approved one, and it does not fall back to the CPU quietly.

The grid measures `yolo26s` only. The reference detector `yolo11s` is a deferred cross-check, run by
hand with `--models yolo26s yolo11s`, and no number comes from a `yolo11s` row until one has been
run. Stage 6 is not part of the grid; it is `python scripts/run_stage6.py`.

**On a cloud GPU.** `notebooks/colab_full_grid.ipynb` runs the whole grid on a free Colab T4, section
by section, from a pinned commit, and zips the numbers with a manifest that names the commit and the
device. `notebooks/colab_stage1.ipynb` runs Stage 1 alone; `notebooks/colab_continue.ipynb` picks a
session back up from the runs already on the results folder; `notebooks/kaggle_stage1.ipynb` is the
Kaggle T4 x2 route, which needs `scripts/build_archive.py` to make the dataset it attaches. None of
them is a fork: each calls the same scripts with the same configuration. A free session does not fit
a full training grid, so the recipe there is one family and one seed per session, resuming from
`last.pt`.

---

## 9. What is finished, what is waiting on real runs, and what is known to be limited

### Finished

- The data path: download, verification against the published totals and the official split, the
  duplicate scan and the ten exclusions, the label conversion in both class spaces, the manifest, the
  data card, and the tests that pin each of them. Measured on the real data.
- The baseline path and the scoring code: matching, COCO AP, the bootstrap over images, the strata,
  the confusion matrix, the two Ultralytics cross-checks, and the metric's agreement with a
  published SSIM implementation and with `pycocotools` in the test suite.
- The three restoration families, the dry run that proves the forward pass, the loss, the backward
  pass, the checkpoints, the resume and the figures on any machine, and the resumable trainer.
- Stage 3 end to end: restore, detect, score, cache, resume, the two cross-checks, the alpha sweep,
  the two published arms with their validations, the quality observer, and the figures.
- Stage 4/5: the two levels of comparison, the effect sizes with their intervals, the refusals, the
  dataset-level interval, and the transfer coefficient on both axes.
- Stage 6: arms, frame materialisation, detector training with its own history and guard, one
  evaluation per arm, and its smoke run.
- The four reader tables, the four paper tables' scripts, the claim index, the archive gate, the
  notebooks, the GUI, and the documents in this directory.

### Waiting on real runs

The code is finished and the measurements are not. Every restoration number in the tree was produced
by checkpoints trained with mixed precision on, and those are withdrawn (`TRUSTED.md`). What the
grid still has to produce, on a machine with a GPU:

- The amp-off training runs: `ae`, `vae` and `gan` at seed 0, 100 epochs each. Until they exist there
  is no PSNR, SSIM or LPIPS number this project may quote, and no `eval15` table.
- The Stage 3 rows measured on those checkpoints, the control rows re-measured at the working size
  beside them, the `quality.json` per row, and the table.
- The Stage 4/5 report over those rows: the headline intervals, the descriptive rows, the
  dataset-level interval and the transfer coefficients.
- The Stage 6 arms, which need a Stage 2 checkpoint each.
- The capacity, MDE, failure-case, compute and recipe tables over a real run, and the claim index
  over a real report.

The estimates the documents carry for this are arithmetic from measured pieces, not a measured grid:
about 45 minutes per training run on a T4, about four and a half minutes per restored row, and about
three hours for the grid as `run_grid.py` runs it. Stage 6's cost table is an estimate from model
size, because that stage was built on a machine with no GPU.

### Known limits, stated rather than discovered later

- **One seed per family in the grid, three in the design.** The headline carries one point per
  training run and claims no significance test; with one seed it is a mean of one. The between-seed
  condition cannot be evaluated until there are three runs per family.
- **The cross-check does not validate the labels.** Both halves score the same ground truth and
  agree by construction; on a deliberately corrupted ground truth the difference stayed at 0.0 while
  mAP moved. The labels are validated by re-deriving all 23,710 boxes from the authors' files and by
  comparing them against the mirror's copy, which agrees on 7,362 of 7,363 images.
- **The mirror is missing seven boxes** for the one image whose annotation file differs in
  extension case. It is a fallback, and `verify_data.py` says which files a run read.
- **BRISQUE scores luma only**, so a restorer's colour cast does not enter the primary quality axis.
  For the two published arms, which shift colour while brightening, that is a large omission and any
  claim about them has to carry it.
- **The alpha values are chosen, not sampled**, so the table reports rows through fixed points and
  says so; a slope across them would describe these rows, not estimate a dose response.
- **The frame-size convention is this project's own.** Downscale-only to 640 is neither the
  mmdetection convention (608 long side with padding) nor the Ultralytics one (640x640); it is stated
  as ours, and what it buys is that no pixel the network sees was invented.
- **The classical baselines are two operators at one setting each**, so "classical enhancement does
  not help" is the weakest sentence available until they are swept.
- **`yolo11s` has no row.** No number from a reference-detector row exists yet.
- **The licences.** LOL's mirror declares no licence, so no LOL image is redistributed and the one
  figure that carried LOL pixels was removed. ExDark's terms permit scholarly publication of
  results, and the 57 figures under `archive/` are rendered results rather than a redistribution of
  the dataset. Zero-DCE's code and weights are CC BY-NC 4.0, non-commercial and academic only, so
  that arm may be measured and reported here but neither its weights nor its vendored architecture
  may travel in a commercial redistribution. The detectors and the `ultralytics` package are
  AGPL-3.0, which covers the publication of measurements.
- **Nothing here is a paper.** `docs/PAPER_NOTES.md` and `docs/PAPER_ARTIFACTS.md` are the notes and
  the checklist behind one; the paper itself is not in this repository.
