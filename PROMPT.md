# The whole project, handed over

This is the document to give someone who has never seen this work: a new supervisor, a
collaborator, or an agent picking it up cold. It says what the study asks, what was measured,
what the numbers are and where each one lives, how the code is laid out and in what order to run
it, and what the work cannot claim. Section 12 is a prompt you can paste into a fresh session to
put an assistant to work on it.

Every number below is traceable to a run directory or to a file in this repository. Where a
number has no artifact, it is not here. Where the code and this document disagree, the code is
right and this document is the thing to fix.

The other documents, and what each is for:

| Document | What it holds |
| --- | --- |
| `README.md` | the long form: setup, every command, every artifact, the conventions, the limits |
| `docs/PROJECT.md` | the standing description of the design and the stages |
| `docs/PAPER_NOTES.md` | the protocol against the published conventions, and the design's limits |
| `docs/PAPER_ARTIFACTS.md` | every table and figure the paper needs, with what produces it |
| `docs/CHANGES.md` | what changed on `main` and why, by theme |
| `DEFECTS.md` | every fault found while building this, with the gate that now prevents it |
| `TRUSTED.md` | what may be used from the measurements, what is withdrawn, and how it is re-proved |
| `RUN_STAGE1.md` ... `RUN_STAGE6.md` | one runbook per stage: commands, what a good run prints, what to do when it fails |

---

## 1. The question

Low-light photographs are dark, noisy and low in contrast, and a detector trained on well-lit
images loses accuracy on them. A large literature proposes restoration networks that brighten
and denoise such frames, and it almost always scores them on image quality: PSNR, SSIM, LPIPS
against a bright reference.

The question here is narrower: **does restoring a low-light frame actually improve what a
detector finds in it?** A restorer can improve every image-quality score and still hurt
detection. A detector does not want a pretty picture; it wants the edges, textures and contrast
its training distribution gave it, and a restorer that smooths noise also smooths the evidence.

The design is a controlled comparison, not a new architecture. Three restoration families share
one backbone, one data pipeline, one training budget and one parameter count, so the only thing
that differs between them is the training objective. The detector is identical across arms, the
test frames are identical, the scoring code is identical, and every frame is prepared at one
documented working size. Two training-free operators (gamma, CLAHE) sit in the baseline table so
the simplest explanation, "just brighten it", is measured rather than assumed.

The centrepiece is the mismatch. In this experiment the GAN produced the best full-reference
restorations of the three families and the worst detection scores, under both protocols. That
ordering, at nearly equal deployed capacity, is the result the paper is built on: it says image
quality did not identify the better detector input, and it does so with capacity held fixed so
"your GAN is just bigger" cannot explain it away.

Two protocols answer two different questions:

- **Protocol A** freezes a COCO-pretrained detector and asks whether a restored frame is a better
  input for a detector that has never seen the low-light domain.
- **Protocol B** trains a separate detector in each image domain and asks whether restoration
  still buys anything once the detector has adapted to low light.

The work is a master's thesis (Banha University, Department of Artificial Intelligence). Its
output is a paper prepared for *Scientific Reports*. Every number in it comes from a run of this
code.

---

## 2. The data, and exactly how each part is used

### ExDark (detection)

- **Official release:** 7,363 images, 23,710 bounding boxes, 12 classes (bicycle, boat, bottle,
  bus, car, cat, chair, cup, dog, motorbike, people, table), official split 3,000 train /
  1,800 validation / 2,563 test.
- **Sources:** images from the Hugging Face mirror `fuhao7i/ExDark`; boxes from the authors' own
  `ExDark_Annno` release (Universiti Malaya Research Data Repository, DOI `10.22452/RD/JUSQEK`,
  CC0); the split from the authors' `imageclasslist.txt`.
- **What was actually analysed:** 7,353 images and 23,671 boxes, split 3,000 / 1,796 / 2,557.
  Ten frames are the same photograph as a frame in another split and each leaves its own split;
  they are listed in `configs/exdark_excluded_images.json`. Nothing is deleted from the raw
  download or from the published totals.
- **The test split used everywhere:** 2,557 frames holding 7,099 annotated objects, mean
  normalised luminance 0.1321.
- **Conversion:** one YOLO label file per image in the canonical ExDark class order, plus a copy
  remapped into COCO's 80-class space for scoring a COCO detector. 50 boxes were clipped to
  their frame and none dropped for zero area.
- **Split integrity, and what the checks establish.** `scripts/verify_data.py` re-derives every
  one of the 23,710 boxes from the authors' files and compares them with the written labels, so
  a lost, moved or relabelled box fails the check. A pixel-level duplicate scan found 26
  duplicate pairs, 10 of them crossing a split boundary (`DEFECTS.md` D48, D49). The scan cannot
  catch a wrong *reading* of the annotation format, because it re-derives with the same reader;
  that reading was settled from outside the code by comparing the parsed boxes with the
  mirror's COCO copy, identical on 7,362 of 7,363 images. The mirror is missing seven boxes on
  the one image whose annotation file differs in extension case (`2015_00391`).
- **Why ExDark is detection-only:** it has no bright reference, so no paired restorer can be
  trained on it. An autoencoder trained to reconstruct its own input learns the identity.

### LOL v1 (restoration)

- **What it is:** 500 pairs of the same indoor scene, one dark and one bright; 485 released for
  training, 15 for testing.
- **Source:** Hugging Face `geekyrakshit/LoL-Dataset`. The mirror declares no licence, so no LOL
  image is redistributed in this repository and the one figure that carried LOL pixels was
  removed for that reason.
- **The split:** the 485 training pairs are split once into 440 train / 45 validation with seed
  20261212, fingerprinted over both lists and committed as `configs/lol_split_440_45.json`.
  The 15 test pairs (`eval15`) are never opened during training; they are scored once per
  trained model by `scripts/evaluate_stage2.py`. Using them to pick an epoch would be model
  selection on the test set.
- **How it is fed:** 256 px crops from the native 600x400 frames, horizontal flip and a plus or
  minus 10 percent brightness jitter applied identically to both frames of a pair. The 45
  validation pairs are scored whole at native size, so PSNR is comparable with published LOL
  numbers.

### COCO

The detector is initialised from published COCO weights in both protocols; no COCO image is
used. COCO matters here for one reason: the 12 ExDark classes map onto 12 COCO classes, and
predictions of the other 68 COCO classes are ignored rather than counted as false positives.
That mapping is `EXDARK_TO_COCO` in `src/constants.py` and is the only reason a COCO detector
can be scored on ExDark at all.

---

## 3. The three restoration families, and their exact objectives

One backbone (`src/models/unet.py`): three down stages and three up stages at 32-64-128 channels,
a spatial attention block after each of the six stages, a bottleneck at an eighth of the input
resolution, and a sigmoid head so a restored frame is in `[0, 1]`. Only the latent head and the
training objective differ.

| Family | What differs | Generator parameters | Objective |
| --- | --- | --- | --- |
| `ae` | a deterministic 1x1 latent code | 1,560,085 | L1 + (1 - SSIM) |
| `vae` | a mean map and a log-variance map | 1,576,597 | L1 + (1 - SSIM) + 1.5e-4 x KL |
| `gan` | the `ae` generator, trained adversarially | 1,560,085 | L1 + (1 - SSIM) + 0.1 x VGG16 feature + 0.1 x adversarial (BCE) |

- **Capacity.** Parameter spread 1.06 percent against the 5 percent tolerance the proposal
  allows; MACs at 640x480 are 50.706 GMACs per frame for AE and GAN and 50.784 for VAE, a spread
  of 0.16 percent. The GAN's conditional 70x70 PatchGAN discriminator (2,768,705 parameters) is a
  training device outside the budget; "capacity matched" is a claim about the three generators,
  not about training cost. `check_parameter_budget` raises before training starts if the spread
  moves.
- **The KL term.** Summed over latent elements and averaged over the batch, which is the textbook
  formulation; the latent is 128x32x32 = 131,072 elements per 256 px crop, so the term is in the
  hundreds of nats. `beta_kl` is 1.5e-4, chosen by a stated criterion rather than tuned: it puts
  the KL at about 10 percent of the loss on the first batch at initialisation (0.350 of
  reconstruction against 252.6 nats, so 0.10 x 0.350 / 252.6 = 1.4e-4, taken as 1.5e-4). Every
  run records the share it actually got as `train_kl_share`. The recorded epoch-level fractions
  were 65.1 percent at epoch 1 and about 0.0094 percent at epoch 100. The target and the observed
  fractions are different quantities and the paper states both.
- **The GAN's losses.** A VGG16 feature loss and a patch-discriminator adversarial loss, each
  weighted 0.1, added to the same two reconstruction terms. The discriminator is discarded at
  scoring time.
- **The budget.** 100 epochs for every family and seed, and the last epoch is the primary
  result; best-by-validation is kept as a secondary result and is never substituted into the
  primary comparison. Only the divergence guard may end a run early (non-finite loss, a training
  loss more than 10x its best, or a validation metric 5 dB below its best for 10 epochs). A
  plateau is not in that list.
- **The recipe actually run** (`configs/stage2_strong_stable.yaml`, fingerprinted and checked by
  `run_grid.py` before it starts): 256 px paired crops, batch 8, AdamW, learning rate 1e-4, one
  epoch of warm-up then cosine decay to 1e-6, weight decay 0.01, gradient norm cap 0.5, EMA decay
  0.999, seed 0, `amp: false`, `determinism: true`.
- **Why mixed precision is off.** On a T4 the fp16 path destabilised training through the SSIM
  term's half-precision variance: the same recipe and seed with amp on gave gradient norms of 21
  to 253 and validation falling 2.9 dB, with amp off gave norms near 0.7 and validation rising to
  17.7 dB. It bought no measurable time (`DEFECTS.md` D9, D10).
- **Every reported restoration number is measured with the EMA average of the weights**, and the
  raw weights are scored in the same pass and recorded beside them.

---

## 4. The detector

- **Primary:** YOLO26s, initialised from its published COCO checkpoint.
- **Protocol A:** frozen. Never trained or fine-tuned on ExDark; every arm runs the same weights.
- **Protocol B:** a separate YOLO26s is trained per arm, all starting from the same COCO weights.
- **YOLO11s is not an arm.** It is named in the configuration as a reference detector and has no
  measured row; no number in the paper comes from it. The grid measures `yolo26s` only, and a
  `yolo11s` row exists only if someone runs `--models yolo26s yolo11s` by hand.
- **Weights are resolved by size and SHA-256** against the published values before they load
  (`src/external.py`), and the digest is recorded on every row.
- **Inference settings, identical in every arm:** confidence floor 0.001, one NMS IoU of 0.6,
  at most 1,000 detections per image, `imgsz` 640, `ultralytics==8.4.233`.
- **What the network is actually shown:** the working size is the resolution a frame is prepared
  or restored at, not the network's input. The detector then letterboxes every frame to a square
  640x640 canvas, preserving aspect ratio, padding with 114, `scaleup` on, `rect=False`. A 4:3
  frame therefore reaches the network as 640x480 of content inside a 640x640 canvas, in every arm.
- **The working size is this project's own convention.** Downscale only, never crop, never
  upscale, so no pixel the network sees was invented; boxes are scaled by the same factor. The
  size is chosen from the split's own dimension distribution (modal long side, rounded up to a
  multiple of 32, clamped to [640, 2048]) and is 640 here. It is neither the mmdetection
  convention (608 long side with padding) nor the Ultralytics one (640x640), and the paper says so
  rather than implying comparability with published absolute numbers.

---

## 5. The two protocols

### Protocol A: the frozen detector

**What it tests.** Whether a restored frame is a better input for a detector that has never seen
the low-light domain. The detector is identical in every arm, so the only thing that changes is
the frame.

**The arms.** Six: raw, gamma (exponent 0.6 through a 256-entry lookup table), CLAHE (clip 2.0,
8x8 tiles, on the L channel of CIELAB), and the three trained families. The three control rows
are re-measured inside every Stage 3 run at the same working size and written to
`baseline_reproduction.csv`; a native-size Stage 1 row is never the comparison baseline.

**What makes a row comparable, enforced rather than intended.** The same detector call, the same
scoring function, the same frame geometry; two independent checks (the row re-scores its own
detections with Ultralytics' matcher and AP code, and an identity restorer reproduces the
baseline's `none` detections bit for bit in the test suite); and `require_same_geometry` refuses
to compute statistics over rows measured at different sizes.

**Its scope limit.** Freezing is what makes the comparison about restoration rather than about
retraining, and it keeps every arm on the same weights. The cost is that the design cannot
estimate detector-training variance at all: two fine-tuned detectors would differ by an amount
this protocol cannot see. Every claim is conditional on this checkpoint, and the honest phrasing
is "with this detector", not "in general".

### Protocol B: a detector trained in each domain

**What it tests.** Whether restoration still buys anything once the detector has adapted to low
light. For every arm (raw, AE, VAE, GAN) the training and validation frames are materialised at
the same working size, a detector is trained on them, and it is evaluated once on the same
2,557-frame test split through the same prediction and scoring functions.

**What differs between arms.** Only the frame that goes into training. Same detector family, same
seed, same epochs, same augmentation, same validation split, same test split, same scoring.

**The guards.** Early stopping on validation mAP@0.5:0.95 with patience 15 and `min_delta` 0.001,
weight decay, the trainer's EMA, and a train/validation gap guard that reads the run's own
`history.json`. Every decision is written to `early_stopping.json` and the guard's verdict to
`training.json`. The actual run lengths were 81, 100, 100 and 90 epochs for raw, AE, VAE and GAN.

**Its scope limit, stated plainly.** Protocol B produced no image-level transfer coefficient.
The remeasurement pass exported per-image detection records but not paired quality scores, so the
regression of detection change on quality change has no points and `run_stats.py` prints "not
reported" with a count of zero rather than a number. Protocol B also differs from A in detector
weights, training-data exposure and class training setup, so cross-protocol score comparisons do
not isolate the effect of adaptation; the key comparison is the ranking within each protocol.
Each Protocol B comparison has one pair of training runs, so no between-seed interval or
significance test is available.

---

## 6. The statistics

Two levels, printed side by side, because they answer different questions.

- **The headline: one point per training run.** The treatment was assigned to a run, so the run
  is the experimental unit. A family is compared with a baseline at each seed, and the interval
  is a percentile bootstrap over those points. At one run per family no significance test is
  claimed (the smallest two-sided p three pairs can produce is 0.25), and the row says so.
- **The description: one point per image.** The same comparison over the test frames, with the
  Wilcoxon signed-rank test, the matched-pairs rank-biserial correlation and Cohen's dz. The
  images of one arm were all produced by one training run and are not independent replicates, so
  the row is labelled descriptive, its p-value is printed uncorrected, and no claim rests on it.
- **The dataset-level interval.** 1,000 paired image resamples with identical sampled image ids
  in both arms, recomputing pooled mAP per arm and taking the difference. The marginal interval
  for the raw Protocol A row used 500 resamples. These are descriptive and unadjusted.
- **Effective n, not n.** Zero differences are dropped before the paired test and counted. A
  non-finite value is not dropped: it refuses the row, because a metric that could not be
  computed for an image is not the same as a metric that did not change.
- **The minimum detectable effect.** Analytic, two-sided normal approximation, alpha 0.05,
  nominal power 0.80, n = 2,557 paired images. The archived per-image chunks were not available
  when it was computed, so the standard deviation of the differences was reconstructed from the
  reported paired mean and Cohen's dz (sd = |mean| / |dz|). It describes the sensitivity of the
  per-frame estimand under a constant-shift model; it is not a power estimate for pooled mAP or
  for independently trained models, and a signed-rank MDE was not computed.
- **The decision rule the project defines.** A difference is reported as supported only when the
  interval excludes zero, the Holm-adjusted p-value is below 0.05, and the difference is larger
  than the between-seed standard deviation. With one run per family the third condition cannot be
  evaluated, so no row is "supported" in the project's sense; every row is a measurement on one
  checkpoint. The Stage 4 report for Protocol A states that no Holm correction is applied,
  because no significance test is claimed at one run per family; where `docs/PAPER_NOTES.md`
  describes Holm as covering every test, the run's own report is the authoritative record.
- **Refusals.** `require_same_frames` compares the frame ids of every row before a single test is
  computed; `require_same_geometry` refuses rows measured at different working sizes; a row whose
  per-image value is NaN is refused rather than given a finite interval around a NaN mean.
- **The transfer coefficient.** `image_level_transfer` regresses the per-image change in
  detection score on the per-image change in BRISQUE, paired by image id over the 2,557 frames.
  BRISQUE is the primary axis because it needs no reference frame; LPIPS between the raw and the
  restored frame is the secondary axis, labelled as an amount of change rather than a quality
  score. Every axis is oriented so larger is better quality, so a positive coefficient means
  better quality went with better detection. The two axes are reported side by side and are not
  compared with each other, because an amount of change has no direction.

---

## 7. The results

`outputs/` is git-ignored: a number lives in the run that produced it. The run directories below
are the ones the paper's numbers come from. Each is a directory under `outputs/runs/` holding
`run.log`, `config.yaml`, `config.source.yaml`, `metadata.json`, `git.json` and `pip-freeze.txt`,
plus the artifacts named.

| Run directory | What it measured |
| --- | --- |
| `20261216-130303_download` | the dataset download |
| `20261216-132812_verify`, `20261216-133018_verify` | verification against the published totals and split, before and after conversion |
| `20261216-132914_convert` | labels to YOLO and to COCO space, with label samples |
| `20261216-133622_datacard` | the data card: per-class counts, brightness, sizes, box density |
| `20261216-134303_baseline` | the frozen YOLO26s baseline on raw ExDark, native size, with strata and cross-checks |
| `20261216-135045_stage2-ae`, `20261216-153151_stage2-vae`, `20261216-164745_stage2-gan` | the three restoration runs, seed 0, 100 epochs, amp off |
| `20261216-192615_stage2-test` | `eval15`, scored once per trained model |
| `20261216-192741_stage3` | Protocol A: six arms, per-image records, baseline reproduction |
| `20261216-200445_stage4` | Protocol A statistics: 36 comparisons, 18 image-level quality rows, 9 dataset-level rows |
| `20261216-202005_stage3-grid` | the raw-versus-restored detection grid figure |
| `20261216-202422_stage6` | Protocol B: four trained detectors, one evaluation each |
| `20261217-161124_stage6b` | Protocol B remeasured with per-image records, on the same weights |
| `20261217-164142_stage4` | Protocol B statistics over those records |
| `20261217-160216_mde` | the minimum detectable effect |
| `20261217-143736_failure_cases` | the frames where restoration lost the most objects |
| `20261217-143629_capacity`, `20261217-143520_recipe` | parameters and MACs; what each run trained with |
| `20261217-174311_stage3-grid` (and later re-runs) | the failure grid figure |

### 7.1 Capacity and image quality

Source: `20261217-143629_capacity/capacity.csv` for the capacity rows;
`20261216-192615_stage2-test/test_table.csv` for the held-out quality rows.

| Restorer | Parameters | GMACs/frame | PSNR (dB) | SSIM | LPIPS |
| --- | --- | --- | --- | --- | --- |
| AE | 1,560,085 | 50.706 | 17.805 | 0.7788 | 0.2258 |
| VAE | 1,576,597 | 50.784 | 17.684 | 0.7753 | 0.2287 |
| GAN | 1,560,085 | 50.706 | 19.546 | 0.7853 | 0.2047 |

The GAN led all three full-reference metrics on the 15 held-out LOL pairs. The VAE scored
slightly below the AE on all three. The parameter spread is 1.06 percent and the MAC spread 0.16
percent, both measured at batch size one in float32 at 640x480; the MAC estimate covers
convolutional and linear layers only.

### 7.2 Protocol A: frozen detector on ExDark

Source: `20261216-192741_stage3/stage3_table.md` and `results.csv` for the scores;
`20261216-200445_stage4/stats.md` and `stats.json` for the intervals and the per-frame analysis.

| Test input | mAP@0.5 | mAP@0.5:0.95 | Delta vs raw [95% image interval] |
| --- | --- | --- | --- |
| Raw | 0.6503 | 0.3580 | reference |
| CLAHE | 0.6410 | 0.3558 | not estimated |
| Gamma | 0.6289 | 0.3465 | not estimated |
| AE | 0.6242 | 0.3413 | -0.0261 [-0.0340, -0.0173] |
| VAE | 0.6175 | 0.3367 | -0.0328 [-0.0410, -0.0239] |
| GAN | 0.6018 | 0.3288 | -0.0485 [-0.0578, -0.0388] |

- Relative to raw, dataset mAP@0.5 fell by 2.61 points for the AE, 3.28 for the VAE and 4.85 for
  the GAN; all three intervals lay below zero. The learned restorers ranked in the same order at
  mAP@0.5:0.95.
- The classical controls moved less: CLAHE by -0.9 points and gamma by -2.2 points in mAP@0.5.
- The per-frame analysis measured a different quantity, the mean of the paired per-image AP
  differences at IoU 0.5: -2.81 points for the AE, -3.53 for the VAE, -4.51 for the GAN, all
  three descriptive intervals below zero.
- The analytic minimum detectable effects for those three contrasts were 1.36, 1.43 and 1.48
  points (range across the design 1.36 to 1.53 at mAP@0.5, 0.91 to 1.02 at mAP@0.5:0.95). The
  observed reductions are two to three times the MDE, so this is a detectable loss rather than a
  null result.
- The one contrast whose per-frame interval included zero is AE against gamma: +0.06 points
  [-1.01, +1.09] per frame, with a dataset difference of -0.48 points [-1.30, +0.40]. An interval
  that includes zero does not establish equivalence, and the per-frame and dataset estimates are
  not interchangeable.
- Matched objects at IoU 0.5, Protocol A: the AE lost 311 annotated objects and gained 176; the
  VAE lost 353 and gained 189; the GAN lost 392 and gained 174. Every restorer recovered some
  individual objects despite a lower aggregate score, and the GAN had the largest net loss.
  Source: `20261217-143736_failure_cases/failure_cases.md`.

### 7.3 Protocol B: a detector trained in each domain

Source: `20261216-202422_stage6/stage6_table.md` for the trained rows;
`20261217-161124_stage6b` for the remeasured scores and their intervals;
`20261217-164142_stage4` for the paired analysis.

| Test input | mAP@0.5 | mAP@0.5:0.95 | Delta vs raw [95% image interval] |
| --- | --- | --- | --- |
| Raw | 0.6881 | 0.4302 | reference |
| AE | 0.6480 | 0.4049 | -0.0401 [-0.0508, -0.0285] |
| VAE | 0.6388 | 0.4023 | -0.0493 [-0.0615, -0.0377] |
| GAN | 0.6175 | 0.3856 | -0.0705 [-0.0820, -0.0588] |

- Raw frames retained the highest score; the GAN ranked last among the learned arms, so the
  image-quality ranking did not reverse under matched training.
- The absolute mAP of every arm was higher in B than in A, including the raw control, and the gap
  between each restorer and its raw control was larger. Because B differs in detector weights,
  training-data exposure and class training setup, the cross-protocol scores do not isolate the
  effect of adaptation.
- The original Stage 6 rows and the remeasured pass differ by less than 0.0003 in mAP@0.5 in
  every arm; the difference is recorded per row as `map50_source_delta` rather than dropped.
- The per-image deltas in the Stage 4 report are -0.0423 (AE), -0.0463 (VAE) and -0.0636 (GAN),
  each from a single pair of training runs, so no interval and no test is claimed.

### 7.4 Cost

Source: `benchmark.csv` of the latency run and the compute table of `make_runtime_table.py`.

- Protocol A: 34.7 to 35.1 ms per restored frame (restorer forward pass plus detector stages)
  against 7.44 ms for the separate raw-input run, about 4.7 times as large, with restoration
  accounting for about 73 percent of the summed time. The raw run used native-size source frames
  while the restored frames had a maximum long side of 640 px, so the ratio is neither a
  matched-resolution comparison nor a camera-to-result latency.
- Protocol B: 5.4 to 5.5 ms per image, detection on prepared frames only, restoration excluded.
  Each arm was timed once, so no timing variability is estimated.
- Compute: 13.77 wall-clock hours assigned to GPU runs across 19 timed runs. This is not a
  utilisation-weighted total and excludes the later re-evaluation.

### 7.5 The one-sentence result

At nearly equal deployed capacity, on the same frames and through the same scoring code, the
restorer with the best full-reference image quality (the GAN) was the worst input for detection
under both a frozen and a domain-trained detector, and every learned restorer scored below the
raw frame.

---

## 8. The code, stage by stage

### 8.1 Environment

- Python 3.11 (64-bit), git, about 12 GB free disk (`MIN_FREE_GB` in `src/preflight.py`).
- The runs reported here were made with Python 3.11.9, PyTorch 2.14.1 with CUDA 13.0,
  Ultralytics 8.4.233, 77 packages resolved, on an NVIDIA GeForce RTX 3060 Laptop GPU with 6 GB.
- A CUDA GPU is the default and is what the timings assume. The pipeline runs on the CPU with
  `--device cpu` and `--allow-cpu`, slowly.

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

On Linux the same sequence works (`source .venv/bin/activate`); on a machine with no `libGL`
install `opencv-contrib-python-headless==4.14.0.94` in the last step instead. Order matters
twice: torch comes from the CUDA index, and exactly one OpenCV distribution may be installed,
the contrib one, installed last, or `cv2.quality` (BRISQUE) is missing.

Prove the machine before spending a GPU night on it:

```bash
python -m pytest -q                 # the fast suite: no data, no GPU, no downloads
python scripts/dry_run_stage2.py    # three families on synthetic data, CPU, about 15 seconds
python run_grid.py --smoke          # the whole pipeline on four synthetic frames, CPU, about a minute
```

### 8.2 The order to run things

`run_grid.py` is the pipeline: eight steps as subprocesses of the project's own scripts, in this
order. It stops before training if the recipe is not the approved one, and it does not fall back
to the CPU quietly.

| # | Step | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `scripts/download_data.py` | the Hugging Face mirrors, the authors' annotation archive | `<stamp>_download/`, the raw trees under `data/raw/` |
| 2 | `scripts/verify_data.py` | the raw trees, the published totals in `src/constants.py` | `<stamp>_verify/verification.json` |
| 3 | `scripts/convert_labels.py` | the raw annotations | `<stamp>_convert/`, the YOLO and COCO label trees, label samples |
| 4 | `scripts/make_manifest.py` | the raw images | `data/manifest.json` (one SHA-256 per image) |
| 5 | Stage 1: `scripts/make_data_card.py`, `scripts/run_baseline.py` | the converted trees, the frozen detector | `<stamp>_datacard/`, `<stamp>_baseline/` (results, strata, figures) |
| 6 | Stage 2: `scripts/train_restoration.py` | LOL pairs, the approved recipe | one `<stamp>_stage2-<family>/` per run: `history.csv`, `results.json`, `summary.md`, `last.pt`, `best.pt`, figures |
| 7 | `scripts/evaluate_stage2.py` | each finished Stage 2 run, `eval15` | `<stamp>_stage2-test/test_table.csv` |
| 8 | Stage 3: `scripts/run_stage3.py` | the converted test split, each Stage 2 checkpoint, the detector | `<stamp>_stage3/` with `stage3_table.md`, `results.csv`, `results_strata.csv`, `per_image.json`, the chunk cache, `baseline_reproduction.csv` |
| 9 | Stage 4: `scripts/run_stats.py` | one Stage 3 run | `<stamp>_stage4/stats.md`, `stats.csv`, `stats.json` |
| 10 | `scripts/make_stage3_grid.py` | the Stage 3 run, optionally a failure-case table | `<stamp>_stage3-grid/figures/` |

Stage 6 is not in the grid: `scripts/run_stage6.py` trains one detector per arm and writes
`<stamp>_stage6/`; `scripts/run_stage6_images.py` then re-measures those trained detectors with
per-image records (`<stamp>_stage6b/per_image.json`), which is what lets Stage 4 pair frames in
Protocol B.

The post-hoc tables read a finished run and write a run directory of their own. None measures
anything and none is a step in `run_grid.py`:

```bash
python scripts/make_capacity_table.py                  # parameters and MACs, no data, no GPU
python scripts/make_mde.py --stats-run outputs/runs/<stamp>_stage4 --power 0.80
python scripts/find_failure_cases.py --stage3-run outputs/runs/<stamp>_stage3 --top 25
python scripts/make_runtime_table.py                   # wall clock and GPU hours per run
python scripts/make_recipe_table.py                    # what each run trained with
python scripts/make_stage3_grid.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv
```

Four more let a reader check a number instead of taking it: `make_per_image_table.py`,
`make_frame_list.py`, `make_claim_index.py` (maps every number a report prints back to the
artifact, row and field it came from) and `make_restoration_pixel_summary.py` (what each arm did
to the pixels).

### 8.3 What each script is for

| Script | What it does |
| --- | --- |
| `scripts/download_data.py` | fetches LOL and ExDark and the authors' annotation archive, resumable |
| `scripts/verify_data.py` | re-derives every box, checks the published totals, the official split and the per-class counts |
| `scripts/convert_labels.py` | ExDark annotations to YOLO and to COCO label space, with checkable samples |
| `scripts/make_manifest.py` | one SHA-256 and byte count per image; `--verify` reports missing, changed and extra files |
| `scripts/make_data_card.py` | per-class counts, brightness histogram, image sizes, box density, lighting |
| `scripts/run_baseline.py` | the frozen detector on the test split for every preprocessing variant, with bootstrap intervals, strata, confusion matrices and a cross-check against Ultralytics |
| `scripts/benchmark_latency.py` | per-image latency and throughput per model and device |
| `scripts/make_lol_split.py` | writes and verifies the 440/45 split with its fingerprint |
| `scripts/dry_run_stage2.py` | proves the forward pass, loss, backward pass, checkpoints and resume on synthetic data, CPU |
| `scripts/train_restoration.py` | trains one family and seed, resumable, with the divergence guard and the parameter-budget check |
| `scripts/evaluate_stage2.py` | scores `eval15` once per trained model |
| `scripts/run_stage3.py` | restores, detects and scores one row per checkpoint; chunked, resumable, with the control rows re-measured in the same run |
| `scripts/run_stats.py` | the paired tests, effect sizes, dataset-level intervals, the transfer coefficient and the refusals |
| `scripts/run_stage6.py` | Protocol B: materialises frames per arm, trains a detector per arm, evaluates once |
| `scripts/run_stage6_images.py` | re-measures Protocol B's trained detectors with per-image records |
| `scripts/validate_external.py` | the two published restorers (Zero-DCE, Retinexformer) at their published weights |
| `scripts/verify_setup.py` | one command that proves the environment and says what to do when it does not |
| `scripts/check_gpu.py` | prints the device and the CUDA/cuDNN versions the run will use |
| `scripts/check_determinism.py` | re-runs a fixed job and compares the outputs |
| `scripts/build_archive.py` | builds the Kaggle dataset archive for the T4 route |

### 8.4 The library

```
run_grid.py            one command that runs the steps in order
configs/               base.yaml, stage1.yaml, stage2.yaml, stage2_strong.yaml,
                       stage2_strong_stable.yaml, stage3.yaml, stage4.yaml, stage6.yaml,
                       lol_split_440_45.json, exdark_excluded_images.json
src/
  config.py            typed, validated config loader; unknown keys are errors
  constants.py         the family list, the ExDark and COCO vocabulary, the official totals
  cli.py               shared plumbing: --config, --override, the run directory
  logging_utils.py     logging and atomic writers
  runtime.py           device selection, seeding, environment metadata
  provenance.py        git commit, dirty flag, config digests, pip freeze
  preflight.py         the gates: approved recipe, working size, free disk, GPU
  data/                download, verify, exclusions, duplicates, exdark_official,
                       exdark_to_yolo, lol_split, datamodule, synthetic
  models/              blocks, the shared U-Net, the PatchGAN discriminator
  vendor/              the two published architectures
  train.py, training.py, losses.py, ema.py, image_metrics.py, diagnostics.py, checkpoint.py
  evaluate.py          the Stage 1 baseline path, the detector loader, the frame unifier
  metrics.py           matching, COCO AP, bootstrap, strata, confusion matrix
  stage3.py            restore, detect, score one row; the chunk cache; the restorer registry
  stats.py             the paired tests, effect sizes, the decision rule, transfer coefficients
  stage6.py            Protocol B: arms, frames, training, evaluation
  stage6_images.py     Protocol B's per-image remeasurement
  quality.py           BRISQUE, pinned to the reference implementation
  external.py          published weights and pinned detector weights, by size and sha256
  runs.py              run classification by completion marker
  datacard.py, manifest.py, benchmark.py, pixel_summary.py, crosscheck.py
scripts/               one command per stage and per artifact
tests/                 the pytest suite, its fixtures and child-process helpers
app/streamlit_app.py   the inspection GUI (section 10)
docs/                  PROJECT.md, CHANGES.md, PAPER_NOTES.md, PAPER_ARTIFACTS.md, figures/
archive/stage1-2026-12-12/   the seven Stage 1 runs of 12 December, frozen, with their own README
outputs/               run directories (git-ignored)
requirements.txt       the pins for Python 3.11
requirements-colab.txt the same pins minus torch and torchvision
```

### 8.5 Configuration

One loader reads a YAML file, follows its `extends` chain, resolves relative paths against the
project root, and validates into typed dataclasses. An unknown key is an error, not a warning.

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

A stage that measures may not change a setting that makes a row comparable: `stage3.yaml` and
`stage6.yaml` inherit the detector, `imgsz`, `conf`, `iou`, `max_det`, the bootstrap and the
strata, and nothing in those files may change them. Any value can be changed for one run with
`--override key=value` (repeatable, later wins), which is recorded in the run's `config.yaml` and
therefore in its config hash.

### 8.6 How a run records its own provenance

Every script that starts a run writes the same six entries before it does anything else: `run.log`,
`config.yaml` (the merged configuration it actually used), `config.source.yaml` (the stage file as
it was on disk), `metadata.json` (command, seed, device, versions, GPU, duration, outcome),
`git.json` (commit, branch, describe, dirty flag, uncommitted file count) and `pip-freeze.txt`.
`metadata.json` carries the SHA-256 of the resolved config as `config_hash`. A run that was not
started from a git checkout writes `{"available": false, "reason": ...}` rather than pretending.

---

## 9. Repository history, and what it means for reproducing the numbers

Remote: `https://github.com/amirmn3m/lowlight-restoration-detection`, branch `main`, MIT licence.
257 commits on `main` when this was written, dated 14 to 17 December 2026.

| Commit | What it is |
| --- | --- |
| `66eb0a5` | the initial commit, 14 December 2026 |
| `0c124b3` | "Frozen Stage 1-4 snapshot: low-light restoration before detection", 14 December |
| `1f3e7cf` | the archived experiment snapshot the paper cites, 16 December 12:17 |
| `3e5112b` | adds `outputs/README.md`, which records where the run directories are kept |
| `e5d67e6` | the commit the later Protocol B remeasurement and its paired analysis logged, 17 December 16:07; it adds `scripts/run_stage6_images.py`, `src/stage6_images.py` and their tests |

Three facts matter for reproducing the paper, and they are easy to get wrong:

1. **The archived runs record a commit that is not in this repository.** Their `git.json` and
   `metadata.json` name `b57cd1c`, and `git cat-file -t b57cd1c` fails here: the tree those runs
   measured was never pushed. The reachable snapshot closest to it is `1f3e7cf`, and the paper
   says exactly that rather than claiming byte identity.
2. **The later Protocol B work was recorded under a different commit.** The remeasurement
   (`20261217-161124_stage6b`) and its statistics (`20261217-164142_stage4`) both logged
   `e5d67e6`, while the grid that produced the scores they re-measure logged `1f3e7cf`. So the
   archived grid and the later analyses were not made from the same tree, and no claim of
   repository-wide byte identity is made for either.
3. **The 12 December archive cannot be attributed to a commit at all.** `archive/stage1-2026-12-12/`
   was unpacked from a zip and its `git.json` reads
   `{"available": false, "reason": "not a git checkout, or git is not installed"}`. `TRUSTED.md`
   therefore withdraws every checkpoint and every PSNR, SSIM, LPIPS and detection number taken
   from it; the dataset checks, the data card, the manifest and the parameter counts are kept.

Authorship: the history contains commits authored as `Instinct Agent <agent@instinct.com>`, as
`Amir Monem` under three addresses, and as `science <science@example.invalid>` (15 commits, all
dated 15 December, from a review branch). The commits that carry the measurements the paper uses,
`1f3e7cf`, `3e5112b` and `e5d67e6`, are authored and committed as
`Amir Monem <149573537+amirmn3m@users.noreply.github.com>`.

`outputs/` is git-ignored on purpose: a results file left in the tree would be a number nobody
can re-derive from the code beside it. The 21 run directories of 16 and 17 December are kept
outside git, and `outputs/README.md` says where.

---

## 10. The Streamlit app

`app/streamlit_app.py` is an inspection and viewing tool. It trains nothing, evaluates nothing
and writes nothing; every number in the thesis comes from the stage scripts, not from the app.

**Run it**, from the project root, with the project virtual environment active:

```bash
streamlit run app/streamlit_app.py
```

Nothing extra is installed for it: `streamlit==1.66.1` is pinned in `requirements.txt`, and the
app imports only `streamlit`, `torch`, `ultralytics`, `numpy`, `pandas`, `Pillow` and the
project's own `src` modules.
It reads:

| What it reads | Where from |
| --- | --- |
| the configuration | the `Config file` box in the sidebar (default `configs/stage1.yaml`) and an optional data-root override |
| images and labels | `<data_root>/processed/exdark_yolo/{images,labels}/<split>` and the LOL pairs under `<data_root>/raw/lol/lol_dataset/` |
| the data card | the newest run directory holding `exdark/data_card_per_class.csv` |
| the baseline table | the newest run holding a `results.csv` with `map50` and `map50_95` columns |
| the restorers | the newest `<stamp>_stage2-<family>` run directory per family, loading its `last.pt` and its own `config.yaml` |
| the per-image records | the newest run directory holding `per_image.json`, and the `chunk_*.npz` files behind it |
| the detector | the primary model named in `configs/stage1.yaml` (`yolo26s.pt`), resolved by the pipeline's own loader |

**The four pages.**

1. **Dataset browser** - one ExDark image with its boxes and its brightness, or one LOL pair with
   the dark frame beside its reference and the project's own PSNR between them.
2. **Compare arms** - one ExDark test frame, restored by the newest AE, VAE and GAN checkpoint,
   with the detector's boxes drawn on the raw frame and on each restored frame, side by side in
   one row. It also reports, per arm, whether the frame was improved, unchanged or degraded
   against the raw frame, and which objects were gained or lost with their confidences.
3. **Upload a picture** - the same comparison for any picture from the laptop, for a live demo.
4. **Stats** - the data card tables and figures, and the latest baseline results.

Both comparison pages also carry the shares of improved, unchanged and degraded frames per arm
over the evaluated test set. Those shares are counted on the detections at or above the same
confidence the boxes are drawn at, so the percentages on screen and the pictures beside them
describe one comparison; the caption names the run, the frame count and both confidences.

**How the app's verdict is computed, and why it agrees with the paper.** Matching is class-aware,
greedy, highest confidence first, at IoU 0.5: between the raw frame's detections and each arm's
detections on a single picture, and through `src.metrics.match_predictions` - the mAP's own
matcher - when it recounts a whole run. A frame is improved when the arm matched more annotated
objects than the raw frame did, degraded when it matched fewer, unchanged when it matched the same
number; each arm is judged on its own, so the three can disagree. The dataset-level shares name
the run they were read from, the frame count, and the threshold.

**The report button.** Both comparison pages end with *Explain this result*: a button that
builds a short report out of the numbers already on the page - what the detector found in the
picture in ordinary words, what each restorer found, which objects were gained or lost, whether
this frame's outcome is the one that arm produced on most frames, and one closing sentence that a
single picture is an example rather than evidence. Nothing is fetched and nothing is measured:
every sentence is assembled from the panels and the shares, so the report cannot say more than
the screen. It is offered in English and in Arabic (English is the default), and it downloads as
`<image>_report.txt`. The prose lives in `build_report`; if a number is not on the page, the
report does not mention it.

**The look.** `.streamlit/config.toml` sets one palette for the whole app - a teal accent on
near-black text, a grey sidebar, and three chart colours for the three states - and the pages
share one heading hierarchy (page title, then sections), equal image widths in the comparison
row, and the same table styling. It changes no number, threshold or comparison; it is there so a
demo reads as deliberate rather than as default Streamlit.

**What to keep in mind when using it.** The detector always runs at the protocol's floor
(0.001, what mAP integrates), but a box has to reach the confidence shown in the slider to be
drawn and to enter the verdict, or a demo is a wall of 0.00 boxes; the caption states both
numbers. The dataset-level shares come from the newest run with per-image records, which may be
the Protocol A Stage 3 run or the Protocol B remeasurement, so the page names the run it read.
The pages need a finished Stage 2 run per family and the converted dataset; when one is missing
the page says which and prints the command that would produce it instead of failing.

### The demo set

`demo/README.md` explains the demo folder, and `scripts/make_demo_set.py` builds it from a
finished Stage 3 run: it reads `<stamp>_failure_cases/failure_cases_all.csv`, picks the frames
where restoration cost the most, where it gained objects back, and where it changed nothing, one
frame per arm per category, copies them into `demo/images/` and writes `demo/demo_set.json` with
the reason each frame is in the set and what every arm did on it. Every count in that file is
copied from the run's table, not written by hand.

```bash
python scripts/find_failure_cases.py --stage3-run outputs/runs/<stamp>_stage3
python scripts/make_demo_set.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv
```

The images are not committed. ExDark permits scholarly publication of results, not
redistribution of its photographs, so `demo/images/` is git-ignored and the folder is built on
the machine that holds the dataset; the JSON is the record that travels with the code.

---

## 11. What this work cannot claim

Stated here rather than discovered by a reviewer.

- **One training seed per family, and per trained detector arm.** The headline carries one point
  per training run and claims no significance test; with one seed it is a mean of one. The
  between-seed condition of the project's own decision rule cannot be evaluated, so no row is
  "supported" in the project's sense. Any family-level statement ("the AE as a family loses X")
  is not available from these data.
- **The detector is frozen in Protocol A, and that is a design choice with a cost.** The design
  cannot estimate detector-training variance at all. Every claim is conditional on this
  checkpoint.
- **The domain gap is measured nowhere.** The restorers are trained on 440 LOL pairs - one
  capture pipeline, one sensor, 600x400 - and applied to 2,557 ExDark frames from a different
  source with different noise and compression and no reference. The size of that shift is not
  measured; the failure-case table locates the damage without attributing it.
- **Full-reference quality and detection are measured on different datasets.** LOL has aligned
  targets and no boxes for this analysis; ExDark has boxes and no normal-light references. The
  three-family ranking cannot show that an individual image with better quality is easier to
  detect.
- **The classical baselines are two operators at one setting each.** "Classical enhancement does
  not help" is the weakest sentence available until they are swept; the measured deltas
  (-0.9 and -2.2 points) are of the same order as the between-seed spread a differently
  initialised restorer is reported to introduce, so this design cannot resolve them either way.
- **BRISQUE scores luma only**, so a restorer's colour cast does not enter the primary quality
  axis; that matters most for the two published arms, which shift colour while brightening.
- **The alpha values are chosen, not sampled**, so the blend table reports rows through fixed
  points and no dose response is estimated.
- **The frame-size convention is this project's own** (downscale only at the detector's `imgsz`),
  so absolute numbers are protocol-specific and not comparable with papers that evaluate at
  640x480 or fine-tune in the enhanced domain.
- **`yolo11s` has no row.** No number from a reference-detector row exists.
- **The published external restorers were not run for the paper.** `validate_external.py` and the
  `--external zero_dce retinexformer` path exist and were validated, but the paper reports no
  external-arm numbers, and Zero-DCE's weights are CC BY-NC 4.0, so they may not travel with a
  commercial redistribution.
- **The cross-check does not validate the labels.** Both halves score the same ground truth and
  agree by construction; on a deliberately corrupted ground truth the difference stayed at 0.0
  while mAP@0.5 moved by up to 0.083. The labels are validated by re-deriving all 23,710 boxes
  from the authors' files and by the outside comparison with the mirror's COCO copy.
- **Licences.** LOL's mirror declares no licence, so no LOL image is redistributed and the one
  figure that carried LOL pixels was removed. ExDark's terms permit scholarly publication of
  results. Ultralytics' detectors are AGPL-3.0, which covers the publication of measurements.
  Third-party photographs in any figure need their own reproduction permission.

---

## 12. The prompt

Paste this into a fresh session, with the repository cloned and the environment built, to put an
assistant to work on the project without it having to rediscover any of the above.

```
You are working on a master's thesis project: a controlled comparison of three low-light
restoration objectives (autoencoder, VAE, GAN) as a step before object detection. The repository
is the one this prompt came with; read PROMPT.md first, then docs/PROJECT.md and
docs/PAPER_NOTES.md. The paper is being prepared for Scientific Reports.

The research question: does restoring a low-light frame improve what a detector finds in it?
The design holds the generator capacity, the data pipeline, the training budget, the detector,
the test frames, the scoring code and the frame geometry fixed, so the only difference between
the three arms is the training objective. The headline result is that the GAN had the best
held-out image quality and the worst detection under both protocols.

Non-negotiable rules of this project:
1. Every number comes from a run of this code. A number that no artifact supports is left out,
   never approximated. outputs/ is git-ignored; a results file in the tree is a bug.
2. Do not compare rows measured at different working sizes or on different frame sets. The code
   refuses (require_same_geometry, require_same_frames); do not work around it.
3. The unit of analysis for a headline claim is the training run, not the image. With one seed
   per family no significance test is claimed; per-image tests are descriptive and labelled so.
4. Mixed precision stays off in restoration training, and the approved recipe
   (configs/stage2_strong_stable.yaml) is fingerprinted and checked before the grid starts.
5. Every fix ships with the test that would have caught it, and the suite runs before a push.
6. Write in English, plainly, with the technical detail a specialist needs. No marketing tone.

What exists: the data path with its verification and duplicate scan; the three restoration
families; the frozen-detector protocol and its statistics; Protocol B with a detector trained per
domain; the per-image remeasurement that lets Stage 4 pair frames in Protocol B; the post-hoc
paper tables (capacity, minimum detectable effect, failure cases, compute, recipe); the claim
index; the pytest suite; and the Streamlit inspection app.

What is open: repeated training seeds for a between-seed estimate; external published restorers;
an alpha dose response; the between-seed transfer coefficient; and the paper's remaining author
and rights declarations.

Before you change anything, run `python -m pytest -q` and `python run_grid.py --smoke`. When you
report, give the commit, the run directory each number came from, and anything you could not
verify.
```
