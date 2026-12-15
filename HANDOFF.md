# Handoff

Written 2026-12-13 by the build agent, and updated 2026-12-14 for the repository. If you are
reading this, you have a clone of
`https://github.com/amirmn3m/lowlight-restoration-detection` and nothing else: no `/tmp`, no
earlier transcript, no scratch reference downloads. Everything you need to continue is in the
tree; the Drive items in section 2 are an archive of results, not an input.

## 1. What this tree is

`lowlight-restoration-detection` - Amir's MSc project. Three restoration families (AE, VAE,
GAN) on one shared U-Net backbone (3 down / 3 up, channels 32-64-128, spatial attention,
capacity matched within 5 percent), trained on LOL pairs, measured by PSNR / SSIM / LPIPS, and
then used as a preprocessor in front of a frozen YOLO detector on ExDark to ask whether
restoration helps detection.

Pipeline: Stage 1 baselines (none / gamma / CLAHE) -> Stage 2 restoration training -> Stage 3
detector on restored frames -> Stage 4 paired statistics.

State of the tree: green. `python -m pytest -q` in a full environment gives **617 passed,
2 deselected** (2026-12-15). The number moves as tests are added - it was 567 on the frozen tree of
2026-12-14, 581 before the paper-artifact scripts landed the same day - so run the suite rather
than trusting a count written down here. The
2026-12-13 figure of 491 passed / 5 skipped / 2 deselected came from a machine without
`ultralytics` or `pycocotools`, where five tests skip instead of running; the two deselected are
the `slow` tests, which load a real frozen detector. Before that pass it was 416/5/2; the 41 new
tests are the external adapters and the sweep in section 8.

`python scripts/build_archive.py` still exists and still refuses to finish on a zip that does not
hold the tree byte for byte (the archive gate: every file present, nothing extra, every module
importing from the unpacked archive in an empty directory). Nothing is delivered through it any
more - the project travels as the repository - but a Kaggle session can use its output as its
dataset (README section 14). It writes `lowlight-restoration-detection.zip` beside the repository;
the `/tmp/merge` path in the old text was the build agent's own scratch directory.

## 1b. What the evening pass of 2026-12-13 added

Items 1, 2 and 3 of section 6's order are done. Read this before touching the adapters.

* **`src/external.py`** - the Zero-DCE and Retinexformer adapters, the pinned checkpoint
  metadata (URL at a commit/revision, byte size, sha256, parameter count, licence) and
  `fetch_weights`, which verifies size and sha256 before anything runs. Interface is the
  in-house one: `forward([B,3,H,W]) -> .restored`.
* **`src/vendor/`** - `zero_dce_model.py` and `retinexformer_arch.py`, byte-identical to
  upstream (sha256 pinned in `tests/test_external.py`). Do not edit them: an edited vendored
  file is not a reference implementation.
* **The four validations**, offline in `tests/test_external.py` (seeded weights) and against
  the published weights in `scripts/validate_external.py`. Both arms pass; the equality
  difference measured 0.0 with the real weights, and the mutation evidence that the tests
  bite is 0.094 (the four-step Zero-DCE image instead of the eight-step one) and 33 levels of
  255 (a BGR/RGB swap at the boundary).
* **`RestorerTransform` refuses to tile a `GLOBAL_CONTEXT` restorer.** Retinexformer attends
  over the whole frame, so a tile is a different problem, not a cheaper one. Zero-DCE tiles
  like the in-house backbones (measured: 0 levels between tiled and single pass at
  TILE_CORE 64 / MARGIN 32).
* **The section 8 sweep is done** and its findings are in `DEFECTS.md` D19: four real
  defects fixed with a test each (the `.png`-only LOL listing in preflight, the assumed pair
  counts in preflight, the notebook's `rglob("*.jpg")` frame count, the notebook's hard-coded
  2,563), plus one new test that the config's ExDark totals and `src/constants.py` agree.
* **Licences corrected against the sources.** Zero-DCE is CC BY-NC 4.0 for the code *and*
  the weights, not MIT; Retinexformer's code is MIT and its checkpoint repository declares no
  licence. Both are in the module docstring, the README and D19.
* `einops` is pinned in both requirements files; `src.external` and
  `scripts/validate_external.py` are in the archive gate's required lists.

* **D20: the stale-module defect, found by the Colab CPU proof.** The unpack replaces the
  tree under a live kernel, so a module imported from the previous tree keeps running.
  `colab_helpers.invalidate_project_modules` drops every project module (by name and by
  location) and the project's `__pycache__`; the unpack cell calls it, the install cell
  calls `assert_loaded_from_project` on `src.preflight`, `src.stage3`, `src.external` and
  `src.data.download` and prints each file with a content hash. The test builds the defect
  in a subprocess and fails when the drop is disabled. Two Stage 1 notebooks carry the same
  hazard for the helper module only; the remedy is in D20 and was not applied.

* **The alpha dose response (D21) is built.** `--blend` on `scripts/run_stage3.py` measures
  one row per value of `stage3.blend_alphas` (0.25/0.5/0.75/1.0), with the alpha in the
  cache fingerprint, the row directory and the row name; `blend_changed_frames` is the
  effective n; the table gets its own "Alpha dose response" section and says the curve is
  not a slope. No row has been produced yet: it needs a checkpoint and the detector.

* **The statistics rebuild is half done (D22).** Effective n beside every paired row
  (`used` column, `effective_n`/`dropped_zeros`/`dropped_non_finite`), Holm coverage printed
  per table (`holm_tests`), the interval's estimand named, the between-seed condition
  compared against the SD instead of the variance, and two refusals (non-finite values,
  zero variance) that print "-" rather than a number.
* **The dataset-level interval (D23) is built.** `dataset_level_difference` resamples
  images, recomputes mAP on both arms of the same resample, and reports the interval for the
  change in the dataset's mAP - the estimand the headline claims - in its own report section,
  labelled against the per-image interval. `--no-dataset-level` skips it.
* **The quality axis (D24) is pinned and tested.** `src/quality.py`: the reference
  implementation (`opencv-contrib-python` pinned in both requirements files), the two model
  files downloaded at run time and verified by sha256, an exact known-value test
  (24.360801696777344 on the fixture, 44.29161071777344 at half brightness), a luma-only
  conversion test, and a `piq` ordering cross-check (rho = 1.0 on four frames). The Colab
  installer now installs the contrib headless wheel, because the plain one has no
  `cv2.quality`.
* **The quality axis is wired in, at image level (D25).** `src.evaluate._predict_records`
  takes an optional `observer` (default `None`, so Stage 1 and every baseline row are
  unchanged) called as `observer(image_id, raw, restored)`; `src.stage3.QualityObserver`
  writes `quality.json` beside each row's chunks, keyed by image id, and the row carries
  `quality_axis` / `quality_images` / `quality_failures` / `quality_file`.
  `src.stats.image_level_transfer` regresses the per-image change in AP on the per-image
  change in BRISQUE, **paired by image id**, raising when the quality file holds ids the
  records do not (it describes another run's frames) and refusing with a named count when ids
  are missing. `scripts/run_stats.py` prints it in its own section, and prints "Not computed"
  when no row carried a quality file. `cache_fingerprint` now carries `quality_axis`, and a
  chunk is not reused while an observer is present, because a cache hit skips the frames the
  axis needs. Both were free: no real amp-off row exists yet.

* **The secondary axis and the sign check (D26).** `QualityObserver` records
  `change[image id] = LPIPS(raw, restored)` in `quality.json` under `change` (axis
  `lpips-delta`), kept apart from the BRISQUE scores because it is a distance, not a quality
  reading. `image_level_transfer` gained `x_of` and `axis`, so both axes pair images through
  the same code and the axis name travels with the slope. `two_axis_sign_check` returns
  `agree` as `True`/`False`/`None`, where `None` (one slope missing) is not agreement. The
  report prints one paragraph per comparison, with the same opening sentence in all three
  branches.

* **The row records the working size and the network's input, which are not the same number
  (D27).** The detector letterboxes every frame to a square `imgsz` with `scaleup` on
  (`rect=False` in 8.4.233), so the network sees 640x640 whatever the working size is. Every row
  carries `working_size` and `network_input_imgsz`, and the report prints both. The working-size
  clamp is now 640 for that reason: below `imgsz` the detector would upscale the frame straight
  back. The preflight data line also counts instance areas in COCO's buckets **and** our own
  strata bins, so the published 570/2,529/4,018 can be checked on the first run with data.
* **One working size from the split's own dimension histogram (D27).** `src.preflight`
  reports a `(w, h)` histogram in the data line and recommends a size by a documented rule
  (modal long side, rounded up to a multiple of 32, clamped to `[640, 2048]`); the data gate
  fails when `stage3.working_size` is 0, disagrees with the recommendation, or exceeds 2048.
  2048 is the clamp because 2048^2 = `stage3.max_restore_pixels`, so no frame can land above
  the restore budget and Retinexformer's no-tiling design is safe by arithmetic. Every row
  records `working_size`, `frames_downscaled`, `frames_kept_at_size`, `largest_source_area_px`.
* **One working size, and the baselines are re-measured with it (D27).** Amir's answer to
  the above-budget question was "downscale, never crop", twice. `stage3.working_size: 640` is
  the detector's own `imgsz`; `src.evaluate.unify_frame` downscales the long side to it with
  `INTER_AREA`, never crops, never upscales, and `_predict_records` scales that image's
  ground-truth boxes by the same factor. Both cache fingerprints carry the size, every row
  records `working_size` / `frames_downscaled` / `largest_source_area_px`, and the Stage 4
  report opens with a Frame geometry paragraph. **The baseline rows must be re-measured at 640
  (`--baseline-only`); `require_same_geometry` stops the statistics until they are**, because
  a restored row at 640 against a baseline at native size is a geometry comparison too.
* **The external arms are wired (D28).** `--external zero_dce retinexformer` measures the
  published checkpoints through the same loop, with `published: true`, the licence verbatim on
  every row, and amp forced off. The 640 working size is also what removes the above-budget
  problem for Retinexformer, which refuses tiling: no frame is large any more.

**Not started:** the amp-off grid that produces the rows, which needs Amir at the machine. The
baseline re-measurement at 640 is what Stage 3 does on every run now (`--baseline-only` measures
it without the restoration rows), and the docs reconciliation is item 7 of section 6, done
2026-12-14. Section 6 still holds the detail.
Main has also asked for amp off for the external arms in that wiring, and for the
above-budget frame path to be recorded in the row and printed by the report generator.

**Read `docs/PAPER_NOTES.md` first if you are writing, not coding.** It carries the protocol
against the published conventions, the limitations in prose, and how to read each number. This
file is the engineering handoff; that one is the thesis handoff.

## 2. Where things live

The code is a git repository: `https://github.com/amirmn3m/lowlight-restoration-detection`
(public, so a clone needs no credential). A clone is the only entry point; every script runs from
the working tree and resolves its paths relative to the project root, so nothing names a Drive
file.

| Item | Where | Notes |
| --- | --- | --- |
| The code | the repository, branch `main` | The frozen Stage 1-4 snapshot is the second commit (`3d83cdf`, 136 files), tagged `frozen-stage1-2026-12-14`; the first commit (`b5df650`) holds one file, a one-line README, and the tag's name is historical (the snapshot covers Stages 1 to 4). Every run writes its own `git.json` (commit, branch, dirty) through `src/provenance.py`. |
| Continue notebook | `notebooks/colab_continue.ipynb` in the repository | The canonical one. The standalone copy of this notebook in Amir's Drive is a superseded snapshot: it still unpacks a zip by file id, it will not be updated, and nobody should run it. Clone the repository and open the file inside it. |
| The datasets | downloaded by `scripts/download_data.py` from the Hugging Face mirrors | Never committed: 1.9 GB and research-only terms. |
| Prepared data cache | Amir's Drive, a tar recognised by its contents (`colab_helpers.find_data_cache`) | A convenience for Colab sessions, not a source of code. |
| Results folders | Amir's own Drive, the folder the notebook is configured with (`DRIVE_RESULTS_DIR`, section 2 of either notebook) | Named once in the configuration cell and read from the environment by every other cell, so there is no search and no default: a session that has not been given it stops and names the cell. No folder id and no folder name is committed. |
| Stage 3 and Stage 4 runs | inside those results folders | Each run directory is self-describing: `per_image.json`, `baseline_reproduction.json`, `stats.csv/json/md`. |
| Stage 1 results archive | `archive/stage1-2026-12-12/` in the repository | A frozen copy of the seven Stage 1 runs of 12 December 2026, with its own README as the provenance. A record, not an input: no script resolves a path into it, and the Drive folder above is still the original. |

Drive file ids are deliberately absent from this document. An id changes every time the file
behind it is edited, which is what broke the paths in the first place: the notebooks now take the
results folder from one setting the user fills in, and the code comes from a commit.

## 3. Rules this project runs on

- Amir does not want to touch the code. Everything has to run as delivered. He reruns the
  notebook from cell 1.
- Every fix is a commit pushed to `main`, and the evidence it landed is the commit sha the push
  printed. There is no zip and no Drive id to re-upload: the repository is the delivery, and a
  commit cannot be replaced by an incomplete one without leaving the old one in the history.
  A change is verified by the suite and, when it produces a number, by the run directory that
  records its own commit through `src/provenance.py`.
- One writer, one branch. A change is a new commit on `main`, never a force-push over one.
- Nothing user-facing until it is verified with no errors left.
- Deletions: list first, then delete only the listed items, to trash (not permanent). Never
  delete anything unclear.
- A completion is per run type: `results.json` for Stage 2 training, `test_results.json` for
  the eval15 pass, `stage3.json` for Stage 3, the grid figure for the grid, `stats.json` for
  Stage 4. An interrupted run is never a result, whatever its checkpoints say.
- Amp is off in every training config. The SSIM term runs fp32 with autocast disabled.

## 4. What the audit pass just fixed (D18 in DEFECTS.md)

Thirteen items, each with the test that fails on the old code. Read `DEFECTS.md` Part 1 D18 for
the full list and the gates. In one line each:

1. The Stage 3 chunk cache is keyed on a sha256 of the weights and a sha256 of the labels, not
   on family/seed/epoch. Two different models cannot share a cache; a moved label box discards
   it. `cache_fingerprint(..., gt_sha256=...)` raises if either hash is missing.
2. Stage 4's `ap95` column: the code was already correct (`per_image_ap` raises if `ap95` is
   asked with one threshold). The artifact on Drive predates the fix.
3. `make_lol_split.py --check` recomputes the split from the stems and the seed and compares
   the assignment (`src/data/lol_split.py::check_split_document`), not the union of names.
4. A resume refuses a checkpoint from another recipe or seed, and the training cell selects a
   finished run by recipe (`src/config.py::recipe_fingerprint`, stored in every checkpoint and
   every `results.json`).
5. The recipe gate compares that one fingerprint against `APPROVED_RECIPE_FINGERPRINT` in
   `src/preflight.py`, so a changed contrast, patch size, learning rate or epoch count fails.
6. A family with one seed reports the between-seed condition as **not evaluable**, never as
   supported (`decide()` in `src/stats.py`).
7. A baseline reproduction needs at least `MIN_COMPARED_VALUES` (12) non-NaN cells on both
   sides before it may pass; an all-NaN stored row is not a reproduction.
8. An interrupted run is not `budget_completed`: the default is False, and a truncated
   `results.json` counts as absent.
9. Run classification requires a JSON marker to parse into a non-empty object.
10. The epoch line prints the skip counter over `batches`, the key the history row stores
    (`src/train.py::format_epoch_line`).
11. The clone cell (`clone_or_update` in `notebooks/colab_helpers.py`) clones the repository
    on the first run and resets to the commit after that, prints the commit, and writes
    `outputs/archive_source.json` (the name is historical), which the copy cell carries to
    Drive. It adopts a tree left by the zip era instead of deleting it, so `data/` survives.
12. The register in the notebook is behavioural: it loads the config, runs
    `tests/test_image_metrics.py -k autocast`, calls `format_epoch_line`, and runs the gate
    tests. It no longer greps the source.
13. `scipy` pinned in both requirements files; the eval15 disjointness guard raises instead of
    warning; the metric cross-check fails above the configured tolerance in **both** places -
    `src/stage3.py::_metric_cross_check` for a restored row and `src/evaluate.py::_cross_check`
    for a baseline row, which used to warn up to 0.10 mAP on the reference arm every delta is
    measured against. The end-to-end half of `_cross_check` keeps a wider limit
    (`END_TO_END_TOLERANCE = 0.10`) because it runs Ultralytics' own loader and validator, and
    that is stated where the constant is; the results-folder marker described in section 2.

Also added this pass: `tests/test_stage3.py::test_the_restore_path_hands_the_model_rgb_and_returns_bgr`
pins the channel convention at the boundary. The training path and the Stage 3 restore path
both hand the model **RGB, float32, [0, 1], CHW**; the restored frame goes back to **BGR uint8**
for the detector. Verified by reading both paths and now by a test, because a swap there
changes every detection number without raising.

## 5. The preflight 4a defect and the data gate (this is the live one)

**Symptom.** Preflight 4a failed with `ExDark images 6195, expected 7363` on a tree the
download script had already verified.

**Cause.** The gate counted with a case-sensitive `rglob("*.jpg")`. The Hugging Face mirror the
download uses (`fuhao7i/ExDark`, `configs/stage1.yaml: hf_repo`, `images_subdir:
JPEGImages/IMGS`) mixes extensions: in a 163-entry sample, 158 lowercase `.jpg`, 3 `.png`, 1
uppercase `.JPG`. A count keyed on one spelling of one extension is not a count of what the
loader reads. Note the arithmetic is **not** settled by that sample: three percent would be
about 200 files, not 1,168, so the breakdown below is what explains the gap, and if the total
is still not 7,363 the download is genuinely short - which is a different, more serious defect
and the expectation must not move.

**The fix, as written in `src/preflight.py::data_check`.** It reports three facts separately,
because one number hides the others:

1. Total image count under the ExDark root, using the downloader's own
   `src.data.download.count_images` (case-insensitive, every extension in `IMAGE_EXTENSIONS`),
   compared against `data.exdark.expected.images` read from the config. One number, one source,
   shared with the downloader, so the two cannot disagree again.
2. The extension breakdown on the same line (`.jpg`, `.JPG`, `.png`, ...), so the gap is
   explained in the output instead of inferred.
3. Every counted file opened through PIL and `verify()`d (`undecodable_images`), failing with
   the filenames if any will not open. `verify()` checks integrity without decoding pixels,
   which is fast enough to run over the whole tree every session.

The count now also fails when the tree has **more** images than ExDark has, not only fewer.
Tests: `tests/test_preflight.py::test_a_correct_tree_with_uppercase_extensions_passes_the_data_gate`
(7,000 `.JPG` plus 363 `.jpg` must pass and report 7363) and
`::test_a_short_tree_still_fails_the_data_gate` (6,195 must fail, naming both counts). The
fixture writes real PNG bytes, because a file that exists and will not decode is exactly what
the gate is for.

**First thing to do on a real tree:** run the notebook's cell 4a and read the breakdown. If the
total is 7,363, the defect is closed. If it is not, stop and report a short download.

## 6. What is still wrong, and the order to fix it in

**The science audit's findings outrank everything else.** The headline restoration number cannot
appear in the paper in any form; the transfer coefficient and Spearman are invalid at three
points (measured coverage 69 percent for a nominal 95 percent interval; Spearman returning p=0
at n=3, which is impossible); one seed supports no inferential claim; the between-seed condition
was dimensionally wrong (compare against the between-seed **standard deviation**, not its
variance - item 6 above only made it honest about being unevaluable, it did not change the
statistic); and the paired interval is an interval for a different estimand than the headline
number.

Order of work. Items 1-3 and 7 are done, and items 4-6 are built and tested but have produced no
row yet. Section 1b carries the evidence for each, by D-number; what is left of this list is not
code, it is the grid run that needs a checkpoint and the detector at the machine.

1. ~~**Zero-DCE adapter**~~ **DONE.** Weights: `Epoch99.pth`, 320,017 B, committed in the
   official repo `Li-Chongyi/Zero-DCE` at `Zero-DCE_code/snapshots/Epoch99.pth`, downloaded at
   run time - **never vendored**: the licence is Attribution-NonCommercial 4.0, academic
   research only, and that has to be stated in the docs and in the paper. The network is one
   ~120-line PyTorch file (`model.py`, class `enhance_net_nopool`): seven 3x3 convs, 32-channel
   trunk, 24-channel curve head, three iterations of a quadratic curve in 0-1 RGB, then clamp.
   Input RGB float [0, 1], any size. Vendoring the class with attribution is allowed; the
   weights are not.
2. ~~**Retinexformer adapter.**~~ **DONE.** Weights: HuggingFace `CaiYuanhao/Retinexformer`, ungated, 73 MB
   total, per-dataset checkpoints; use `LOL_v1.pth` because it matches our training data. The
   code is MIT; the checkpoint repository declares no licence of its own (section 1b, D19).
   Arch file `basicsr/models/archs/RetinexFormer_arch.py` needs only `torch` and
   `einops` (pin einops in both requirements files). Input RGB float [0, 1], padded to a
   multiple of 4 and cropped back - reproduce their pad/crop exactly or the edges shift.
   `SIZE_MULTIPLE` in `src/stage3.py` is 8, which satisfies it.
3. ~~**The four validations, before any Stage 3 row**~~ **DONE**, offline and against the
   published weights (`scripts/validate_external.py`). The rule stands for any adapter added
   later. Original text:
   (a) a frame-level equality test against the method's own reference implementation on a fixed
   frame shipped in the test fixtures; (b) range and shape assertions that raise; (c)
   determinism (two passes bit-identical on CPU); (d) a non-multiple-of-8 size and a size above
   the tiling core, to prove pad/crop and tiling agree. If a method's reference cannot be run,
   the adapter does not ship. A row from an unvalidated adapter is the exact failure mode this
   whole day was about.
   The adapter interface is already fixed by the code: a `torch.nn.Module` whose `forward`
   takes `[B, 3, H, W]` and returns an object with `.restored`, so `RestorerTransform`,
   the cache, the tiling and the scoring all work unchanged. `RestorationCheckpoint` takes
   `family`, `seed`, `run_dir`, `which`, `epoch`, `weights`, `parameters`, `weights_sha256`.
4. ~~**Alpha-blend dose response.**~~ **BUILT (D21).** `--blend` on `scripts/run_stage3.py`
   measures one row per value of `stage3.blend_alphas` (0.25/0.5/0.75/1.0), with the alpha in
   the cache fingerprint, the row directory and the row name. In the restore path: detector on
   `alpha * restored + (1 - alpha) * raw`. Turns a binary collapse into a curve and separates
   "this restorer's output is wrong" from "any change to the frame hurts". No row produced yet.
5. ~~**Statistics rebuild**, all of it:~~ **BUILT (D22-D26).** The bullets below are the spec
   that was implemented; section 1b says which D-number carries which part.
   - Transfer coefficient and Spearman at the **image** level, not family-by-seed. n = 2,557,
     not 3. x primary is **BRISQUE on the restored frame minus BRISQUE on the raw frame**
     (settled by the user): a no-reference score is the only honest quality measure for a frame
     whose reference we do not have, and BRISQUE is the one a reviewer accepts without argument.
     x secondary is **LPIPS between raw and restored, labelled as amount of change, not
     quality**, because that is what it measures. Report both; if they disagree about the sign
     of the slope, that disagreement is itself a finding and gets a paragraph. Pin the BRISQUE
     implementation and its version and add a test against a known value - a different
     implementation of the same index is a different number.
   - A dataset-level interval for the headline drop, labelled as such, and the per-image
     interval labelled as being for the per-image estimand.
   - The effective n beside every paired row (the images that actually changed; the signed-rank
     test drops the zeros).
   - Holm applied across everything the paper reports, or an explicit statement that each of the
     four tables is corrected separately and why.
   - The between-seed condition compared against the between-seed **standard deviation**.
   - Refuse a row where a per-image value is NaN instead of producing a finite interval around a
     NaN mean.
6. ~~**Stage 3 wiring**~~ **BUILT (D28 and D21).** `--external zero_dce retinexformer` measures
the published checkpoints through the same loop, with `published: true`, the licence verbatim on
every row and amp forced off, so an external arm is a row like any other; the alpha arms are rows
for the same reason. No row from an external adapter has been produced yet.
7. **Docs reconciliation.** **DONE 2026-12-14.** `TRUSTED.md` withdraws every restoration number,
   and `DEFECTS.md` Part 2C marks each figure it quotes as withdrawn while keeping the qualitative
   reading (the collapse is a property of the checkpoint that was measured) as provisional until
   the amp-off re-run. `README.md` and the config docstring state that the SSIM term is added
   unconditionally for every family, so the GAN objective is
   `L1 + (1 - SSIM) + perceptual + adversarial`; that the GAN arm has a critic and an ImageNet
   perceptual loss, so "capacity matched" is true of generator parameters only; and that the
   classical baselines are two operators at one setting each, so "classical enhancement does not
   help" is the weakest available sentence until they are swept.

**What is actually not started:** the amp-off grid that produces the rows, which needs Amir at the
machine. The adapter and alpha-blend code is written and tested, but no run has produced a row
from either - they need a checkpoint and the detector. The baseline re-measurement at 640 is not
outstanding either: Stage 3 re-measures its own `none` / `gamma` / `clahe` rows at `stage3.
working_size` on every run and writes them to `baseline_reproduction.csv`, comparing them with a
Stage 1 run only when one exists. The tree is clean on purpose so a successor starts green.

## 7. Colab facts a successor needs

- The data tree lives in the runtime's `/content` and dies with the session. A fresh runtime
  re-downloads, measured at about 420 s.
- The prepared data tar in the Drive (`lowlight-data.tar`) is **not** the fast path: reading it
  through the mounted Drive grew disk from 0.08 GB to 0.74 GB in 13 minutes (about 0.85 MB/s)
  and then stalled with the cell still running and no error (D17). Download first; the tar runs
  only as a capped (20 minute) fallback.
- Colab's free tier refuses a GPU after heavy use: "You cannot currently connect to a GPU due to
  usage limits in Colab". Nothing has trained on the current build.
- The Stage 1 per-image baseline records were never on Drive; `scripts/run_stage3.py
  --baseline-only` regenerates them (about 21 minutes on a T4) and the copy cell then puts
  `outputs/cache` on Drive.
- The Stage 4 report on Drive cannot be regenerated without the per-image chunk files behind
  `20261213-144346_stage3`: they lived in the Colab session. Do not try; make the report
  generator refuse an `ap95` column whose source rows cannot be identified and record which code
  version produced each table (that is the user's decision, already given).

## 8. Sweep owed - DONE on 2026-12-13, findings in DEFECTS.md D19

Four defects were genuinely wrong and are fixed with a test each; the rest are reported with
the reason they are not defects. The original list, kept for the next sweep:

The same class of bug as preflight 4a - counting, globbing or filtering by suffix, and any
expected total that also exists in a config - was to be swept and reported, not silently fixed.
Candidates, with nothing changed in this pass except `src/preflight.py`:

- `scripts/make_lol_split.py::_list_images` - check whether it is case-insensitive.
- `src/data/download.py::count_annotation_files` - the annotation side of the same question.
- `src/data/verify.py` - whether its counts match `count_images`.
- `src/evaluate.py` - how it lists and reads frames.
- The notebook's data cell (section 4) - any suffix filter or hard-coded total.

Run `rg -n 'glob\(|rglob\(|\.suffix|\.endswith\(' src scripts notebooks/colab_helpers.py` and
check each hit against `src/constants.py::IMAGE_EXTENSIONS` and `IGNORED_FILENAMES`.

## 9. Where the memory of this work lives

- `DEFECTS.md` - the ledger. D1-D17 are the earlier history; **D18** is this pass, thirteen
  checks that passed when they should have failed, each with its gate.
- `TRUSTED.md` - what is proven and what is withdrawn (needs the section 6.7 reconciliation).
- `RUN_STAGE2.md`, `RUN_STAGE2_STABLE.md` - the recipe evidence.
- `README.md` - how to run it.
- Test names are the index: `tests/test_preflight.py`, `tests/test_run_selection.py`,
  `tests/test_continue_notebook.py`, `tests/test_stage3.py`, `tests/test_stats.py`,
  `tests/test_lol_split.py`, `tests/test_stage2.py`, `tests/test_crosscheck.py`.

## 10. The one habit that produced today

Fourteen of the defects in this ledger are one defect: **something silently carried the wrong
thing forward instead of failing.** A filter dropped `src/data`. A copy step left the evidence
behind. A search matched chunk files by shape and took Stage 3 caches for baseline rows. A
training cell ran the base recipe. A cache was keyed on the wrong identity. A check compared a
union instead of an assignment. A gate counted one spelling of one extension.

None of them crashed. Each produced a plausible number or a green tick. When you add a check,
ask what it would take for it to pass while the thing it certifies is wrong, and write that
case as a test.
