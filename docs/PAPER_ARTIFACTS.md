# The paper's artifacts: every table and figure, in order, and what produces it

This file is the checklist for the paper. It lists every table and every figure the paper
needs, in the order they appear, with what each one shows, the script or run directory that
produces it, the exact filename it lands as, and its status today. Below the list are the
questions a supervisor or a reviewer will ask that are not artifacts at all, with where each
one is documented in this repository - or that it is not.

It extends `README.md` section 15, which lists the numbers; this file lists the artifacts
and adds the four the run did not produce. Where the two disagree, the code is right and
both files are the thing to fix.

**How to read the status column.** *Grid* means `run_grid.py` writes it when the amp-off
grid runs. *Elsewhere* means a measurement stage of its own writes it and the grid does not
run that stage (`run_baseline.py`, `benchmark_latency.py`, the 12 December archive).
*Missing* means nothing in the tree produces it. *Withdrawn* means a file exists but its
numbers may not be used (see `TRUSTED.md`); the grid replaces it.

Every path is a run directory under `outputs/runs/<stamp>_<stage>/`, written by the run
itself. `outputs/` is git-ignored, and the only results in the tree are the frozen Stage 1
archive under `archive/stage1-2026-12-12/`.

---

## Part 1 - The tables and figures, in the order they appear

### 1. The pipeline figure

| | |
| --- | --- |
| What it shows | The evaluated pipeline: frame, working size, the preprocessing branch and the restoration branch, frozen detector, scoring. It is the figure that tells a reader what was actually measured. |
| Produced by | `scripts/run_baseline.py` (`src/plots.py::plot_pipeline_diagram`), inside the Stage 1 baseline run |
| Filename | `<stamp>_baseline/figures/fig_pipeline.png` |
| Status | **Elsewhere** - the 12 December copy is in `archive/stage1-2026-12-12/20261212-113742_baseline/figures/`. The grid does not draw it, and it needs no new numbers. |

### 2. Table 1 - dataset integrity and the split

| | |
| --- | --- |
| What it shows | 7,363 images, 23,710 boxes, 3,000 / 1,800 / 2,563 across train / validation / test, the per-class image counts against the published ones, the LOL pair counts, and that the boxes are the authors' own annotation release. |
| Produced by | `scripts/verify_data.py`, run by `run_grid.py` step 1 |
| Filename | `<stamp>_verify/verification.json` |
| Status | **Grid** (and a measured copy from 12 December is in the archive) |

### 3. Figure 2 - the dataset's descriptive panels

| | |
| --- | --- |
| What it shows | What ExDark is: per-class counts, the brightness histogram, image sizes, box density, label distribution, lighting distribution; and the LOL pairs' brightness against their references, which is the training distribution the restorer saw. |
| Produced by | `scripts/make_data_card.py`, run by `run_grid.py` step 2 (the Stage 1 step), before the baseline it describes |
| Filename | `<stamp>_datacard/exdark/fig_class_counts.png`, `fig_brightness_histogram.png`, `fig_image_sizes.png`, `fig_label_distribution.png`, `fig_box_density.png`, `fig_lighting_distribution.png`; `<stamp>_datacard/lol/fig_lol_brightness_pairs.png` |
| Status | **Grid** (12 December copy in the archive) |

The numbers behind those panels are `exdark/data_card_*.csv`, `exdark/data_card_summary.json`,
`lol/data_card_lol_pairs.csv` and `lol/data_card_lol_summary.json` in the same directory. If
the paper prints a table of dataset statistics instead of a figure, that is where it comes
from - and it is the artifact that would let the two brightness distributions be compared
side by side, which nothing currently does (see Part 3, question 1).

### 4. Table 2 - capacity: parameters and MACs per family

| | |
| --- | --- |
| What it shows | That the three families are capacity-matched: parameters and multiply-accumulates for one frame at the working size, per generator, with the spread against the 5 percent tolerance, and the GAN's discriminator and the two published arms listed separately. It is the table that closes "your GAN is just bigger". |
| Produced by | **`scripts/make_capacity_table.py`** (new) |
| Filename | `<stamp>_capacity/capacity.csv`, `capacity.md`, `capacity.json` |
| Status | **Missing until now.** The claim is enforced in code (`check_parameter_budget` at the start of every training run) and the three counts are in `README.md` section 5, but no artifact tabulates them, and nothing anywhere counted MACs. The script needs no data and no GPU: run it now, before the grid. |

Measured on 15 December 2026, so the claim can be checked before the grid: parameters
1,560,085 (`ae`), 1,576,597 (`vae`), 1,560,085 (`gan`), a spread of **1.06%** against the 5%
tolerance; MACs at 640x480 a spread of **0.16%**; the discriminator 2,768,705 parameters
outside the budget. The script writes the verdict in words and exits non-zero when the claim
does not hold, so the table cannot imply a claim it did not check.

### 5. Figure 3 - training curves, one per family and seed

| | |
| --- | --- |
| What it shows | Loss, validation PSNR, SSIM and LPIPS per epoch, with the dark-frame baseline drawn on the same axis: a curve that never crosses it has learned nothing worth reporting. |
| Produced by | `scripts/train_restoration.py`, inside each training run |
| Filename | `<stamp>_stage2-<family>/figures/fig_training_<family>_s<seed>.png` |
| Status | **Grid** (withdrawn today: every existing checkpoint is amp-on) |

### 6. Figure 4 - restored samples

| | |
| --- | --- |
| What it shows | Low-light frame, restored frame and the bright reference, side by side: what the restorer actually does to a picture. |
| Produced by | `scripts/train_restoration.py` |
| Filename | `<stamp>_stage2-<family>/figures/fig_samples_<family>_s<seed>.png` |
| Status | **Grid** (withdrawn today, as above) |

### 7. Table 3 - restoration quality

| | |
| --- | --- |
| What it shows | PSNR / SSIM / LPIPS on `eval15`, per family and seed, with the mean and the spread across seeds, and the dark-frame baseline beside it. The fixed-budget last epoch is the primary number; best-by-validation is the secondary. |
| Produced by | `scripts/train_restoration.py` (`results.json`, `summary.md`, `history.csv` per run) and `scripts/evaluate_stage2.py` (`eval15`, scored once) |
| Filename | `<stamp>_stage2-<family>/results.json`, `summary.md`, `history.csv`; `<stamp>_stage2-test/test_table.csv`, `test_table.md`, `test_results.json` |
| Status | **Grid** (withdrawn today: amp-on checkpoints). Note the paper cannot quote a dB figure until this has run - `docs/PAPER_NOTES.md` section 2 says why, and the number is the last epoch's `val_psnr` in `history.csv`. |

### 8. Table 4 - the detection table

| | |
| --- | --- |
| What it shows | The headline: mAP@0.5 and mAP@0.5:0.95 per arm - the three baselines re-measured at the working size, then one line per family and the two published arms - with intervals, the working size and the number of frames. |
| Produced by | `scripts/run_stage3.py`, run by `run_grid.py` step 5 |
| Filename | `<stamp>_stage3/stage3_table.md`, `stage3_table.csv`, `results.csv`, `stage3.json` |
| Status | **Grid** (the single existing row, 0.6509 to 0.2586 mAP@0.5, is withdrawn: amp-on checkpoint) |

### 9. Table 5 and Figure 5 - where the loss falls: per class, per brightness, per size

| | |
| --- | --- |
| What it shows | Whether the change is uniform or concentrated: AP per class, and mAP per brightness bin and per object-size bin, for every arm. |
| Produced by | `scripts/run_stage3.py` (the numbers), `src/plots.py` per row (curves and confusion matrices) |
| Filename | `<stamp>_stage3/results_strata.csv`; each row's `<stage2-run>/stage3/<detector>__<checkpoint>/results_strata.csv` and `figures/fig_curves_*.png`, `figures/fig_confusion_*.png` |
| Status | **Grid** for the numbers and the per-row curves. **Missing** as a figure: nothing draws mAP-by-brightness for the restored rows, although `plot_map_by_brightness` exists and the numbers are in `results_strata.csv`. The baseline's own version of that figure is `<stamp>_baseline/figures/fig_map50_by_brightness.png` (**Elsewhere**), and it describes the native-size rows the paper does not compare against. |

### 10. Figure 6 - the detection grid: raw, gamma, CLAHE

| | |
| --- | --- |
| What it shows | The same scenes before and after preprocessing, with the detector's boxes drawn on each, so a reader can see what a change of mAP looks like. |
| Produced by | `scripts/make_detection_grid.py`, run by `run_grid.py` step 7 |
| Filename | `<stamp>_detection_grid/figures/fig_detection_grid.png` |
| Status | **Grid** (12 December copy in the archive) |

### 11. Figure 7 - the Stage 3 grid: raw and restored, boxes drawn

| | |
| --- | --- |
| What it shows | The same scene raw and restored by each trained restorer, boxes on both: the figure a reader looks at to judge whether the boxes moved, appeared or disappeared. |
| Produced by | `scripts/make_stage3_grid.py`, run by `run_grid.py` step 7 after the statistics, with the checkpoints the Stage 3 run measured |
| Filename | `<stamp>_stage3-grid/figures/fig_stage3_grid.png` |
| Status | **Grid** |

### 12. Table 6 - the paired statistics

| | |
| --- | --- |
| What it shows | Per metric: each restoration arm against each baseline, paired by frame - the mean difference, the percentile interval, the Wilcoxon p, the Holm-adjusted p, the effect size, the effective n and the verdict. This is the table the paper's claims rest on. |
| Produced by | `scripts/run_stats.py`, run by `run_grid.py` step 6 |
| Filename | `<stamp>_stage4/stats.csv`, `stats.md`, `stats.json` |
| Status | **Grid** |

### 13. Table 7 - the headline drop, dataset level

| | |
| --- | --- |
| What it shows | The change in the dataset's own mAP with an interval from resampling images, which is the estimand the headline sentence is about - not the mean per-image difference in Table 6, which is a different quantity. |
| Produced by | `scripts/run_stats.py` (`dataset_level_difference`), reported in the "headline drop, dataset level" section of the report |
| Filename | `<stamp>_stage4/stats.md` (that section) and `stats.json` |
| Status | **Grid** |

### 14. Table 8 - the transfer coefficient

| | |
| --- | --- |
| What it shows | Whether image quality transfers to detection: the slope of the per-image change in AP on the per-image change in BRISQUE, paired by image over 2,557 frames, with LPIPS as the secondary axis and the sign check between them. Plus the seed-level coefficient, labelled as a cross-family slope at one seed. |
| Produced by | `scripts/run_stats.py` (`image_level_transfer`, `transfer_coefficient`, `two_axis_sign_check`); the per-image quality scores come from `scripts/run_stage3.py`'s quality observer |
| Filename | `<stamp>_stage4/stats.json` (`image_level`, `transfer_coefficients`) and `stats.md`; the inputs are `<row dir>/quality.json` |
| Status | **Grid** for the coefficient. **Missing** as a figure: the quality axis is reported as a slope and a correlation, and nothing draws the scatter the slope is read from. |

### 15. Table 9 - the minimum detectable effect

| | |
| --- | --- |
| What it shows | The smallest mAP difference this design could detect, at the project's alpha and a stated power, from the observed per-image variance - which is what turns a null result from weak into bounded. Two figures per arm: the paired-test approximation and a bootstrap of the signed-rank test the report actually runs. |
| Produced by | **`scripts/make_mde.py`** (new) |
| Filename | `<stamp>_mde/mde.csv`, `mde.md`, `mde.json` |
| Status | **Missing until now.** Nothing in the tree computes a power or an MDE; `configs/stage4.yaml` sets `alpha` and no power level is set anywhere, so the script takes the power as an argument, writes it into every row, and says in the report that the paper has to state it as a choice. It needs the grid's per-image records; before the grid has run it can size the design from a supplied standard deviation, and it labels that table as not a result. |

### 16. Table 10 and Figure 8 - where restoration loses objects

| | |
| --- | --- |
| What it shows | The other tail: frames on which a restoration arm matched fewer annotated objects at IoU 0.5 than the raw frame did, ranked by how many it lost, with the path to each frame. A null result plus this table is a much stronger paper than a null result alone. |
| Produced by | **`scripts/find_failure_cases.py`** (new) |
| Filename | `<stamp>_failure_cases/failure_cases.csv` (top N per arm), `failure_cases_all.csv` (every frame that lost an object), `failure_cases.md`, `failure_cases.json` |
| Status | **Missing until now** as a table. **Missing** as a figure: the table carries the frame paths so the figure can be drawn, and no script draws it. |

### 17. Table 11 - compute

| | |
| --- | --- |
| What it shows | What the study cost: wall clock and GPU hours per run, read from each run's own `metadata.json`, with the GPU named. The number a compute statement needs, and the one a reader uses to judge whether they could reproduce it. |
| Produced by | **`scripts/make_runtime_table.py`** (new) |
| Filename | `<stamp>_runtime/runtime.csv`, `runtime.md`, `runtime.json` |
| Status | **Missing until now.** The timings exist in the tree as prose and arithmetic (`README.md` sections 6 and 13, `RUN_STAGE2.md`), which is not the same thing as a table read from the runs. |

### 18. Supplementary - latency, throughput and the detector's own figures

| | |
| --- | --- |
| What it shows | Per-image latency and throughput per model on GPU and CPU (machine specific, and it says so); precision-recall, F1 against confidence and confusion matrices for the baseline variants. |
| Produced by | `scripts/benchmark_latency.py`; `scripts/run_baseline.py` |
| Filename | `<stamp>_benchmark/benchmark.csv`, `benchmark.md`, `benchmark.json`, `figures/fig_benchmark.png`; `<stamp>_baseline/figures/fig_curves_*.png`, `fig_confusion_*.png`, `fig_map50_by_variant.png`, `fig_ap50_per_class.png`, `fig_map50_by_size.png` |
| Status | **Elsewhere** - measured, kept, and outside the grid on purpose (`run_grid.py`'s docstring says why). The 12 December copies are in the archive. |

### 19. Figure 9 - the failure grid: the frames where restoration cost the most

| | |
| --- | --- |
| What it shows | The same scene raw, raw with the detector's boxes and restored with the boxes, as Figure 7 does - but for the frames the failure-case table (entry 16) ranks worst, not for a random sample, with the objects each frame lost in the row title. It is the other half of the claim: Figure 7 says what usually happens, this one says what happened when it went wrong. |
| Produced by | `scripts/make_stage3_grid.py --failure-cases <stamp>_failure_cases/failure_cases_all.csv`, after `scripts/find_failure_cases.py` has written that table from the same Stage 3 run |
| Filename | `<stamp>_stage3-grid/figures/fig_failure_grid.png` |
| Status | **Missing** - the script takes the frame list now; the figure needs the grid's Stage 3 run and its failure-case table, so it does not exist before either. The ranking sums the objects a frame loses across arms, because the figure draws a frame once. |

### 20. Table 12 - the recipe, one column per run

| | |
| --- | --- |
| What it shows | What each run actually trained with: the optimiser, the learning rate and its schedule, the epochs and batch, the early-stopping rule, the augmentation probabilities, the losses, the seeds, the AMP setting and the device - read from the `config.yaml` each run wrote into its own directory, so an `--override` a run was given is in the table and an edit to the stage file afterwards is not. The settings two runs disagree on are listed under the table rather than smoothed over. |
| Produced by | **`scripts/make_recipe_table.py`** (new) |
| Filename | `<stamp>_recipe/recipe.csv`, `recipe.md`, `recipe.json` |
| Status | **Missing until now.** The recipe lived in the stage YAML files and in prose; nothing tabulated what a run used. It needs no data and no GPU, but it needs a run: with none on disk it refuses, and `--planned` writes the config file's recipe as one column labelled planned, which is not a record of any number. Machine-specific blocks (`paths`, `outputs`, `logging`) are left out and the report says so. |

---

## Part 2 - Running the post-hoc scripts after the grid

Two sets. The first six below are the paper's own tables and figures. The second four, at the end of
this part, are the ones a reader runs to check a number rather than to print it.

They are not steps in `run_grid.py`'s `main`: the grid is the measurement, and these read what it
wrote. The last two read a run as well: step 5 tabulates the recipe the runs recorded, and step 6
draws figure 9 from the failure table step 3 wrote. `notebooks/colab_full_grid.ipynb` runs all four of them, in this order, in its section 13
(through `run_grid.artifact_step`) and packs what they produce into the zip's `numbers/` as
`capacity_table.md`, `mde_table.md`, `failure_cases.md` and `runtime_table.md`. The commands below
are the same ones, for a machine where the grid was run by hand; run them in this order once the
grid has finished, from the project root.

```bash
# 1. capacity - no data, no GPU, and it can be run before the grid
python scripts/make_capacity_table.py

# 2. the minimum detectable effect - needs the grid's per-image records
python scripts/make_mde.py --power 0.80

# 3. the failure cases - needs the grid's per-image records
python scripts/find_failure_cases.py --top 25

# 4. compute - reads every run directory the grid wrote
python scripts/make_runtime_table.py

# 5. the recipe - one column per run, from the config each run wrote
python scripts/make_recipe_table.py

# 6. the failure grid - the frames step 3 ranks worst, drawn as figure 9
python scripts/make_stage3_grid.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv
```

Each writes its own run directory, the way every other stage does, and each refuses rather
than guessing: `make_capacity_table.py` exits non-zero when the 5 percent claim fails,
`make_mde.py` refuses a row whose paired values are not finite or have no variance,
`find_failure_cases.py` refuses a row measured on different frames, and
`make_runtime_table.py` lists a run whose duration was never recorded instead of counting
it as zero.

The Stage 3 run they read is found by default as the newest directory with a
`per_image.json`; pass `--stage3-run outputs/runs/<stamp>_stage3` to name one. The compute
table reads `outputs.runs_root`, so `--runs-root` points it at the Drive copy if the runs
were moved.

### The four that let a reader check a number

These are not paper tables and are not in `run_grid.py` either. Each writes a run directory of its
own and each refuses rather than shortening its table. `RUN_STAGE3.md` section 4 carries the
commands and the flags; the archive's packing cell copies all four.

| what it writes | what it is for |
| --- | --- |
| `<stamp>_per_image_table/per_image_scores.csv` | one row per frame, detector, arm, seed and class, so an interval can be recomputed in a spreadsheet |
| `<stamp>_frame_list/frames.csv` | each row's frames with their sha256, so membership can be diffed between two runs instead of trusted |
| `<stamp>_claim_index/claims.csv` | for every number a report prints, the artifact, row and field it came from; a number that matches nothing is `unmatched` rather than dropped |
| `<stamp>_pixel-summary/pixel_summary.csv` | what each arm did to the pixels, so two arms that are different treatments stop looking alike |

---

## Part 3 - The questions that are not artifacts

Each of these is something a supervisor or a reviewer will ask, and none of them is a table
or a figure. For each: where it is documented today, or that it is not.

### 1. The domain gap between LOL training and ExDark evaluation

**Partly documented, and no artifact measures it.**

What is documented: why training happens on LOL at all - it is the only paired source, and
ExDark has no bright reference, so the only objective available there would be unsupervised
and an autoencoder trained to reconstruct its own input learns the identity
(`README.md`, section 5, "Where ExDark enters"). The detector-side half is documented as a
candidate explanation for the size of the drop, with the argument that gamma and CLAHE shift
the statistics too and lost far less, so distribution shift alone cannot account for it
(`DEFECTS.md`, section C, item 1).

What is not: the restorer-side gap. The restorers are trained on 440 LOL pairs - one
capture pipeline, one sensor, 600x400, with a reference frame for every dark one - and
applied to 2,563 ExDark frames from a different source with different noise, different
compression and no reference. Nothing in the tree measures that gap, and nothing compares
the two brightness distributions side by side even though the data card holds both
(`data_card_lol_summary.json` and `data_card_brightness_histogram.csv`). A reviewer will ask
whether the restorer was ever asked to work outside its training distribution, and the
honest answer today is "yes, by design, and the size of that shift is not measured here".
The measured consequence is in Table 10, which locates the damage without attributing it.

### 2. The dataset licence

**Documented, in more than one place, and it has a second half that is easy to miss.**

`README.md` section 11 and `configs/stage1.yaml` under `data.exdark`: LOL and ExDark are
research use, the images are not redistributed here, the object annotations are the authors'
own `ExDark_Annno` release from the Universiti Malaya Research Data Repository (DOI
`10.22452/RD/JUSQEK`, CC0), and the split comes from the authors' `imageclasslist.txt`. The
code is MIT (`LICENSE`, `README.md` section 17).

The half that is easy to miss, and that the paper has to state: **Zero-DCE is CC BY-NC 4.0**
- non-commercial, academic research only, covering both its code and its published weights -
so the arm is usable in this thesis and the weights must not be redistributed with the code
(`README.md` section 6b). Retinexformer is MIT for the code, and its checkpoint repository
declares no licence of its own, which the row's `licence` field records verbatim. The
detectors keep Ultralytics' own terms.

### 3. Why the detector is frozen

**Documented, and it is the design choice the paper's claim is conditional on.**

`docs/PAPER_NOTES.md` section 2, first paragraph: freezing is what makes the comparison about
restoration rather than about retraining, and it keeps every arm on the same weights; the
cost is that the design cannot estimate detector-training variance at all, so every claim is
"with this detector" and not "in general". `PAPER_NOTES.md` section 1's last paragraph adds
the comparison a reviewer needs: a paper that fine-tunes its detector on enhanced images
measures a different quantity, and its numbers are not a target for ours to match.
`README.md` section 5 ("The detector") records that both detectors are used at their
published COCO weights with no training and no fine-tuning.

### 4. The family of comparisons the Holm correction covers

**The mechanism is documented; the family itself is not enumerated anywhere, and it cannot be
until the run exists.**

Documented: one correction across every test the report prints, not one per table; each table
states how many tests it contributes and how many the correction covered in all; adding a
comparison to the grid widens the correction, so the same delta can stop being supported when
a new arm is measured (`docs/PAPER_NOTES.md` section 3, "Holm covers every test reported").
`scripts/run_stats.py` applies it once, before anything is written, and records
`holm_tests_corrected` in `stats.json`; `stats.md` prints the per-table share beside the
global span.

Not documented: a list of the family written down *before* the run. The size is a property of
what was measured - three in-house families plus two published arms, against the three
baselines re-measured at the working size, on two metrics, with an alpha sweep that adds a
row per alpha if `--blend` is used. A reviewer who wants a pre-specified family will not find
one, and the paper should state the family as "every test this report prints", with the count
that `stats.json` records, rather than as a number decided in advance. That is defensible; an
unstated number would not be.

### 5. What the novelty is, given that the frozen-detector negative result has already been published twice in 2026

**Not documented anywhere in this repository, and it is the one question the tree cannot
answer.**

There is no bibliography, no related-work section and no citation of either prior paper
anywhere in the tree. `docs/PAPER_NOTES.md` says the direction "reproduces the published
negative result" without naming who published it, and `DEFECTS.md` section C calls a
restorer that makes detection much worse "a publishable negative result" without pointing at
a prior one. So the repository cannot be checked against those two papers, and nothing in it
argues what this work adds to them.

What the tree does hold, and what a novelty argument would have to be built from, are the
things the two prior results presumably did not do: a capacity-matched three-way objective
comparison (Table 2), two published reference arms measured through the same loop (Table 4),
the alpha dose response that separates "this restorer's output is wrong" from "any change to
the frame hurts" (`configs/stage3.yaml`, `stage3.blend_alphas`), the image-level transfer
coefficient with its two axes and the sign check (Table 8), a stated resolution for the null
result (Table 9), and a located account of where restoration hurts (Table 10). Whether that
is enough, and how it is worded against two 2026 papers, is a decision for the supervisor and
belongs in the paper's introduction - it is not something this repository can settle, and
this file will not pretend otherwise.

### Also likely to be asked

* **"One checkpoint per family?"** Documented, repeatedly, and it is a limitation of the
  results and not only of the methods: `docs/PAPER_NOTES.md` section 2, and the Stage 4 report
  prints it above the tables. With one seed the between-seed standard deviation, the seed-level
  transfer coefficient and the third condition of the decision rule are **not evaluable**, and
  the report says so rather than reporting a number.
* **"Why 640, and whose convention is that?"** Documented as ours, with the rule and the
  reason: downscale-only at the detector's own `imgsz`, never cropped, never upscaled
  (`README.md` section 6e, `docs/PAPER_NOTES.md` section 1). The baselines are re-measured at
  the same size inside Stage 3, which is why the Stage 1 baseline rows are not the comparison.
* **"Is the baseline the same baseline?"** The Stage 1 rows are native-size; the comparison
  baseline is the one Stage 3 re-measured at the working size
  (`<stamp>_stage3/baseline_reproduction.csv`, `<stamp>_stage3/baseline_reproduction.json`).
  Quoting the two as one number is the mistake `README.md` section 15 warns about.
* **"Is BRISQUE the right quality axis?"** Documented with its limitation stated rather than
  footnoted: BRISQUE scores luma, so a restorer's colour cast does not enter the primary axis,
  which matters most for the external arms (`README.md` section 6d, `docs/PAPER_NOTES.md`
  section 2).
* **"What would you do differently?"** The four things the design cannot settle are listed in
  `docs/PAPER_NOTES.md` section 2, in the order they matter.

---

## Part 4 - The honest gaps: what neither the run nor the repository can produce yet

1. **The paper's dB figure for the restorer.** `docs/PAPER_NOTES.md` section 2 withdraws every
   PSNR on disk: all existing checkpoints were trained with mixed precision on, and the
   runs that produced them are the ones `TRUSTED.md` withdraws. The number arrives with the
   amp-off grid, as the last epoch's `val_psnr` in `history.csv`, and not before. Until then
   the paper says the magnitude is set by the quality of the restorer trained here and leaves
   the number out.
2. **Any seed-level statement.** One seed per family means no between-seed variance: the third
   condition of the decision rule, any family-level claim, and the seed-level transfer
   coefficient are not evaluable. No script can produce them from this grid, and inventing a
   spread would be the single worst thing in the paper.
3. **A figure for the quality axis.** The failure cases now have one: figure 9 draws the frames
   the failure table ranks worst, through `scripts/make_stage3_grid.py --failure-cases`. The
   quality axis does not: the scatter the transfer coefficient is read from would be a new plot
   over `stats.json`'s image-level rows, and this repository does not draw it yet.
4. **A per-arm mAP-by-brightness figure.** The numbers are in `results_strata.csv` and
   `plot_map_by_brightness` exists, but nothing draws it for the restored rows, so the one
   figure that would show *where in the brightness range* restoration hurts does not exist.
5. **The novelty argument against the two published 2026 negative results.** No bibliography,
   no related-work section, no citation of either paper anywhere in the tree (Part 3,
   question 5). This is not a compute problem; it is writing that has to happen against
   sources that are not in this repository.
6. **A measurement of the LOL-to-ExDark domain gap** (Part 3, question 1). The data card holds
   both distributions and nothing compares them; a reviewer's first objection to a restorer
   trained on LOL and scored on ExDark has no number behind it today.
7. **A pre-specified family for the Holm correction** (Part 3, question 4). The correction is
   applied over whatever the report prints, which is defensible and is not the same as a
   family fixed before the run.
8. **The detector-training variance.** Structural: the detector is frozen, so this design
   cannot estimate it. It is the price of the design, stated in `PAPER_NOTES.md` section 2,
   and no artifact can pay it.
