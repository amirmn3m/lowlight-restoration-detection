# Run Stage 4/5

Stage 4/5 answers the question the thesis is built on: is any difference in the detection
table real, is it large, and does image quality transfer to detection at all? It reads a
Stage 3 run and nothing else - no data, no detector, no GPU - because an analysis that can
change what it analyses is not an analysis.

```powershell
# after Stage 3 has measured the rows
python scripts/run_stats.py --stage3-run outputs/runs/<stamp>_stage3
```

It writes `outputs/runs/<stamp>_stage4/stats.md`, `stats.csv` and `stats.json`.

## 1. What Stage 3 has to have measured first

The headline comparison needs one point per training run and nothing else: it reads the rows'
own metric values, so it runs on any Stage 3 run. What the per-image records buy is the second
row under each comparison, the descriptive one. Stage 3 measures every frame through
`_predict_records` and caches the per-image detections behind each row, including the three
baseline variants (`none`, `gamma`, `clahe`), which it re-measures for exactly this reason.
That is what `per_image.json` in the Stage 3 run points at.

Do not pass `--no-baseline-per-image` unless you are willing to lose the image-level rows: the
report then says which rows have no per-image records, and the headline is unaffected.

## 2. The comparison

Each restoration family is compared against each baseline, at two levels, and both are printed
because they answer different questions.

**The headline, one point per training run.** The treatment was assigned to a run, so the run is
the experimental unit: a family's score is compared with a baseline's at each seed, and the
interval is a percentile bootstrap over those points. With three runs no significance test is
claimed - the smallest two-sided p three pairs can produce is 0.25 - so the row reports the mean
per-seed difference and its interval and says in its verdict that no test is claimed.

**The description, one point per image.** The same comparison over the test split's frames, with
the Wilcoxon signed-rank test the proposal names (exact to fifteen pairs without ties, normal
approximation with tie correction above that), the matched-pairs rank-biserial correlation and
Cohen's dz. The images of one arm were all produced by one training run, so they are **not
independent replicates**: image-to-image spread is not the spread a second training run would
show. The row is labelled `descriptive` in the table, in its verdict, and in the report, its
p-value is printed uncorrected, and no claim rests on it.

Every row carries the level of its unit of analysis, its n, the pairs the test actually used,
the mean difference with its interval, the effect size with its interval and a verdict in words.
`stats.csv`, `stats.json` and `stats.md` all carry the same `level` column, and `stats.json`
states the two units once under `unit_of_analysis`.

## 3. The decision rule

The proposal sets three conditions: the interval excludes zero, the Holm-adjusted p-value is
below 0.05, and the difference is larger than the between-seed **standard deviation**. One of
them is a p-value, and at three training runs there is no p-value to apply it to, so no row in
the report is reported as supported. The rule's third condition is still computed where a
comparison can carry it - `src/stats.py::seed_variance_rule` compares against the standard
deviation rather than the variance, because the proposal says "variance" and a difference and a
variance are not the same quantity - and a row that a condition would have refused names the
condition it failed, so a reader sees why a difference was not reported rather than only that it
was not.

No multiplicity correction is applied: the headline rows carry no p-value, and the image-level
p-values are descriptive, so there is no family of hypothesis tests to correct. The report says
so in place of a corrected p-value it did not compute.

## 4. The transfer coefficient

Two levels are computed, and they answer different questions.

**Image level, which is where the paper's claim lives.** `src.stats.image_level_transfer`
regresses the per-image change in detection score on the per-image change in **BRISQUE**, paired
by image id: one point per image of the 2,557-frame test split, so the coefficient rests on 2,557
pairs rather than on three family means. BRISQUE is the primary axis because it needs no reference
frame. **LPIPS between the raw and the restored frame is the secondary axis**, labelled as an
amount of change rather than a quality score, and both slopes are printed. The report says whether
they agree in sign, and agreement is consistent with a transfer effect without establishing one.
Stage 3 writes the per-image scores to `quality.json` beside each row's chunks; a row without one
prints "Not computed" instead of a slope.

**Family by seed, the level the proposal names.** The proposal defines the coefficient as the
change in mAP per unit change in LPIPS. LPIPS needs a reference image: ExDark has boxes and no
references, LOL has references and no boxes, so at that level the only place both quantities exist
is one point per family per seed. `transfer_coefficient` fits that slope when at least
`stage4.transfer_min_points` (3) points exist and delta-LPIPS is not constant, and otherwise
reports which condition failed. With one seed per family those three points differ by
architecture, not by seed, so the slope is a cross-family slope and the report labels it as one.
No substitute metric is invented in its place.

## 5. What it refuses to say

* A comparison with fewer than six pairs is reported as untestable, with the smallest
  p-value that sample size could have produced. At the seed level that is every comparison on
  this design, and the verdict says no significance test is claimed rather than that one failed.
* A difference inside the between-seed noise is not supported even when the p-value is
  small.
* A supported difference is a difference on this test split under this protocol, not a
  claim about other data, other detectors or other lighting.
* No image-level claim is made about LOL: it has fifteen test pairs and no boxes.

## 6. The baseline reproduction check

Stage 3 re-measures the three baseline variants and compares each row against the Stage 1
row before the table is written. The shipped check is a tolerance check, because the stack
that re-measures a row is not guaranteed to be the one that produced it: a different GPU,
CUDA build or Ultralytics patch moves a per-class precision by hundredths without touching
the headline mAP. mAP@0.5 and mAP@0.5:0.95 must each stay within 0.002, and no per-class AP
may move by more than 0.02; the limits come from a measured stack difference of 0.0006 on
mAP and 0.004 on a per-class AP, which is why they are about three times that. Inside the
tolerance the run logs one line naming the largest difference and carries on. Outside it
the run stops, names the field, both values and the difference, and says what to check.
Precision and recall are compared and reported but never gated: at a fixed confidence
threshold they swing by tenths on a handful of detections.

`--exact-baseline-check` requires a 1e-9 match instead, for proving the path on one
machine; `--allow-baseline-mismatch` downgrades a failure to a warning, for a session that
knows why its stack differs.

## If something goes wrong

| What you see | What it means |
| --- | --- |
| "no Stage 3 run with per_image.json" | Stage 3 has not run, or ran with `--no-cache`; run it again without those flags |
| a comparison has no `descriptive` row | the per-image records were missing for one of its arms; the headline is unaffected and the report names the missing rows |
| every headline verdict is "no significance test claimed: too few training runs" | the run measured fewer training runs than a test needs; this is the normal three-seed case, not a fault |
| "transfer coefficient not reported" | fewer than three family-seed points, or the Stage 2 run recorded no LPIPS |
| the run stops on the baseline reproduction | the split, the labels or the preprocessing in this session differ from the Stage 1 run; the message names the field |

## What the grid has to produce before these columns can exist

Both of the columns that came out "not reported" have a hard minimum in the code,
and neither is a tuning choice:

* **Transfer coefficient** (`stage4.transfer_min_points`, 3 in `configs/stage4.yaml`):
  the slope needs **3** finite points, where a point is one family on one seed that
  has both a Stage 3 detection row and a Stage 2 run with LPIPS recorded. So three
  families measured in Stage 3 at one seed each is exactly the minimum, and two
  families is not enough however many seeds they have. Fewer than three, or a
  constant delta-LPIPS, and no slope is reported.
* **Image quality against detection** (Spearman): the same points, and
  `src.stats.spearman` returns "not reported" below **3** pairs. Same minimum, same
  source.

Why it was not reported in the first real run: Stage 3 measured one checkpoint, the
base-recipe `ae` run, so there was one point against a minimum of three. Nothing was
wrong with the statistics; there was one pair to compare.

With three seeds the grid produces 9 points (3 families x 3 seeds) instead of 3, and
the coefficient's bootstrap interval narrows accordingly. Three points is a reported
number with a wide interval, not a broken one, so the single-seed grid is worth
running before the third seed exists.

