# Notes for the paper

Three things a reader of the thesis needs and the code cannot say on its own: what was
measured and how it relates to the published conventions, what the design cannot settle, and
how to read each number the pipeline prints. Everything here is checkable against the code;
where the two ever disagree, the code is right and this file is the thing to fix.

---

## 1. Protocol, against the published conventions

**Data.** ExDark's official split: 3,000 train / 1,800 validation / 2,563 test images, 7,117
annotated instances in the test split. The labels are the authors' own annotation release,
converted to YOLO and remapped into COCO's 80-class space; the images come from a mirror whose
file names and sizes match the authors' per-class archives. The instance total matches the
published 7,117 exactly, and the preflight prints the per-size-bucket counts in COCO's
thresholds so the published 570 small / 2,529 medium / 4,018 large can be checked directly.

**What the verification establishes, and what it does not.** `verify_data.py` re-derives every
one of the 23,710 boxes from the authors' own annotation files and compares it with the written
label, so a lost, moved or relabelled box fails the check. It cannot catch a wrong *reading* of
the annotation format, because it re-derives with the same reader: boxes read as corners instead
of width and height would be wrong and self-consistent. That reading was confirmed from outside
the code, by comparing the parsed boxes with the mirror's COCO copy, which is identical on 7,362
of 7,363 images: it settles both the corner question and any half-pixel offset. The cross-check
against Ultralytics has the same limit for the same reason. Both halves score the same ground
truth, so a box or class error passes both and the two agree with each other; measured on a
deliberately corrupted ground truth the difference stayed at exactly 0.0 while mAP@0.5 moved by
up to 0.083. It is evidence about the metric and, end to end, about the loader and the frame
geometry, not about the labels. Nothing in the pipeline can validate the labels against the
annotations without trusting the reader that produced them, which is why the outside comparison
is the one that settles it.

**Detector.** YOLO26s is the primary detector and YOLO11s the reference. Both are used at their
published COCO weights with no training and no fine-tuning, so every number in the thesis is
conditional on these two detectors. Two mAP thresholds are reported, mAP@0.5 as the primary
headline and mAP@0.5:0.95 as the stricter companion; they are never mixed in one column, and
each row states which one a number belongs to.

**Preprocessing.** The baseline arms are the raw frame, `gamma(0.6)` and CLAHE (clip 2.0, 8x8
tiles). The treatment arms are the three trained families and, separately, two published
restorers used at their published weights. Every arm is scored on exactly the same frames in
exactly the same order, and Stage 4 refuses to run otherwise: `require_same_frames` compares
the frame ids of every row in the run before a single test is computed, and
`require_same_geometry` refuses rows measured at different working sizes. Both are on the path
`scripts/run_stats.py` actually executes, which `tests/test_end_to_end.py` drives through
`main()` - a refusal nothing runs is not a refusal.

**The VAE's KL weight, and what a VAE row measures.** The KL is summed over the latent
dimensions and averaged over the batch, which is the textbook formulation. The latent is
128 x 32 x 32 = 131,072 elements per 256 px crop, so the term is in the hundreds of nats and
`beta_kl` is 1.5e-4 rather than 1. beta was chosen by a stated criterion rather than tuned: it
puts the KL at about 10 percent of the loss on the first batch at initialisation, measured as
0.350 of reconstruction (L1 0.183 + 1-SSIM 0.167) against 252.6 nats of KL, so
0.10 x 0.350 / 252.6 = 1.4e-4, taken as 1.5e-4. Every run records the share it actually got as
`train_kl_share` in `history.csv`, and `summary.md` reports it beside the KL itself. The
log-variance is not clamped; only `exp(logvar)` is bounded, for overflow, so a posterior that
collapses keeps paying the KL and cannot hide behind a saturated clamp whose gradient is zero.
Two consequences the paper has to state. The VAE row now measures a genuinely regularised
latent, which is a different quantity from the earlier per-element-mean version (131,072 times
smaller before beta was applied), so no VAE number produced before this change can be compared
with one produced after it. And if the first real epoch's share falls outside 5 to 15 percent,
beta is re-derived from that run's own numbers by the same rule rather than adjusted by hand.

**Frame size, which is our own convention.** Every frame is downscaled, never cropped and never
upscaled, so that its long side is at most the working size (640 by default). The size is
chosen from the split's own dimension distribution by a documented rule: the modal long side,
rounded up to a multiple of 32, clamped to [640, 2048]. The lower clamp exists because the
detector letterboxes to a square 640 with upscaling on, so a smaller working size would be
downscaled and then upscaled straight back.

Two conventions are published for this family of work: 608 long side with keep-ratio padding
(the mmdetection family) and 640x640 (the Ultralytics family). Ours is neither: it is a
downscale-only rule at the detector's own `imgsz`, and it is stated as ours. No published
ExDark detection paper evaluates at 640x480, so a comparison of our absolute numbers with
theirs is a comparison of protocols, not of restorers.

**What the network is actually shown.** The working size is the resolution a frame is
preprocessed or restored at, not the network's input. The detector then letterboxes every frame
to a square 640x640 canvas, preserving aspect ratio and padding with 114, with `scaleup` on and
`rect=False` (`ultralytics==8.4.233`, read from the tagged source). A 4:3 frame therefore
reaches the network as 640x480 of content inside a 640x640 canvas, in every arm. Each row
records both numbers.

**Why our numbers are not directly comparable to papers that fine-tune in the enhanced
domain.** In this protocol the detector is frozen: it has never seen a restored frame during
training. A paper that trains or fine-tunes its detector on enhanced images measures a different
quantity - whether enhancement helps a detector that has adapted to it - and its numbers are
not a target for ours to match. The published inference-only results are the comparable ones,
and the published finding there is a drop, not a gain.

---

## 2. Limitations, in prose

**The detector is frozen, and that is a design choice with a cost.** Freezing it is what makes
the comparison about restoration rather than about retraining, and it keeps every arm on the
same weights. The cost is that the design cannot estimate detector-training variance at all:
two fine-tuned detectors would differ by an amount this protocol has no way to see. Every
claim is therefore conditional on these two checkpoints, and the honest phrasing is "with this
detector", not "in general".

**The seed that varies is the restorer's, and nothing else's.** The baselines are
deterministic - the same weights on the same frames through the same arithmetic - so a second
seed of `none`, `gamma` or CLAHE would reproduce the same numbers. The only draw the design can
vary is the restorer's training run: initialisation, shuffling and augmentation. With a single
seed, the between-seed standard deviation does not exist, and four things become not evaluable
rather than merely uncertain:

1. the third condition of the decision rule, which compares a difference against the
   between-seed standard deviation, so no verdict can be "supported" in the project's sense -
   every row is a measurement on one checkpoint;
2. any family-level statement: the thesis could report that this AE checkpoint lost 0.39
   mAP@0.5 and nothing at all about AE as a family;
3. the transfer coefficient at seed level, which needs three points and therefore three seeds;
   the image-level coefficient survives, because it is paired per image and needs no seeds;
4. the comparison against the classical baselines, which loses its yardstick entirely.

**The grid that was run is one checkpoint per family, and that is a limitation of the results,
not only of the methods.** The report says so in its results section as well as here, because a
reader who skims a table will otherwise read a family comparison into it. With one seed the
seed-level transfer coefficient is not evaluable for a second reason beyond the missing
standard deviation: three points that differ by architecture are not a between-seed estimate,
and a slope through them would be a cross-family slope wearing the coefficient's name.

**The classical baselines' effect cannot be resolved by this design.** On the measured rows,
CLAHE moves mAP@0.5 by -0.009 and gamma by -0.022. The one published study that ran restorer
seeds reports a between-seed standard deviation of 0.004-0.011. With one seed we cannot measure
that variance here, so the comparison is against the published figure rather than against our
own: the deltas are of the same order as the variance a differently-initialised restorer is
reported to introduce, and this design cannot resolve the classical baselines either way. It does not show that classical enhancement fails;
it shows that the effect is below the resolution of the experiment as built.

**The frame-size convention is ours.** Downscale-only at the detector's `imgsz` never invents
pixels, which is the property the others lack, but it is not the published convention and it
makes the absolute numbers protocol-specific. The size distribution and the count of downscaled
frames are printed with every run and recorded on every row.

**The magnitude of the restoration drop is a statement about the restorer, not about
restoration.** The measured drop, 0.65 to 0.26 mAP@0.5, comes from a checkpoint trained with
mixed precision on, which this project withdrew, so the amp-off re-run supersedes it as the
paper's number; what that measurement shows is the size of the effect for a restorer of that
quality. It is five to ten times larger than any published inference-only drop.

The explanation is in the same table, and it has to be quoted from an artifact rather than from
memory: **the restorer's own validation PSNR behind that drop is withdrawn.** The figure that used
to stand here, 12.1 dB "only about 4 dB above the dark-frame floor", has no surviving artifact, and
the runs it would have come from are exactly the ones `TRUSTED.md` withdraws: every checkpoint in
the 12 December archive was trained with mixed precision on, and its published figures (15.503 dB
best, 12.485 dB at the last epoch) are withdrawn with it. Do not put a dB figure in this paragraph
until the amp-off grid has run; when it has, the number is the last epoch's `val_psnr` in
`outputs/runs/<stamp>_stage2-<family>/history.csv`, with the dark-frame baseline beside it in the
same run's `results.json` and `summary.md`. Until then the paper says the magnitude is set by the
quality of the restorer that was trained here, and leaves the number out. The direction
reproduces the published negative result; that part stands.

**Two smaller ones, stated rather than buried.** BRISQUE is computed on luma, so a restorer's
colour cast does not enter the primary quality axis, which matters most for the external arms
that shift colour while brightening. And the secondary quality axis is LPIPS between the raw
and the restored frame, which measures the amount of change, not its quality: a large value is
neither good nor bad, and the two axes are compared rather than merged.

---

## 3. How to read the numbers

**Paired, per image.** Every comparison pairs the same images across two arms, so the
difference is the frame and not the difficulty of the sample. The test is the Wilcoxon
signed-rank test; the interval is a percentile bootstrap over the paired units. A comparison
is reported as supported only when the interval excludes zero, the Holm-adjusted p-value is
below 0.05, and the difference is larger than the between-seed standard deviation. A row that
fails says which condition failed.

**Effective n, not n.** Zero differences are dropped before the test and counted: the table
shows how many pairs were used, and how many were dropped as zeros. A non-finite value is not
dropped: it refuses the row, because a metric that could not be computed for an image is not
the same as a metric that did not change, and averaging over whichever images happened to
work would report a number for a sample nobody chose. A row that used 1,800 of 2,563 pairs is
not the same evidence as one that used all of them.

**Holm covers every test reported.** One correction is applied across every test the report
prints, and each table says both numbers: how many tests that table contributes and how many
the correction covered in all. Adding a comparison to the grid widens the correction, so the
same delta can stop being supported when a new arm is measured - that is the correction
working, not the result moving.

**Two intervals, two estimands.** The per-image interval describes the mean per-image
difference; the dataset-level interval resamples images, recomputes mAP on both arms of the
same resample and reports the interval for the change in the dataset's mAP. The headline claim
is about the dataset, so it is read off the dataset-level interval, and the two are labelled
wherever they appear.

**Which estimand the decision rule decides.** All three conditions - the interval excluding
zero, the Holm-adjusted p-value, the difference beating the between-seed spread - are computed
on the *per-image* difference. The dataset-level interval carries no p-value, is not in the
Holm family, and no verdict is attached to it. So the paper may say "the mean per-image
difference is X (interval), and the change in the dataset's mAP is Y (interval)", and it may
not say that the change in mAP is significant, or attach the paired test's p-value to the
dataset-level interval. The two numbers answer different questions and are never swapped:
a sentence quoting the headline drop quotes the dataset-level interval and, if it needs a
p-value at all, says which estimand that p-value belongs to.

**The sign of the transfer coefficient, which is part of its definition.** The coefficient is
a slope of delta-mAP on delta-quality, and a slope is only readable once the axis says which
way is better. Every axis here is oriented so that **larger is better quality**: the
image-level axis is the BRISQUE improvement, `raw - restored` (BRISQUE is lower-is-better), and
the seed-level axis is the LPIPS improvement, `input - restored`. A positive coefficient
therefore means better quality went with better detection, and a coefficient at or below zero
means it did not. On an axis where larger is worse the same data gives the opposite sign, so
the orientation is stated with every number and is not a presentational detail.

**Two axes, and why their signs are not compared.** BRISQUE measures quality; LPIPS-delta
measures the amount of change, and an amount of change has no direction: a large value is
neither good nor bad. The transfer coefficient is the slope of the detection change on each,
and both slopes are reported side by side with their orientations named. They are not compared
with each other. Two axes that do not share an orientation cannot confirm or contradict each
other: a restorer that improved frames gives a positive BRISQUE slope and a delta-LPIPS slope
of either sign, and a restorer that destroyed frames gives a negative BRISQUE slope, so
"the two signs agree" would track the direction of the effect rather than the presence of
transfer. An earlier version of the report compared them and read agreement as evidence for
transfer; it was removed rather than reworded.

**Not evaluable is an answer.** Where the machinery cannot support a number - too few points,
a missing quality file, a mixed frame geometry, a degenerate predictor - the report prints the
refusal and the reason. A number with a caveat attached is not a result.
