# What changed in this repository

A record of every change on `main` from the first commit (`b5df650`) to `ad83bcb`, 250 commits
over 14, 15 and 16 December 2026. It is grouped by theme, not by date, because the date order is
mostly a record of which reviewer was awake. Each entry gives the commit, what changed, and why it
mattered.

Two conventions. Where a commit fixed a defect, the defect is named plainly rather than described
as an improvement. Where a commit added something that was not there before, it is described as an
addition, because the two are easy to confuse when the same person wrote both a day apart.
`DEFECTS.md` carries the long form of each defect with the gate that now prevents it, and
`TRUSTED.md` says which measured numbers may be used.

Abbreviated hashes are git's own; `git show <sha>` gives the full change.

---

## 1. How the tree arrived

- `b5df650` (14 Dec) **Initial commit.** One file, a one-line README. The repository's first
  commit, and nothing else.
- `3d83cdf` (14 Dec) **Frozen Stage 1-4 snapshot, 136 files.** The Stage 1 to 4 code arrived in one
  commit, migrated out of the delivery zip the project had been travelling in. The tree is tagged
  `frozen-stage1-2026-12-14`, which marks the code and no measured result: checking it out shows
  what was frozen, it does not reproduce a number.

---

## 2. The data and the labels

This is where most of the work went, because a wrong label or a wrong split membership is
invisible in every table built on top of it.

- `48f17b0` **The same photograph sat in two splits, and nothing compared pixels.** Every
  integrity check compared names, counts and boxes, so a picture shipped under two file names in
  two splits passed all of them. The pixel comparison added here ended up confirming 26 duplicate
  pairs, 10 of them crossing a split boundary. That count moved twice before it settled; D49 has
  the final numbers and says why, and the counts in the two commits below are the ones that were
  wrong on the way.
- `a04798e` **The duplicate scan called twelve different photographs duplicates.** A 64-bit dHash
  is not a fingerprint of a near-black frame: on ExDark 33 pairs of different photographs hash to
  the same value, and transitive grouping chained them into a 38-image group. Twelve of those were
  distinct photographs. The hash became a candidate generator and the pixel comparison the
  decider.
- `51306f9` **A candidate threshold of two bits never looked at three cross-split copies.** The
  threshold had been set on one pair that hashes 2 bits apart; measured on the real tree, three
  pairs are one photograph at two resolutions, 4 and 5 bits apart, and all of them crossed a split
  boundary. The threshold went to 8 bits, which is the value the code carries now.
- `05d4e6a` **Ten duplicate pairs crossed a split boundary and both copies stayed in the splits.**
  A frame used for training or validation was also a frame the reported numbers are measured on.
  The ten frames now leave their own splits through `configs/exdark_excluded_images.json`; nothing
  is deleted from the raw download, and the official list is never edited. The membership a run
  uses became 3,000 / 1,796 / 2,557.
- `6ed3788` **`verify_data` and `convert_labels` reported the ten deliberate exclusions as ten
  unlisted images.** The warning was built from the membership after the exclusions had been
  applied, so every run printed a warning naming its own deliberate removals. The list is now
  computed before the exclusions.
- `c97bd6b` **The smoke run inherited the real exclusion list and stopped at the label
  conversion.** `src/data/exclusions.py` refuses a list whose frames are not in the tree, and a
  synthetic tree cannot hold frames of the real download. The smoke fixtures now empty the list.
- `344eb52` **Evaluation scored whatever frames the converted tree held.** `build_ground_truth`
  read the converted tree and never consulted the official split list or the exclusion file, so a
  converted tree older than an exclusion was scored as if the exclusion did not exist, silently.
  The membership is now re-derived from the official list and the exclusions on every run.
- `5a62f66` **Convert again did not remove a frame that had left its split.** The membership check
  refuses a stale tree and names `scripts/convert_labels.py` as the fix, and the converter skipped
  images already on disk, so the fix did not work and the check kept refusing. Both converters now
  remove a frame and its label that are no longer members.
- `5adfaec` **Four verification gaps, found reviewing the data pipeline.** The largest: the
  cross-check no longer claims to validate the labels, because both of its halves score the same
  ground truth and agree with themselves by construction. The README and `docs/PAPER_NOTES.md`
  now say what the cross-check is evidence about and what it is not.
- `8480ec9` **The class map had no invariant, and the data card could not disagree with the
  conversion.** The ExDark name to COCO id map is what every per-class number is keyed on, and
  nothing pinned it or checked the data card against the conversion that produced the labels.
- `deea328` **One count of one idea, with the authoritative one named.** The clipped-box count
  existed twice, once in the conversion report and once in a log line. There is now one, from the
  authors' annotations at conversion time.
- `c94fdb6` **A box clipped to its frame did so silently.** An annotation wholly outside its image
  became a sliver no detector can match and quietly cost recall. The clip stays, as the YOLO
  convention, and the run now says how many boxes it clipped and how far.
- `6977c21` **Annotations a run loses or double-counts were counted by nobody.** A class id the
  split does not score was dropped from the ground truth with a lower instance count as its only
  symptom. Both shapes are counted and reported now.
- `0f76996` **The label conversion blamed the boxes for a failure it could not see.** A read-only
  `outputs/` stopped the step and the banner said the boxes could not be converted. The message now
  names both cases.
- `3e756cd` **A label that is not a box entered the ground truth as an object nothing can match.**
  `float()` accepts `nan` and `inf`, and every comparison with a `nan` is false, so such a line
  became a target no detection could ever hit. The reader refuses the line and names the file.
- `828f976` **An image whose label file is gone left the ground truth with nothing saying so.**
  The frames a run measures are walked from the label files, so the image was not measured at all
  and nothing counted the difference. It is counted now.
- `90f49a0`, `e10d3d7`, `238a0b9` **The data card mixed two sources and misdescribed one of its
  own counts.** Per-class and brightness counts came from the tree while the lighting counts came
  from the membership; and the anomaly count covers every label file on disk, which is a different
  scope from the frames a limited card measured. The card now counts split members and states the
  scope of the anomaly count.
- `30e11da` **The frame manifest's staleness window is written down.** A same-size, same-mtime
  rewrite is not noticed; that is now a documented limit rather than a surprise at hour four.
- `b927c17` **The LOL check reported 25 pairs opened for a split of 15.** `verify_data.py` opens
  at most 25 pairs to prove they decode, and recorded the literal "25 pairs opened" whatever the
  split held, so `verification.json` overstated a check on the 15-pair test split.
- `a1fb09b` **A decode failure named no file.** One truncated image in 7,363 made the data card
  die with `OSError: Truncated File Read` and no path in it. Every caller decoded images for
  itself; decoding now goes through one helper that names the file.
- `d49597a` **The ExDark membership had no cross-process test.** Only the LOL split was proven
  interpreter-independent, and the ExDark membership is the one every reported number is measured
  on.
- `20e2212` **Nothing pinned the frame hash to the caches it was written for.** Dropping the
  frame digest from either call site left the suite green, and the attack it closed (rewrite every
  test frame, keep the labels byte-identical) would have been served from the cache.

---

## 3. The training code (Stage 2)

- `6e72ea0` **Seven defects in the training code, each with the test that now holds it.** The
  first is the one worth naming: the per-sample augmentation RNG was keyed on the sample index
  alone, so every epoch drew the same augmentation for the same sample. The others were an
  initialisation that differed by family, which would have made the comparison a comparison of
  starting points, and a GAN objective documented as something other than what the code computes.
- `47d59cc` **Make the VAE a VAE.** The KL was averaged per latent element, which makes it
  131,072 times smaller than the quantity the name promises before beta is applied; beta was 1e-3
  on top of that, so the term was 0.014 percent of the loss and the "VAE" was an autoencoder with
  an expensive word in its name. The KL is now summed over the latent dimensions, beta is 1.5e-4
  chosen by a stated criterion, and the log-variance clamp that could hold a collapsed posterior
  in place is gone.
- `e104f79` **Finish the KL change in the docs the commit did not reach.** Three places still
  gave the old objective, one of them the table a paper sentence would have been copied from.
- `9bfdbcc` **The restoration optimiser's name and schedule were recorded but never used.** The
  trainer built AdamW with warmup into cosine whatever the config said, and every run summary
  recorded the configured name and schedule as the recipe. A config naming SGD trained AdamW and
  said otherwise.
- `3e58dd4` **A resumed run drew epoch 1's batch order, not the order of the epoch it resumed
  at.** The shuffle order came from one generator advanced once per epoch, so whichever epoch asked
  first got the first permutation. Order is now keyed on `(seed, epoch)`.
- `7c66674` **A resume on a GPU handed the RNG state to the setter on the GPU.**
  `torch.set_rng_state` accepts only a CPU byte tensor, so a CUDA run could not resume at all.
- `e3faf80` **A resume could continue a run on a different 440/45 split.** The checkpoint recorded
  the recipe, which names the split file and its seed, not the pairs that file lists. A regenerated
  split left the fingerprint unchanged. The checkpoint now carries the fingerprint of the halves.
- `779f98a` **Nothing checked that a resumed run ends where an uninterrupted one ends.** Each of
  the three resume defects had its own test; none of them asserted the property the run summary
  claims. A test now trains, resumes and compares the two endings.
- `122d2cb` **A run regenerated the split it was given, the split seed lived in two places, and a
  family mean could mix two splits.** `resolve_split` rewrote a committed split file whenever its
  stems did not match the disk, so a run could train on pairs no file records. It now refuses and
  points at `scripts/make_lol_split.py`.
- `a11bd77` **Keep the checkpoint a resumed run names, and rewrite history through a rename.** A
  run that resumed from another directory's `last.pt` had no `best.pt` of its own, and the history
  file was rewritten in place, so an interruption mid-write left a file a reader could not open.
- `885f603` **Write Stage 2 checkpoints atomically.** Every epoch rewrites `last.pt` and
  `best.pt`; a plain `torch.save` leaves a window in which the file is truncated, and a notebook
  carrying the tree to a Drive at that moment copies the truncated file.
- `cca7298` **The loader's worker seeder could not be pickled, so Windows could not start a
  worker.** The function was a closure, and Windows spawns workers, so with the configured
  `num_workers: 2` the first batch failed on the machine the project is developed on.
- `6401527` **The atomic rename gave up on the first refusal, which on Windows is momentary.**
  `os.replace` raises `PermissionError` while a virus scanner, a sync client or an editor holds the
  destination open. It now retries.
- `c064247` **The paired-augmentation defaults were spelled twice**, so the run summary could
  report a recipe the loader was not using.
- `b649b78` **The overfitting guard read a validation loss no run ever recorded.** This is one of
  the embarrassing ones. `src/diagnostics.py` decides whether the gap between the training loss and
  the validation loss is opening, and restoration training never wrote a validation loss: the
  history carried `train_loss` and the validation PSNR, SSIM and LPIPS. On a real run the guard had
  nothing to compare, so it could not fire, and the run summary printed its verdict anyway.
  `history.json` now carries `train_loss` and `val_loss`, and a Stage 6 test fires the guard on a
  real run of that stage and shows that the trainer's own column names alone fire nothing.

---

## 4. The measurement path (Stages 1 and 3)

- `2af18a8` **A field documented as the IoU-0.5 match held the lowest threshold asked for.**
  `match_predictions` read column 0 of its per-threshold table, which is 0.5 only for the default
  thresholds; a caller asking for (0.75, 0.9) got the wrong column under a name that said
  otherwise.
- `bda2043` **The bootstrap's signature said tuple; it returns a dictionary.** A reader of the
  signature would unpack it into two names and get the two keys instead of the samples.
- `a8888f4` **The PSNR table is measured on an unclamped frame; the detector sees a clamped one.**
  Both are right for what they do, and the difference was invisible in the repository. It is now
  stated, and the clamp is recorded as a no-op for this decoder.
- `21c8080` **Nothing checked the SSIM this project reports against a published implementation.**
  Every gate compared the implementation with itself, so a wrong definition would have passed all
  of them. It is now gated against `scikit-image` and the definition is stated in one citable
  sentence in `src/image_metrics.py`.
- `142d3ba` **The baseline reproduction compared against a name that did not exist.**
  `scripts/run_stage3.py` passed `'frame'` to `compare_baseline_rows`; the first Stage 3 run with a
  Stage 1 row under `outputs/runs` died with `NameError` instead of comparing anything.
- `703453b` **Cover the baseline-reproduction comparison end to end**, in the arm loop rather than
  only in a unit test, so the `NameError` cannot come back unseen.
- `5842614` **A Stage 2 run that cannot be loaded was skipped, so Stage 3 measured fewer arms and
  said nothing.** A missing, truncated or foreign checkpoint produced a table with two families
  where the grid has three, and the run reported success. It now fails.
- `6800a9f` **A finished `--baseline-only` Stage 3 pass was classified as an interrupted run.**
  That pass writes no `stage3.json`, and `src/runs.py` knew only that marker, so a completed run
  read as partial for ever and could not be resumed or selected.
- `d82a6d2` **Read each cached chunk once, not once per image.** `_load_records` indexed the
  `NpzFile` inside the per-image loop, so a 2,563-frame chunk was decompressed 5 x 2,563 times
  instead of five.
- `ddb1ba1`, `72fc64b`, `2a824d6` **Every way the per-image cache can be broken now ends in a
  sentence rather than a traceback.** A chunk killed mid-write was read as a chunk; a chunk that
  would not decode raised `zipfile`'s own error; four of the six ways a cache can be missing raised
  an exception. All six name the file and the next step.
- `1ec710a` **A cache could be served on pictures it never scored.** The chunk fingerprint covered
  the labels, the checkpoint and every detector setting but not the frames, so a tree re-converted
  from a re-encoded source kept its ground-truth hash and its old detections.
- `0ca407f` **The restored baseline cache lost the key it is judged by**, so a resumed pass
  compared nothing and reused chunks measured on an older split.
- `f1adc10` **The baseline cache key never contained the CLAHE settings.** It listed the
  variant's parameters as `clip_limit` and `tile_grid`; the fields are `clahe_clip_limit` and
  `clahe_tile_size`, so both were read as absent and two different CLAHE settings produced one key.
- `b984e9d` **The comparisons named their baselines from a frozen list of labels.** `run_stats.py`
  held `FALLBACK_BASELINES` and used it whenever a detector's index recorded no baseline row of its
  own, so the comparison could be built against whichever rows happened to carry one of three
  strings.
- `5e51d80` **The headline table compared a baseline the project says is not comparable.**
  `stage3_table.md` printed, as its baseline lines, the native-size Stage 1 rows directly above
  restoration rows measured at 640, with a note underneath saying the frame sizes differ. The
  baseline lines are now the run's own re-measurement at the working size.
- `67bd492` **The published arms were being fed a frame their authors never gave them.**
  `RestorerTransform` padded every frame to a multiple of eight and cropped the output back, which
  the in-house backbones need because they downsample by eight. Zero-DCE and Retinexformer do not,
  so their rows measured a frame with a reflected border in it.
- `a1fbd7c`, `2c96e0a`, `c1112d6` **A class with no ground truth was scored zero instead of left
  out.** `_ap_from_counts` returned 0.0 for a class nobody annotated, the mAP averaged over all
  twelve ExDark classes, and two tables printed `0.000` precision and recall for that class, which
  reads as a class the detector failed on.
- `e096fad` **The cross-check could pass a row it had not compared.** A `nan` on either side made
  the difference-above-tolerance test false, so the row was written with `within_tolerance` false
  and no reason: it looked checked.
- `4aef0dd`, `bb052d8` **The detector's digest was not recorded, and then was recorded in the
  wrong place.** A row named `"detector_weights": "yolo26s.pt"`, which is a file name and not the
  weights behind it; the digest then landed on Stage 3 rows and was missing from the Stage 1 rows
  that every restored delta is subtracted from.
- `5f441c8`, `853704f` **Two functions called `bootstrap_interval` did different jobs.** One took
  percentiles of replicates already drawn, the other drew the resample itself. They are now
  separate names.

---

## 5. The statistics (Stage 4/5)

- `e5d2187` **The headline test counted 2,563 images from three runs as independent replicates.**
  `compare_grid` averaged a family's seeds per image and ran a signed-rank test over the images,
  so n was the size of the test split. The images of one arm were all produced by one training run
  and are not replicates of the family. The headline is now one point per training run, and the
  image-level test is printed as a description.
- `fac9fe7`, `b12fd63` **The report and its runbook still presented the image-level p-value as the
  decision.** The seed-level comparison existed only as a fallback for a run with no cached chunks,
  so the report's verdict rested on the unit the design cannot support.
- `2a14d6f` **Five statistics faults, found reviewing the code against the paper's protocol.** The
  per-image machinery checked out against reference implementations; the seed-level half did not
  work, and the transfer coefficient's sign was documented backwards for the axis it is computed
  on.
- `9d0e282` **The signed-rank floor overflowed on any split with more than 1,023 pairs.**
  `2.0 ** 2557` raises `OverflowError`, so the floor crashed the comparison on exactly the real
  split.
- `bfeb83d`, `596d772`, `f05125d` **The effect sizes.** A bare rank-biserial printed beside a
  p-value reads as exact; an interval that could not be estimated printed the point under a header
  promising one; and the report claimed a Cohen dz column it did not print. All three now carry
  their interval or say there is none.
- `84e7967`, `d0bf364`, `ab302f4` **A three-point bootstrap was labelled a 95% interval.** With
  three training runs the resampled means take only a handful of values, and the same label sat on
  the effect-size columns. Below five runs the row now prints the run count where the interval would
  go and no interval.
- `1bc6567`, `1c976e1` **The report described its own rows wrongly.** The descriptive rows test the
  mean over the seeds, not one run's output; and the opening sentence claimed every comparison was
  paired whether or not the frame-set check had run.
- `7d8b226` **A single-pair bootstrap printed its point as a 95% interval**, `[+0.0000, +0.0000]`,
  which looks like a tight interval rather than none at all.
- `253a545` **The run summary named the LPIPS backbone and not the LPIPS version.** The release is
  part of the metric's definition, because the linear weights ship with the package.
- `7ed464d` **`seed_variance_rule`'s docstring named the variance comparison, and the code applies
  the standard deviation.** The note, `PAPER_NOTES` and the verdict already said standard
  deviation; only the docstring disagreed.
- `3e7654c` **Two docstrings described a Holm correction this report never makes.**
- `1fe29f0`, `7f2551e` **`stats.md` could present a two-frame smoke comparison as a result**, and
  quoted a split size the rows it read had not measured.

---

## 6. The reports and their numbers

Everything here is about a printed number being traceable to the field it came from.

- `09a1173` **Checking one number in a report meant finding its row in the JSON by hand.** This
  commit added the claim index: for every number a report prints, the artifact, row and field it
  came from, with a number that matches nothing listed as `unmatched` rather than dropped.
- `b065d33` **The claim index confirmed a number was in its row, not that it was under the column
  that names it.** The second embarrassing one. Swapping the mAP@0.5 and mAP@0.5:0.95 cells of a
  row left both numbers in the row, so both were reported as matched, and a report could be wrong
  in the one way a reader cannot see. The index now resolves the field the report's column names.
- `eeda36d` **The claim index matched rows by an empty string and could not see the transfer rows.**
  On a fresh smoke run it reported 19 mismatches, all of them correct cells, because an empty field
  matches every row's empty prefix. Three faults, all of them the checker's.
- `5d4a8e0`, `c37231d`, `ca1dd0f` **Rounding.** One archived cell of 590 could not be reproduced
  by the report's own formatter, because `f"{0.6715:.3f}"` gives `0.671` and the archive prints
  `0.672`. The report now rounds half-up; the claim index had to follow, and when it did not it
  accused the archived report of three numbers the report had printed correctly.
- `59f545f` **The two `summary.md` reports were the numbers nobody could trace.** The claim index
  covered the Stage 3 table and `stats.md` and left out the Stage 1 and Stage 2 summaries, which
  are the numbers a reviewer checks first.
- `541ae90` **The two artifacts a reader opens first were not valid JSON.** `json.dumps` writes a
  bare `NaN`, which Python and `jq` read and JavaScript, Go and Rust refuse: `stage3.json` carried
  380 of them and `stats.json` 180.
- `23ef21c` **The units behind every paired comparison were never written out.** The units existed
  only in memory, in npz chunks readable by this project's loader and nothing else.
- `d6233e5`, `100e384` **`stats.json` did not carry what its own report prints.** The image-level
  quality axis and the geometry paragraph were rendered from values the payload did not include,
  so a slope had no field to trace it to.
- `5e36d21` **A baseline row's CSV and its JSON entry used two different labels**, so the same row
  appeared under two names in two files that are read together.
- `090bbd3` **The brightness table crashed on any run whose strata had a row.** It indexed a list
  of rows with a bin label, so every run over a real split raised `TypeError`.
- `8085ad2`, `e2fd78e` **A row said how long it took and nothing about what it did.** Every row
  records how many frames changed; two arms can both change every frame while one lifts the
  exposure and the other denoises in place. Rows now record what changed and which frames they
  measured, by sha256.
- `744e069`, `da72cac`, `68cd64e` **The compute table.** It crashed on `int("32.0")`, the form
  pandas writes an integer column in; it counted its own unfinished run directory as a run; and an
  image count that was not a whole number was truncated without saying so.
- `7b93f0c`, `ff32c29`, `e70b4cf`, `d42f558`, `83de7f2`, `aa8652e` **The post-hoc artifact
  scripts.** A table header carried two pipes that ended its last cell; the MDE report stated
  2,563 frames whatever it had measured; two scripts opened a cache the index records relative to
  the project root as a plain path, so they found no chunks from any other directory; and four
  CSVs each spelled their own precision, one of them writing full floats beside a markdown column
  of four decimals.
- `cbf077c` **The Stage 3 tables' `seeds` column holds seed ids and reads as a count.** A
  single-seed run shows `0` where a reader expects `1`.
- `9870df9`, `fb986cf`, `0d151ad` **Three figures the paper needs and the tree did not have.** One
  pipeline figure that says what the whole project is for; the failure grid, which draws the frames
  where restoration cost the most rather than a sample that may hold none of them; and the recipe
  table, one column per run, because the recipe was recorded in three places and none of them was a
  table.
- `36310c4`, `03a7fee`, `b241e0c` **The Streamlit app.** It offered Stage 3 detection tables to the
  baseline picker, two labels did not match what the views show, and the LOL page computed PSNR
  inline, a second implementation of a metric the thesis reports.

---

## 7. The tests, and the gaps they left

The pattern here is a fix pinned only as a unit, where the unit still passes.

- `19c95e7` **The `map50_ci` shorthand could be deleted and the plot tests still passed.**
- `b9cc0a3` **A guard test passed on any message saying "more than".** `and` binds tighter than
  `or`, so the second branch was tested without the reason being a string at all.
- `ea27e0c` **Two leak guards nothing tested:** a stem listed twice in the official list, and a
  test frame that also appears in training. Both refusals are what keeps the splits apart.
- `3214996`, `b64a7b2`, `8a63a9b` **Tests and modules that imported a function and never called
  it**, so the import was the only thing the test proved.
- `e55888b`, `6e5187b`, `6dd7ce5` **Three gates with no test at all.** The checks that refuse a
  baseline row, the function that decides which checkpoint a number was measured with, and the whole
  lighting table in the data card. Coverage found the last one: 77 percent of `src` and `scripts`,
  with `src/datacard.py` lines 489 to 624 entirely unexecuted.
- `fe0218d`, `d2d6867` **Bounds and type guards no test could reach**, so deleting them left the
  suite green.
- `ee1c368` **The last mutation survivor of 1,023:** a box hanging off one edge was not counted as
  clipped, because the out-of-frame guard's `or` chain had been flipped to `and`.
- `e700481`, `20e2212` **Fixes pinned only as units.** Putting a plain `Path.write_text` back left
  the suite green; dropping the frame digest from either call site did too. Both are now driven
  through the real call sites.
- `21accb7` **The smoke run never read the baseline summary it wrote**, so the report a draft is
  pasted from was pinned only by unit tests over hand-built objects.
- `af20fb3` **The read-only test called `os.geteuid()`, which does not exist on Windows**, so the
  suite errored on the machine the project is developed on.
- `87fdf42`, `82706ae` **One importer for the script tests, in `conftest`.** The four-line helper
  to import a script by path had been copied into five test modules.
- `5522b87`, `1b5073d` **The packaging step checked 12 of 27 scripts, and the two that make every
  number were not among them.** `REQUIRED_SCRIPTS` was a hand list that had gone stale, and the
  zip carried none of the four post-hoc tables or the row-level records the reports read.

---

## 8. Dead code, duplicate code, and leftovers

- `ba4eb17` **One copy of the strata frame, two dead config switches, and 23 unused imports.** Five
  changes from one review cycle that arrived as a single diff with no per-commit boundaries.
- `06f9b1d` **`src/data/duplicates.py` carried two union-find groupers** and two copies of the
  grouping loop, which agreed that day.
- `c803d9d` **Deleted `runs.matches()`**, which nothing called.
- `a238585` **Five names nothing reads:** three methods, a property, and a constant that was a
  third spelling of the baseline labels.
- `014237b` **Deleted `read_baseline_rows`.** Nothing called it, and its docstring led a newcomer
  into the geometry trap the project spent a day removing.
- `5231a29` **Deleted `plot_training_history`**, a near-duplicate of the figure the trainer
  actually draws. A reader could not tell which of the two had produced the paper's figure.
- `6c77a59` **Deleted `read_bgr`**, whose docstring advertised it as the OpenCV path while the tree
  decodes another way.
- `0ef5848` **Three scripts carried their own copy of the newest-run picker**, and the three copies
  had already drifted.
- `ebf22e7` **The family list was spelled out in five places.** A family added to the model builder
  and the trainer but not to the grid would train and then silently miss a row.
- `e4d5f18`, `1c882c3` **Two modules carried the same six-line image-size wrapper**, replaced by
  one shared helper.
- `853704f` **Two functions called `bootstrap_interval` did different jobs.**
- `137d847`, `b9c0899`, `db55fb9`, `9e85d5b`, `641e9ee`, `832668d`, `dc7bb96` **Small
  leftovers:** a name imported twice on one line, unused imports in two test files, a `Path`
  annotation without the import, an unused `RestorerTransform` in a test, a fixture shadowed four
  times, a loop variable shadowing `dataclasses.field`, and a `data.yaml` document typed as
  `dict[str, str]` that then stored an `int`.

---

## 9. The documents made to agree with the code

Most of the commits in the repository are in this section, and that is the honest picture: a
project whose code changed this fast had documents that were true on Tuesday.

- `27a7450` **Docs: make the tree say what is true, and keep the token out of the clone URL.** The
  Colab helpers authenticated through the remote URL, which writes the token into `.git/config` of
  the checkout; they now use git's environment configuration.
- `3b66825` **Put each cross-check number on the check that produced it.** `0.65105` and `0.00017`
  were attributed to the matcher and AP code; they come from the end-to-end `model.val` pass, whose
  metric half is `0.0` by construction.
- `08ce30b`, `7dc02fd` **Withdraw the numbers no artifact supports.** The "12.1 dB, only about 4 dB
  above the dark-frame floor" sentence had no surviving artifact behind it. `DEFECTS.md` keeps its
  withdrawn figures with a parenthesis rather than rewriting the record.
- `25f2656`, `8d71e0c`, `fa5ef23`, `7020e1d`, `7f2551e` **Five passes over the 2,563-frame split.**
  After the ten exclusions, prose that projected a run, a measurement made before them, and
  `TRUSTED.md`'s own register all still described the old membership. Each now says which split a
  number was measured on.
- `94fc2f8` **README claimed the configured batches fit a 6 GB card**, and nobody had measured it.
- `151c064`, `df5d179` **Two run documents whose example output could not happen.** The dry
  run's documented table was from an older build, and the Stage 3 smoke test could not work as
  written, because the dry run writes its runs outside `outputs/runs`.
- `de86367`, `33f006e`, `331914d`, `428d2a8` **Run notes that described a path the code does
  not take:** six chunks over a split that now takes five, a tiling path the working size makes
  unreachable, a dimension histogram that counts a split it does not walk, and a working-size gate
  telling the reader to record an override that does not exist.
- `9b8ad95`, `e680fc4`, `d123504`, `42c063a` **Three documents that described the Stage 3 table as
  it was before Stage 3 re-measured its own control rows**, and a cache directory with a `chunks/`
  level that does not exist.
- `064f33b`, `4c0825d`, `e7dceac` **Documents that undercounted what they describe:**
  `PAPER_ARTIFACTS.md` called four scripts "the four new scripts" when eight existed, the README
  said four artifacts were missing when eight were, and `HANDOFF.md` listed as undone work that
  was built.
- `7281d14`, `12b84df`, `e539882` **The licence section.** It named no licence for LOL, overstated
  the one ExDark gives, said the repository carries no dataset image when it carries 57 figures, and
  left one figure (the LOL pair panel) carrying dataset pixels with no licence behind them. That
  panel is removed and regenerated from the data by `scripts/make_data_card.py`.
- `8412f9b` **The README said the detector weights were used under "their stated licences" and
  named none.** They are AGPL-3.0.
- `3854799`, `fb22f85`, `cf2615d`, `32fc0b7`, `918d0c3` **Install and setup documents that were
  wrong or platform-incomplete.** The documented install stopped at step 3, because pillow 13.0.0
  cannot be installed beside streamlit 1.65.0; pillow 12.3.0 carried 62 OSV advisories and streamlit
  held it there; the setup section had no Linux path; the OpenCV order trap has two symptoms and
  only one was named; and `check_gpu` told a reader to pass a flag `run_grid.py` refuses.
- `41e41eb` **The PSNR docstring named a difference the sigmoid head cannot produce.** It said
  the reported metrics and the frame Stage 3 saves differ wherever the restorer overshoots, and a
  sigmoid decoder cannot overshoot, so the clamp it described is a no-op.
- `5e36d21`, `6ddb718`, `569cb94`, `5a94532`, `234220b`, `0831ab3` **The ledger itself.** Six
  commits corrected `DEFECTS.md`: a test name that does not exist, a duplicate count that moved
  twice, a suite count three hundred tests out of date, and three defects that had no D-number.
- `3e0bf14`, `cb621e9`, `12f64ed`, `41dfe4c`, `7313a2b`, `3172404` **The results folder.** The
  notebook found the shared Drive folder by name and by what was inside it, which can find another
  account's folder and restore its baseline cache; the README published the folder id of a
  write-shared folder in a public repository. The folder is now one setting the notebook asks for,
  and no id is in the tree.

---

## 10. Reproducibility, provenance, and the machines it runs on

- `9aa0d8e` **Every run records the commit, whether the tree was dirty, and the hash of the
  resolved config.** The 12 December Stage 1 runs cannot be tied to any commit: all seven wrote
  `{"available": false, "reason": "not a git checkout"}`, because the tree had been unpacked from a
  zip. A reviewer holding those numbers can only assume which code produced them.
- `2139bfa` **Load checkpoints as data, and pin the two detector weights.** A `.pt` file is a
  pickle, and this project moves run directories between a Colab session, a Drive and a laptop.
  Detector weights are now resolved by byte size and sha256 before they are loaded.
- `8d3685f` **Bring the Stage 1 runs of 12 December into the tree, as a frozen record.** They
  lived only in a shared Drive folder, so a figure in the paper had no copy under version control.
  They are now `archive/stage1-2026-12-12/`, with a README as their provenance, and nothing resolves
  a path into that directory.
- `0930014`, `5a88e23`, `546fea7`, `5d41186`, `885f603` **Artifacts written in place, so a crash
  mid-write left a truncated table a reader copies into a document.** Results CSVs, the benchmark
  markdown, the capacity and runtime tables, the split file and the training checkpoints all go
  through the atomic writers now.
- `d30e619` **Windows and cross-machine paths.** Four defects found by reading every place a path
  is built or compared: images read past the code page, and recorded paths that did not survive a
  run moving between machines.
- `0193183`, `fc95c46` **The full-grid notebook pinned a commit 84 behind and could not tell a
  dirty tree.** The pin exists so a later push cannot change what a run measured; a pin that
  excludes the fixes is a pin that keeps the defect.
- The pin chain, each one following `main` after the fixes it needs: `72540c1`, `1a255fb`,
  `6409f86`, `7fc3f0a`, `59fe0e3`, `b0d970c`, `e25efbc`, `24f0fe2`, `8ca6b09`, `fc95c46`.
- `952eaac`, `9ed00ca`, `cf0c30b`, `c0134b4`, `5428f5e`, `3e88bbf`, `3172404` **The notebook that
  runs the whole grid on a stranger's Colab.** Amir's laptop was unavailable and Kaggle was closed
  to him, so the grid had to run on somebody else's account with no token, no Drive and no secret.
  Three reviewer reads and a persistence attack later, the clone cells work on a fresh runtime, the
  persistence is written in one piece, and a damaged local copy names what to do.
- `80496fc` **A VS Code workflow:** one setup task in nine steps, four launch configurations, and
  a README section. The OpenCV ordering trap is the reason the setup task exists.
- `bae731e` **pytest failed on a fresh clone after the documented setup**, because the Drive-id and
  absolute-path gate walked the `.venv` that setup creates.
- `3e0bf14` **The results folder is one setting the notebook asks for, not a folder it searches
  for.** The copy and restore cells walked My Drive and every shared drive looking for a folder by
  name and by what was inside it; a folder found that way can belong to another account and its
  baseline cache may have been measured on a different split.
- `4b15002` **The continue notebook required every baseline row to cover the download's 2,563
  frames**, which is the total before the ten exclusions, so a correct 2,557-frame pass failed the
  check and was recomputed.

---

## 11. The pipeline learns to regenerate Stage 1

- `490e68e` **Stage 1 is a step of the pipeline, and it measures the split the config names.** The
  baseline every restoration delta is subtracted from had been a manual `run_baseline.py` after the
  grid, and the archived copy of it was measured on a test split the current code no longer uses.
  `run_grid.py` now runs the data card and the baseline as its second step, rebuilds a converted
  tree that disagrees with the split, and stops rather than producing a number from a tree it could
  not reconcile.
- `645d12e` **The eval15 banner said step 4, and training had taken that number.** The log of a
  real run read "step 4: training" and then "step 4: eval15", in a log a person reads to see where
  a four-hour run is.
- `40c9e7b` **Draw the paper's figures from the grid.** `run_grid.py` produced every number the
  paper reports and none of its figures, so a complete run left the detection grid and the Stage 3
  grid unproduced.
- `ad105bc`, `7f98bde`, `afa01ed` **The working-size gate.** It could only fire on a machine that
  had already run once, because on a first run there is no raw tree to check the size against; it
  had no test; and the synthetic fixtures carried the real exclusion list. The check now runs again
  after the data step, and a test drives `main()` through both outcomes.
- `5e27dae` **The VRAM probe refused an out-of-memory step and said nothing about a tight one.** A
  step that fits at 90 percent of a 6 GB card is not a run that fits, because the validation pass,
  allocator fragmentation over a hundred epochs and whatever else the desktop holds come on top.
- `6195c63` **The recipe gate's refusal dropped the half that says what differs.** It raised with
  the fix alone, so a refusal told the reader what to do and never what was wrong.
- `d7686b8` **The baseline check counted the download total, not the split a run measures.**

---

## 12. The new stage: protocol B

- `b641276` **Protocol B: the detector trained on ExDark, per arm, with its own history and
  guard.** Protocol A applies a detector that never saw ExDark to raw and restored frames. This
  stage trains the detector on the ExDark training split for every arm and evaluates it once on the
  same 2,557-frame test split, through the same `_predict_records` and `score_records`, into the
  same row layout. It is an addition, not a fix: nothing in Stages 1 to 4 changed to make room for
  it, and `run_grid.py` does not run it.
- `8c56af7` **The Stage 6 smoke run stopped on a tree another smoke had written.** The third
  embarrassing one. `python scripts/run_stage6.py --smoke` is the documented way to watch protocol
  B work without a GPU, and it only worked on a clean tree: the smoke root was shared with
  `run_grid.py`'s smoke, which writes a different synthetic ExDark, so a second smoke run found the
  first one's frames and refused. Each smoke now writes its own tree.
- `09611b3` **`RUN_STAGE6.md` quoted a training split no run can produce.** The ten excluded
  duplicate frames leave the validation and test splits only; the training split is the official
  3,000 frames, so an arm materialises 4,796 of them. The document said 2,940 and 4,736, and its
  timing table had been scaled to those numbers. This is the fourth embarrassing one: a run
  document that quotes a split the code cannot build.
- `ad83bcb` **Protocol B's table had no checker, and a class index out of range was clipped.**
  `stage6_table.md` was the newest numbers in the tree and the only table with no mechanical check;
  the run now records the rows its table was rendered from and the claim index indexes that table
  against them. `ExDarkClassSpace.predict` clipped a class index onto the last ExDark class, which
  a twelve-class model cannot emit today and a later change could.

---

## 13. The review cycles

The work was reviewed in passes, and the passes are visible in the history rather than in a
document.

- **Four review rounds merged through a branch.** `review/2026-12-15` carries 213 commits the
  frozen snapshot does not, merged into `main` four times: `425865d`, `b2760bb`, `dbfa2fa` (all 15
  December) and `d012c9f` (16 December, merging `origin/main` back in). Each merge is a round of findings landing after a
  round of fixes, and the interleaving in the log is why some commits fix a document the previous
  commit had just corrected.
- **Three reads of the full-grid notebook** (`9ed00ca`, `cf0c30b`, `c0134b4`), the last of which
  attacked the persistence from scratch and deleted more than it added.
- **One review of the code against the paper's protocol** (`2a14d6f`), which found the seed-level
  statistics broken and the transfer coefficient's sign documented backwards.
- **One trace of the evaluation path end to end** (`9413752`, D51), which recorded the three things
  the path said about itself that were not true.
- **One mutation pass** (`ee1c368`), which left one survivor of 1,023.
- **One coverage pass** (`6dd7ce5`, `e55888b`, `6e5187b`), which found whole artifact paths that no
  test executed.
- **The ledger.** `DEFECTS.md` grew with each round: D1 to D56, each with symptom, root cause,
  cost, fix and the gate that now prevents it, plus three sections that are not a list of defects
  at all (why the readings came out bad, the rules that survive the work, and what the re-run
  changes).

---

## 14. What was deliberately left alone, and why

- **`yolo11s` is not in the grid.** A second detector doubles the most expensive step, so the
  agreed grid is the primary detector alone. `--models yolo26s yolo11s` runs the cross-check by
  hand, and no paper number comes from a `yolo11s` row until one has been run.
- **`run_grid.py` does not run Stage 6.** Adding detector training would change the cost and the
  scope of the approved recipe, so protocol B is a stage of its own.
- **`archive/stage1-2026-12-12/` is a record, not an input.** Nothing resolves a path into it, no
  number in a report is read from it, and it is not deleted, because the numbers and figures it
  holds are what the code that produced them should travel with. What may be used from it is
  `TRUSTED.md`'s decision.
- **The archived baseline is not re-measured and not re-labelled.** It was measured at native frame
  size, and the comparison baseline is the one Stage 3 re-measures at the working size. Both are
  kept, each labelled with the size it was measured at, because `require_same_geometry` refuses a
  table that mixes them.
- **The ten excluded frames stay in the raw download and in the published totals.** They leave
  their splits and nothing is deleted, so the download still matches the dataset the paper cites.
- **`configs/stage2.yaml` and `configs/stage2_strong.yaml` are kept.** They are not grid recipes,
  and the grid refuses a run trained from either by fingerprint rather than by trusting a comment.
  Their records are real and the strong recipe's own header says the reading it was designed
  against was wrong.
- **Mixed precision is off, not removed.** `amp` is a config value and the proof arm in
  `DEFECTS.md` part 4 turns it back on deliberately. Deleting the path would delete the evidence.
- **The published history is not rewritten.** The LOL pair panel was removed from the tree, and it
  is still readable in the history, because removing it there means a force-push over published
  commits, which is the repository owner's decision and not something the project does on its own.
- **No paper was written here.** `docs/PAPER_NOTES.md` is notes about the protocol and the limits,
  `docs/PAPER_ARTIFACTS.md` is the checklist of tables and figures with their status, and there is
  no `docs/paper/`.
- **The test count is not written into the README.** A number written into a document went stale
  exactly that way, so the documents point at `pytest -q`'s last line instead.
- **The ExDark mirror's missing seven boxes are not patched.** The mirror is a fallback, the
  authors' release is the source, and `verify_data.py` says which files a run read.
