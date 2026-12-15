# DEFECTS.md

A ledger of our own mistakes on this project, written before the re-run so the same ones do not come back.
Every entry is a fault in the code, the process or a claim we made. None of them is a fault in how the project
was specified or run by you.

Each entry has the same six fields:

- **Symptom**: what it looked like from outside, before we knew the cause.
- **Root cause**: what was actually wrong.
- **Class**: the kind of fault, from a short fixed list (packaging, concurrency, selection, measurement,
  reporting, documentation, harness, diagnosis, testing, observability).
- **Cost**: what it took from you, in time, in wrong numbers, or in trust.
- **Fix**: what changed in the code.
- **Gate**: the test or check that now fails if it comes back.

Where a number is quoted, it was measured on this project. Where something is my inference, it says so.

---

## Part 1. The ledger

### D1. The archive was missing a whole package

**Symptom.** A zip arrived on Drive, unpacked cleanly, and the project died on import. Nineteen modules could
not be found. It happened twice.

**Root cause.** The packer skipped any path component named `data`. The rule was written for dataset folders,
but this project keeps a Python package called `src/data/`. Every module under it was silently dropped. The zip
was well formed, so nothing complained.

**Class.** Packaging. A filter written for one purpose applied to paths it did not understand.

**Cost.** Two bad zips delivered to your Drive, and a build you could not run.

**Fix.** The packer no longer excludes by name. The build now checks the archive against the tree: every file
present, byte for byte, nothing extra, and every module the trainer imports is imported from the unpacked
archive in an empty directory.

**Gate.** `tests/test_archive_is_complete.py`, in particular `test_the_gate_catches_the_src_data_regression` and
`test_the_archive_imports_from_an_empty_directory`. The build step runs the check and exits non-zero on failure,
so a bad zip cannot be produced at all, let alone uploaded.

### D2. Two writers, one file id, one build lost

**Symptom.** Work that had been in the archive was gone. Files that existed an hour earlier were not in the zip.

**Root cause.** Two agents held the same Drive file id as an upload target. Each upload replaces the whole
archive, so whichever finished last defined the contents. Nothing in the pipeline named an owner.

**Class.** Concurrency. A shared mutable artifact with no single writer.

**Cost.** The Stage 3 and Stage 4 files disappeared for a while and had to be recovered from a separate archive.

**Fix.** One writer per artifact. The build agent is the only writer of the project zip; anyone else who needs a
change sends it there. A recovery copy of the merged tree is kept as a separate file, so a lost build is
recoverable rather than a rebuild.

**Gate.** Process, not code: the writer is named in the task and in this document. The recovery copy
(byte-identical to the pushed archive, kept in the Drive) is the mechanical backstop.

### D3. The resume picked the wrong run

**Symptom.** None yet. This one was caught before it cost anything, which is why it is in the list.

**Root cause.** Run selection took the newest directory by name. A 3-epoch run that was interrupted an hour ago
has a later timestamp than the finished 100-epoch run from this morning, so `--resume` would have continued from
the wrong checkpoint and reported the result as if it were the finished model.

**Class.** Selection. Ordering by name instead of by content.

**Cost.** Zero, caught in review. Would have been a whole night of GPU time and a wrong result.

**Fix.** Selection reads the run's own completion marker, not the directory name. A run without the marker for
its type is "interrupted" and is never selected as the newest run. A completed run of another seed is also
refused, with the reason printed.

**Gate.** `tests/test_run_selection.py`: `test_a_newer_partial_run_is_never_chosen`,
`test_a_completed_run_beats_one_the_guard_stopped`, `test_a_run_of_another_seed_is_not_resumed`,
`test_with_only_a_partial_run_nothing_is_selected`.

### D4. A column of numbers that looked right and was not

**Symptom.** The Stage 4/5 stats table printed a yolo11s mAP@0.5:0.95 column. It was plausible, stable, and
identical to the mAP@0.5 column next to it.

**Root cause.** `scripts/run_stats.py` built the two per-image scores from two calls. The first passed the single
threshold 0.5. The second forgot to pass the ten COCO thresholds, so it defaulted to 0.5 as well and returned the
ap50 number under the ap95 name.

**Class.** Measurement. A default silently substituted for an argument.

**Cost.** One wrong column in one report. It was caught before anything was written into the thesis, but it was
one step from being a number you would have defended in a viva.

**Fix.** The thresholds are passed explicitly, and the function that scores a single threshold now refuses to be
labelled ap95.

**Gate.** `tests/test_report_fixes.py`: `test_a_single_threshold_cannot_be_called_ap95`,
`test_ap95_is_not_ap50_when_the_thresholds_say_so`.

### D5. The evidence went into a log nobody reads

**Symptom.** The data checks passed. The only thing visible in the notebook was an exit code. If a check had
failed quietly, or passed for the wrong reason, there was nothing on screen to say which.

**Root cause.** The split fingerprint and the `verify_data` verdict were written with `print` to the log stream,
and the notebook cell captured only the process result.

**Class.** Reporting. Evidence produced but not surfaced.

**Cost.** You had to trust an exit code for the one thing that makes the split reproducible.

**Fix.** Both print their summary to stdout, including the fingerprint and every failure, not just the first.

**Gate.** `test_verify_data_prints_its_summary_and_every_failure`, `test_make_lol_split_prints_the_fingerprint`.

### D6. Finished runs called interrupted

**Symptom.** The copy cell listed completed Stage 3 and Stage 4 runs as "interrupted", so a finished run looked
like a crashed one.

**Root cause.** The cell knew one completion marker, `results.json`, which is the marker for a training run.
Stage 3 writes `stage3.json` and Stage 4 writes `stats.json`. A run that finished looked unfinished.

**Class.** Reporting. One definition applied to artifacts that have different ones.

**Cost.** Confusion in the copy step and a real risk of re-running work that was already done.

**Fix.** Completion is defined per run type, in one table (`RUN_MARKERS` in `src/runs.py`), with
`summarise_runs` reporting what each directory actually holds.

**Gate.** `test_the_kind_and_its_marker_come_from_the_directory_name`,
`test_a_completed_stage3_run_is_never_called_interrupted`, `test_a_truncated_stage3_run_is_still_interrupted`,
`test_the_summary_names_the_types_it_found`.

### D7. A clip that was documented as protection and protected nothing

**Symptom.** The config comment said the gradient clip "actually bounds" the step. The run diverged anyway.

**Root cause.** The clip runs before `scaler.step`. AdamW then divides by the root mean square of the gradient it
receives, so a uniform rescale cancels out: clipping changes the direction slightly and the step size not at all.
Measured directly: the same gradients scaled 50x give a parameter delta of 6.4016e-03 without the clip and
6.4014e-03 with clip 0.5, a ratio of 1.000.

**Class.** Documentation. A claim in a comment that the code does not implement.

**Cost.** A wrong mental model during two rounds of diagnosis. We spent time on the clip as a candidate cause when
it could not have been one.

**Fix.** The docs and the config comment now say what the clip does: it stops a non-finite or absurd gradient from
reaching the optimizer, and it does not bound the step under AdamW.

**Gate.** `RUN_STAGE2_STABLE.md` and `RUN_STAGE2_STRONG.md` state the measurement. No test can stop a wrong
sentence, so the rule is that a claim about stabilisation has to carry the number that shows it.

### D8. A stability claim from a harness that could not show instability

**Symptom.** A stabilised recipe was reported as stable on the strength of a CPU run: patch 16, no mixed
precision, validation in a 16.4 to 18.0 dB band, training loss falling, no divergence, to epoch 22. The same
recipe then diverged on the T4.

**Root cause.** The harness could not reproduce the conditions that cause the failure. Patch 16 removes the
near-constant dark crops that the SSIM term is fragile on, and no autocast means the fp16 path that produces the
NaN never runs. A run that cannot show the failure is not evidence that there is no failure.

**Class.** Harness. The most serious one in this list, and mine.

**Cost.** A recipe was described as stable when it was not. You acted on that description and spent T4 time on a
run that diverged. This is the entry that matters most, because the mistake was not arithmetic, it was confidence.

**Fix.** The CPU result is still in `RUN_STAGE2_STABLE.md`, at the top, labelled as a harness artefact next to the
T4 numbers that contradict it. Every stability claim now names the device, the precision and the patch size, and
if that is not the target device it says so in the same sentence.

**Gate.** Process: a stability claim without those three facts is not allowed in a report. Documentation: the
contradiction is printed at the top of the file, not buried.

### D9. The strong recipe diverged, and three rounds went to the wrong causes

**Symptom.** Validation PSNR peaked at 14.504 dB at epoch 10 and fell to 10.632 by epoch
12, with the training loss rising at the same time. The base recipe never went below
12.5 dB at its worst.

**Root cause.** Mixed precision. The arm that isolated it changed one variable: same
recipe, same seed, same data, same card.

| | gradient norm per epoch | validation |
| --- | --- | --- |
| amp on | 21, 27, 61, 191, 123, 211, 253 | 14.1 dB at epoch 5, 11.6 by epoch 10, loss turning up |
| amp off | 1.213, 0.711, 0.652, 0.687, 0.690, 0.708, 0.824, 0.807, 0.799, 0.781 | 13.461, 15.847, 16.533, 16.516, 16.612, 17.264, 17.102, 17.334, 17.719, 16.638, loss monotone 0.5741 to 0.2879 |

Inside the fp16 path the failing part is the SSIM term. Its local variance is
`E[x^2] - E[x]^2`, and in half precision that difference cancels on a smooth dark crop.
Measured on real LOL dark crops: at patch 64 and at patch 256 the fp16 backward pass
returned NaN in 849 to 14,741 gradient entries where fp32 was finite at the same values.
Two shapes follow from the same cancellation, and both were seen. When it goes to NaN
the GradScaler skips the step. When it does not, the variance rounds toward zero and the
`1/(variance + C2)` factor multiplies the gradient by orders of magnitude while staying
finite, which is what a gradient norm of 21 to 253 against 0.65 to 1.21 looks like.

Before that, three hypotheses were tested and killed, and testing them was right:
corrupted targets (all 440 pairs scanned, relation intact; 53 pairs do have more than 2%
of target pixels pinned at 0 or 1, worst 24%), the optimiser (learning rate decays
smoothly, decay decoupled, and the clip cannot change a step under AdamW), and dropout
before BatchNorm (the batch-versus-running gap exists with and without it). What went
wrong was not the hypotheses. It was that we never suspected the one part of the run we
had never measured, because the harness we trusted could not show it (D8).

**Class.** Diagnosis, with D8 and D13 as its parents. The failure lived inside a
configuration nobody had measured.

**Cost.** Three T4 runs and about two hours of your time waiting for a cause, plus a
base recipe whose numbers are now in doubt (Part 2, A).

**Fix.** Two changes. The SSIM term is computed in fp32 with autocast switched off
around it, so it cannot cancel whatever precision the caller asks for. And `amp` is
false by default in every training config, with the epoch-time comparison as the reason
(D13). One correction to the record: the first attempt at the fp32 fix cast the inputs
to float32 and left them there, which does nothing, because autocast chooses the
precision per operation and `conv2d` still ran in half. The measurement caught that, not
a test. The term is only safe with autocast disabled around it, and that is what the
code now does and what the test pins.

**Gate.** `test_ssim_backward_is_finite_under_fp16_autocast` fails on the old code and
passes now; `test_ssim_under_fp16_autocast_returns_the_fp32_value` pins the half path to
the fp32 value; `test_ssim_matches_an_independent_float64_reference` pins the fp32 path
to a numpy reference written from the definition; and the skipped-step counter sits on
the epoch line, so a future amp run says out loud when it is throwing steps away.

### D10. No visibility into whether the optimizer steps were applied at all

**Symptom.** None yet. This is a hole we found while looking for the cause of D9, and it would have made a
silent failure look like slow learning.

**Root cause.** The trainer used a `GradScaler` but recorded nothing about it. If the scaler decided the
gradients were non-finite it skipped the step and halved the scale, and nothing in the epoch line or in
`results.json` said so. A run where a third of the steps were skipped would have looked like a run that was
learning slowly, and we would have diagnosed the recipe.

**Class.** Observability. The information existed inside the process and was thrown away.

**Cost.** None yet. It was one plausible cause we could not check from the outside, which is exactly the kind of
gap that turns into a wasted night.

**Fix.** Every step now returns whether it was applied. The trainer counts skipped steps and attempted steps, the
epoch line prints `skipped n/m` and the current scale, and `results.json` records `skipped_steps`,
`steps_attempted` and `amp_scale_final`.

One correction, because this probe is part of the story. The first measurement of this said that fp16 showed
zero non-finite gradients and matched fp32 to three decimals, on real augmented pairs. That probe was wrong
about what it was measuring: it compared fp16 weights without an autocast context, so the SSIM term still ran
in fp32 inside it and nothing was ever in half precision. The corrected measurement, on real LOL dark crops
under a real half-precision context, is the one in D9: NaN in 849 to 14,741 gradient entries, against fp32
finite at the same values. The lesson is the one in D8 seen from the other side: a probe that cannot reach the
failing configuration reports that there is no failure, and it looks like evidence.

**Gate.** `test_a_non_finite_gradient_is_counted_as_a_skipped_step`,
`test_a_finite_gradient_is_counted_as_applied`, `test_the_history_records_skips_and_the_amp_scale`.

### D11. A test that asserted something the code cannot do

**Symptom.** One failing test at the moment of packaging, on the new skip counter.

**Root cause.** The test built a loss of `inf` and asserted the weights were unchanged afterwards. With the
scaler disabled there is no protection at all: the step is applied and the weights go NaN. The code was right;
the test asserted a guarantee that only exists when the scaler is enabled.

**Class.** Testing. An invariant written from what I expected rather than from what the code promises.

**Cost.** Ten minutes, caught before delivery.

**Fix.** The test asserts what the code guarantees, that the step is counted as not applied and the norm is
non-finite, and it now records in a comment that with AMP off the counter is the only warning.

**Gate.** The full suite, run before every push. The count is not repeated here because it moves with every new test; `HANDOFF.md` section 1 carries the current one.

### D12. A comparison that was not quite like for like

**Symptom.** Part of the detection drop could, in principle, have come from the harness rather than the restorer.

**Root cause.** Two asymmetries between the `none` baseline and every restoration row. First, 69 of the 2,563 test
frames of the pre-exclusion split are larger than `stage3.max_restore_pixels` and are restored at a reduced scale,
then resized back, so the detector sees a frame that has been through two resamplings that the baseline never sees.
Second, the restoration pass runs in fp16 autocast on a GPU by default, while the bit-exact equivalence test runs
with `amp=False` on CPU, so the guarantee that an identity restorer reproduces the baseline is not verified in the
configuration actually used.

**Class.** Measurement. A control and a treatment that differ in more than the variable under test.

**Cost.** A small bias against restoration, unquantified, in a number we were about to interpret.

**Fix.** The downscale is gone. A frame above `stage3.max_restore_pixels` (4 MP) is restored at
native resolution in overlapping 1024 px tiles with 128 px of context, so no frame is resampled
and every frame of the split stays in both the restoration and the baseline rows. The test
split's largest frame is 4320x3240 (13,996,800 px); one fp32 pass over it needs about 17 GB (measured 1.2 GB
per megapixel), more than a T4 has, which is why tiling and not a higher limit. Tiled output is
bit-identical to a single pass (fp32, CPU, ae/vae/gan, core 128 and 256 against margin 128).
Stage 4 now raises unless every row was scored on exactly the same frames in the same order.
The fp16 restoration pass is also closed: `stage3.amp` is now false, so the pixels the detector
is scored on do not come through half precision.

**Cost, stated honestly.** The 69 large frames now take several tiles each (a 14 MP frame is
about 14 tiles of up to 1.6 MP) instead of one downscaled pass, and every frame runs in fp32 instead
of fp16, which is slower and needs about twice the activation memory. The time on the T4 is NOT
measured; the only number I have is CPU, 4.7 s per megapixel. Treat any T4 figure as unknown until
the first Stage 3 run reports it.

**Gate.** `test_a_frame_above_the_pixel_limit_is_restored_in_tiles_without_resampling` (identity
restorer returns the frame bit for bit, which the old path could not), `test_tiled_restoration_equals_a_single_pass_for_a_real_network`,
`test_every_row_must_be_scored_on_the_same_frames`.

---

### D13. A default nobody measured

**Symptom.** None until it had already cost three runs.

**Root cause.** `amp: true` sat in the Stage 2 config with the comment that on a 6 GB
card mixed precision is "what makes batch 8 at 256 px fit". That may be true of memory,
and nobody checked the two things that decided the question: whether it was faster, and
whether it was stable. It was neither. Epoch times with amp off were 27.7, 28.2, 27.3,
26.4, 25.8 s and with amp on 26.1, 23.8, 24.8, 23.8, 25.6 s, within noise of each other
on this workload. Stability it cost outright.

**Class.** Documentation and defaults. An inherited assumption carried in a config as if
it were a measurement.

**Cost.** The same cost as D8 and D9 seen from the other end: the defect was live in
every run we made today.

**Fix.** `amp: false` in `configs/stage2.yaml`, restated in both strong configs, and
false as the dataclass default in `src/config.py`, each with the numbers as the reason
and a line saying not to turn it back on for speed.

**Gate.** Documentation with its evidence attached, which is the most a default can
have: the numbers are in the config comment, in `RUN_STAGE2.md` and here. The mechanical
half is the skipped-step counter, so the next person who turns it on is told immediately
what it costs.

### D14. The copy step copied the results and not the evidence

**Symptom.** The continued notebook's first dry run failed its baseline check with "0 rows
with per-image chunks", and a walk of the whole Drive found no `cache` directory anywhere.

**Root cause.** Stage 4 pairs one image against itself across variants, so it needs the
raw, gamma and CLAHE detections frame by frame. Those live in
`outputs/cache/stage3-baseline/<detector>-<preprocess>/chunk_*.npz`, which sits **outside**
`outputs/runs`, and the copy cell only ever copied `outputs/runs`. The per-image records
were made in the session, verified against Stage 1 to 164 compared values with a largest
difference of 0.0000, and then thrown away with the session. The results survived; the
evidence the statistics are computed from did not.

**Class.** Packaging, the same family as D1: a copy rule that carried what was visible and
not what the next step depends on. It is the second time a filter of ours silently dropped
the thing a later stage needed.

**Cost.** One baseline per-image pass on the T4, about 21 minutes for the six rows, in the
critical path of a session that was waiting. It also means the register could not skip
Stage 1 at all, which was the whole point of the continued notebook.

**Fix.** The copy cell now copies `outputs/cache` to
`<results folder>/cache/stage3-baseline/` alongside `outputs/runs`, and the
notebook has a step that produces the pass when the records are absent
(`scripts/run_stage3.py --baseline-only`, chunked and resumable) and then re-verifies them.
The new `--baseline-only` flag exists for exactly this: it measures the raw, gamma and
CLAHE frames without needing a Stage 2 checkpoint, so the pass can be run in a fresh
session before anything is trained.

**Gate.** The register fails when the records are missing, which is how this was caught.
`tests/test_stage3.py` still passes on the flag's path (20 tests), and the notebook's check
then required six rows of 2,563 frames before it would skip anything.

---

### D15. A selector that matched on shape instead of identity

**Symptom.** Section 4b of the continue notebook printed "restored yolo11s__last (6 chunks)"
and "restored yolo26s__last (6 chunks)" as if they were the Stage 1 baseline records.

**Root cause.** The restore walked My Drive for any directory holding `chunk_*.npz`. Stage 3's
restored-row caches hold the same files. The search asked "does it look like a record
directory?" and never "is it one of the six baseline rows?".

**Class.** Packaging and selection, the same family as D1 and D14: a filter that carried
something that looked right and was not what the next stage needed. The third time today.

**Cost.** None in numbers: the register required six rows of 2,563 frames, got two, and
refused. It was one loose check from a wrong baseline.

**Fix.** `src/baseline_restore.py`. A baseline row is exactly one of six names
(yolo26s and yolo11s, each with none, gamma, clahe) directly inside a folder called
`stage3-baseline`. Anything else holding chunks is printed as "found but not a baseline row"
and never copied. Six rows or nothing: a partial set restores nothing.

**Gate.** `tests/test_baseline_restore.py`: a Stage 3 cache must not be restored, the six
real rows must be, a partial set restores nothing, and a correct name outside the baseline
folder does not count.

### D16. The continue notebook could not have run past training

**Symptom.** None yet; found in the review pass before the grid started.

**Root cause.** Three cells were written against helper shapes that do not exist:
`newest_resumable("stage2", family, seed=0)` against a signature `(family, seed, project)`
(a TypeError at the first training cell), and Stage 3, Stage 4 and the copy cell reading
`summary["runs"]` entries from a `classify_runs` that returns `finished`, `interrupted` and
lists. The training cell also ran the default `stage2.yaml`, not the approved
`stage2_strong_stable.yaml`. The Stage 1 baseline run directory was never restored, so the
Stage 3 table would have had no baseline rows.

**Class.** Testing. A notebook that compiled and had never been executed past its
checks; compiling proves syntax, not that a helper has the shape the cell assumes.

**Cost.** Would have been a crash or, worse for the recipe, the wrong config trained for
100 epochs. Caught before any GPU time.

**Fix.** The cells use `src.runs` directly, train with `--config configs/stage2_strong_stable.yaml`,
pass both detectors to Stage 3, restore `*_baseline` run directories (never old Stage 2 runs),
and run `evaluate_stage2.py` for the test number. The cells were executed here against a fake
project with the subprocess stubbed, and the commands they would run were read.

**Gate.** `tests/test_continue_notebook.py` (including the resume helper's signature, and that the
old wrong call raises TypeError), and `src/preflight.py` with `tests/test_preflight.py`.

---


### D18. Ten checks that passed when they should have failed

**Symptom.** An independent audit of the build found ten places where a test, a gate or a
report said yes without establishing anything. None of them crashed, and the suite was green
throughout.

**Root cause.** Each check asked a weaker question than the one it was standing in for.

- The Stage 3 chunk cache was keyed on family, seed, checkpoint kind and epoch, so an
  identity restorer and a 2x-brightening one at the same epoch shared a cache directory:
  the second row reported the first model's detections (0.1667 against 0.0000 uncached).
  A moved label box left cached rows unchanged for the same reason.
- The Stage 4 report on record had an `ap95` column that was a copy of `ap50`. The code was
  already right; the artifact predated the fix, and nothing said which code produced it.
- `make_lol_split.py --check` compared the union of stems, so a pair swapped between train
  and validation exited 0.
- The training cell skipped a family if any finished run of that family and seed existed,
  whatever recipe it used. The base mixed-precision run was such a run.
- The recipe gate compared three keys and a filename: patch size, learning rate, epochs,
  contrast and the SSIM weight could all change and still pass.
- `decide()` dropped the between-seed-variance condition when a family had one seed, and the
  preamble went on claiming all three conditions had been applied.
- Baseline reproduction passed vacuously: a stored row of NaNs compared zero values and
  reported `matched: True`.
- An interrupted run scored as `budget_completed: True` with no note, because the default was
  True when `results.json` was absent.
- The copy cell's summary counted a truncated `results.json` as finished.
- The skip counter's denominator was always 0: the history row stores `batches`, the epoch
  line read `train_batches`, so every epoch printed "skipped 5/0".
- The unpack cell took the newest zip anywhere on the Drive containing `run_baseline.py` and
  never recorded which one it used.
- The register's "the fixed code is here" checks were text greps that a comment satisfied.
- `scipy` was required by a notebook cell and in neither requirements file; the eval15
  disjointness guard warned and returned when the directory was missing; the Stage 3 metric
  cross-check warned up to 0.10 mAP before failing against a stated tolerance of 0.005; and
  two folders were named `lowlight-results` plus a backup, so restore and copy could pick
  different ones.

**Class.** A check that asks a weaker question than the claim it certifies. Every one of
these is the same defect as D15: a match on shape, a name or a default standing in for a
match on identity or on content.

**Cost.** A green suite that certified a cache shared between two models, a split check that
could not see a swap, and a recipe gate that could not see a changed recipe. Any of them
would have cost a GPU day and put a wrong number in the paper.

**Fix.** Each check now establishes what it claims. The cache fingerprint carries a hash of
the weights and a hash of the labels. The recipe gate compares the whole recipe as one
fingerprint (`src.config.recipe_fingerprint`), and a resume refuses a checkpoint from another
recipe or seed. Run selection matches on that recipe. The split check recomputes the split
from the stem set and the seed and compares the assignment, not the union. A comparison
requires a minimum number of non-NaN cells on both sides before it may pass. Completion is a
parseable, non-empty marker. The register imports the code and runs the fp16 SSIM test
instead of grepping. The eval15 guard and the metric cross-check fail rather than warn. The
results folder is named once, in the notebook's configuration cell, and no cell searches the
Drive for one. The unpack cell records the archive's name, size and sha256 in the cell's output and in
`outputs/archive_source.json`.

**Gate.** `tests/test_stage3.py` (two models never share a cache; a moved box discards it),
`tests/test_lol_split.py::test_a_swapped_pair_is_caught_by_the_check`,
`tests/test_run_selection.py` (another recipe is not resumed; a truncated results.json is not
a finished run), `tests/test_stage2.py` (a checkpoint of another recipe or seed is refused;
the epoch line prints its denominator; an interrupted run is not budget_completed; a missing
eval15 stops the run), `tests/test_preflight.py` (the recipe gate sees a changed contrast),
`tests/test_stats.py` (one seed is not evaluable; an all-NaN baseline row is not a
reproduction), `tests/test_crosscheck.py` (0.05 now fails), `tests/test_continue_notebook.py`
(the unpack records its archive, the register is behavioural, the training cell selects by
recipe, the copy cell marks its folder).

### D19. Two external arms, and one extension counted as if it were the dataset

This pass built the two external restoration arms (Zero-DCE and Retinexformer) behind the
same interface as the three in-house families, and then swept the class of defect D18
closed: anything that globs, counts or filters filenames by suffix, and any expected total
that also lives in a config.

**The arms.** `src/external.py` holds both adapters, the pinned checkpoint metadata and the
download that verifies size and sha256 before the first forward pass. The networks are
vendored unchanged from upstream (`src/vendor/`, hashes pinned in
`tests/test_external.py`), because a vendored file that has been edited is no longer a
reference. Four validations, and no row until all four pass:

1. frame-level equality with the method's own reference implementation on
   `tests/fixtures/external_frame.png` - 1e-6 for Zero-DCE, 1e-5 for Retinexformer, both
   measured at 0.0 with the published weights;
2. range and shape assertions that raise (a 0-255 frame, a 3-D frame, a 4-channel frame, a
   uint8 frame) instead of clipping;
3. determinism, two passes bit for bit;
4. a 37x53 frame, and a frame above the tiling core.

**The finding that changed a design.** Retinexformer's attention is over the whole frame, so
tiling it does not approximate the single pass: a tile is a different problem. The in-house
backbones are local, which is why the existing tiling is exact for them (measured: 0 levels
of 255 between tiled and single pass). `RestorerTransform` now refuses to tile a restorer
that declares `GLOBAL_CONTEXT = True`, rather than quietly measuring something else on the
frames above `stage3.max_restore_pixels`. Gate:
`tests/test_external.py::test_retinexformer_refuses_to_be_tiled_instead_of_measuring_something_else`,
and `::test_the_in_house_families_are_still_tileable` keeps the guard from narrowing the
three families it was not written for.

**Licences, corrected against the sources.** Zero-DCE is not MIT: the repository has no
LICENSE file and its README says the implementation is for non-commercial use only, under
Attribution-NonCommercial 4.0 - that covers the code and the published weights. The
Retinexformer repository is MIT (`LICENSE.txt`), and the Hugging Face repository that
publishes the checkpoints declares no licence of its own, so the code's MIT grant is the
basis for using the weights. Both statements are in the module docstring and the README,
and both belong in the paper's implementation section.

**The sweep.** Every hit of `glob(`, `rglob(`, `.suffix`, `.endswith(`, `iterdir(` in `src`,
`scripts`, `app` and `notebooks/colab_helpers.py` was checked against
`src/constants.py::IMAGE_EXTENSIONS` and `IGNORED_FILENAMES`, and every expected total was
checked against `configs/stage1.yaml`. Four were genuinely wrong and are fixed, each with a
test that fails on the old code:

1. **`src/preflight.py` split check listed the LOL low side with `.png` only.** The trainer
   splits `src.data.datamodule._list_images`, which takes every extension in
   `IMAGE_EXTENSIONS` case-insensitively. A second listing keyed on one spelling is the same
   defect as 4a, one directory over: it passes a tree of PNGs and fails a correct tree of
   JPGs without saying why. Gate:
   `tests/test_preflight.py::test_the_split_check_reads_the_image_list_the_trainer_reads`.
2. **`src/preflight.py` assumed the pair counts.**
   `expected_pairs.get("our485", 485)` checked 485 pairs whenever the config lost that key,
   so the gate would certify a number nobody chose. Missing keys now fail the gate and name
   the key. Gate: `::test_a_config_without_an_expected_pair_count_fails_instead_of_assuming_one`.
3. **The notebook's data cell counted ExDark with `rglob("*.jpg")`** and printed the result
   to the reader as "ExDark frames": 6,195 for a tree that holds 7,363. It now counts with
   `src.data.download.count_images`, the downloader's own function. Gate:
   `tests/test_continue_notebook.py::test_the_data_cell_counts_every_extension_and_takes_the_total_from_the_config`
   and `::test_the_counter_the_data_cell_uses_sees_every_extension`.
4. **The notebook's baseline cell hard-coded `EXPECTED_FRAMES = 2563`**, a second authority
   for `configs/stage1.yaml`'s `data.exdark.expected.test_images`. It now reads the config.
   Same gate.

Two authorities for one number, and nothing comparing them, is the general form of 1 and 4:
`verify.py` checks the tree against `src/constants.py` while `preflight.data_check` checks it
against the config, and both were right only because nobody had edited one. Gate:
`tests/test_verify.py::test_the_config_and_the_constants_state_the_same_exdark_totals`.

**Reported, not changed** (each is consistent with what the loader reads, or fails loudly):

- `src/data/download.py::count_annotation_files` uses a case-sensitive `rglob("*.txt")`, and
  `src/data/exdark_official.py` reads annotations with the same case-sensitive pattern. A
  `.TXT` annotation would be missed by both, the count would come up short, and the box gate
  would fail loudly against 23,710. Consistent, so nothing to fix.
- `src/data/verify.py::_image_files` and `src/datacard.py` already filter on
  `IMAGE_EXTENSIONS` and `IGNORED_FILENAMES`; `src/data/download.py::count_images`,
  `src/data/exdark_to_yolo.py` and `app/streamlit_app.py` do too. No change.
- `src/evaluate.py::build_ground_truth` builds its image-by-stem map from every file in the
  images directory, without the extension filter (`by_stem = {... if path.is_file()}`). Only
  stems that have a label are looked up, so a stray file changes nothing unless it collides
  with a real image's stem, and then the read fails loudly. It is the one place left where
  the filter is not applied; it cannot produce a wrong number today, so it is reported
  rather than changed.
- `src/manifest.py` derives its suffix set from the expected names, case-insensitively; the
  notebook's `.zip`/`.tar` checks are lower-cased; `scripts/make_lol_split.py` uses
  `_list_images`. No change.
- `scripts/run_stage3.py` and `src/stage3.py` glob run directories by name pattern
  (`*baseline*/results.csv`, `*_stage3`), which is identity by convention, not by content.
  That is the D18 item 1 area and it is already gated there.

### D20. A run that looked like it executed the new code and did not

Found by the Colab CPU proof. The unpack cell deletes the project and writes the new
tree under a live kernel, but Python had already imported ``src.preflight`` from the
previous tree, so the cached module kept running. The 4a failure printed the OLD message
while its traceback pointed at the NEW lines in ``src/preflight.py``. New file on disk,
old code in memory: anyone reading that output would conclude the fix did not work, and
the opposite conclusion - that a broken build is fine - is equally available.

**Fix.** ``notebooks/colab_helpers.py::invalidate_project_modules`` drops every module
that came from the project's tree and clears the caches. Matching is by name (``src`` and
``src.*``, which also catches namespace packages whose ``__file__`` is None) and by
location (anything whose ``__file__`` or ``__path__`` is under the project, which is how
``colab_helpers`` itself is imported, by top-level name from ``notebooks/``). It also
removes ``__pycache__`` under the project: CPython validates a cached ``.pyc`` from the
source's mtime and size, so a file replaced in the same second with the same byte count
is served from old bytecode - the same defect one layer down. The unpack cell calls it
at the moment the tree is replaced; the install cell then calls
``assert_loaded_from_project`` on ``src.preflight``, ``src.stage3``, ``src.external`` and
``src.data.download``, which imports each one, checks its ``__file__`` is inside the
project, and prints the path with a content hash, so the register line is evidence.

The proof lives in the install cell, not the unpack cell, on purpose: the four modules
need ``einops`` and the rest of the requirements, which are installed one cell later. A
proof that runs before the install would either fail on a missing dependency or skip a
module, and a proof that skips is not a proof.

**Gates.** ``tests/test_continue_notebook.py``::

- ``test_a_module_from_the_previous_tree_cannot_survive_the_unpack`` builds the exact
  situation in a subprocess - import a throwaway ``src.value``, replace the file on disk
  with the same byte count, show that a plain re-import still answers with the old value,
  then invalidate and require the new one. Verified to fail when the ``sys.modules`` drop
  is disabled (it reports ``old``), because a guard that does not bite is worse than none.
- ``test_the_register_refuses_a_module_loaded_from_outside_the_tree`` proves the proof can
  fail.
- ``test_the_unpack_cell_invalidates_and_the_install_cell_proves_the_loaded_code`` pins
  where the two steps live and that the proof covers all four modules.

**Swept, reported, not changed** - the same hazard elsewhere:

- ``colab_stage1.ipynb`` (cell 2) and ``kaggle_stage1.ipynb`` (cell 1) unpack the tree and
  then import ``colab_helpers``/``kaggle_helpers`` by top-level name in every later cell,
  with no invalidation. They never import ``src.*`` in the kernel (they run the scripts as
  subprocesses), so the blast radius is the helper module: re-running the unpack cell
  mid-session leaves the previous helper code live. The remedy is the same two lines and
  belongs in those cells the next time they are touched; they were not edited here,
  because they are Amir's proven Stage 1 path and could not be re-run in this pass.
- ``colab_helpers.PROJECT`` and ``REQUIREMENTS`` are bound at import time to
  ``/content/lowlight-restoration-detection``. If an archive carried a top-level folder,
  the notebook resolves the inner directory itself but the helper's default
  ``pip_install(requirements=REQUIREMENTS)`` would point at a path that does not exist.
  The notebook passes the project directory explicitly, so nothing uses that default
  today; it is a latent trap, not a live one.

### D21. The alpha dose response, and the two ways it would have lied

The sweep the audit asked for: show the detector `alpha * restored + (1 - alpha) * raw`
for alpha in `stage3.blend_alphas`, one row per alpha, so a binary "restoration helps or
destroys detection" becomes a curve. Built in `src/stage3.py` (`BlendTransform`,
`blend_label`, the alpha in `cache_fingerprint` and in `measure_row`), the `--blend` flag
in `scripts/run_stage3.py`, and the "Alpha dose response" section of the table.

Two ways it would have produced a plausible wrong table, both closed before the first row
exists:

1. **A blended row averaged into the family's mean.** `aggregate_table` grouped rows by
   `(model, family)`, so `ae(seed=0,alpha=0.5)` and `ae(seed=0)` would have been averaged
   into one headline number - the dose response folded into the result it is supposed to
   explain. The grouping key now carries the alpha, the headline table takes alpha 1.0
   only, and the curve gets its own section. Gate:
   `tests/test_alpha_blend.py::test_a_blended_row_is_not_folded_into_the_family_mean`,
   which fails on the old key.
2. **A shared cache between two alphas.** Two alphas on one checkpoint are two pixel
   paths; one cache directory would have served one row's detections to the other, and the
   second row would have been the first row wearing a different name. The fingerprint now
   carries `blend_alpha`, the row directory carries `__alpha0.5`, and the row name carries
   the alpha. Gate: `::test_each_alpha_gets_its_own_cache` and
   `::test_each_alpha_gets_its_own_row_directory`.

Three properties are pinned because they are what make the rows readable at all:
`alpha 1.0` is the plain row bit for bit and keeps the plain name
(`::test_alpha_one_is_the_plain_row_bit_for_bit`); `alpha 0` is refused everywhere, since
that row is the baseline (`::test_alpha_zero_is_refused_because_that_row_is_the_baseline`
and the config's `(0, 1]` check); and every row records `blend_changed_frames`, the frames
the detector saw changed at all, which is the effective n the table prints
(`::test_a_frame_the_restorer_left_alone_is_not_counted_as_changed`).

**No slope is reported from this curve.** Four chosen alphas are four fixed points; a
slope across them describes these rows and estimates nothing. The table says so in the
section itself.

### D22. The statistics, made checkable: effective n, Holm coverage, and three refusals

The rebuild's first half. Every change is a number that used to be quotable without the
thing it depends on being quotable beside it.

1. **Effective n.** The signed-rank drops zero differences, and a restorer that leaves a
   frame unchanged produces exactly those, so the n beside a p-value is not the split size.
   `PairedTest` now carries `effective_n`, `dropped_zeros` and `dropped_non_finite`, the
   table prints them in a `used` column, and `sentence()` names them. Gate:
   `tests/test_stats.py::test_the_effective_n_is_the_pairs_the_test_used_not_the_split`.
2. **Holm coverage.** Every adjusted p-value now carries `holm_tests`, the size of the
   family it was adjusted across, and the report prints "This table contributes N tests to
   the Holm correction, adjusted across those N". The correction can be counted against the
   table instead of trusted. Gate:
   `::test_every_adjusted_p_carries_the_size_of_the_correction` and
   `::test_the_report_prints_the_holm_coverage_and_names_the_estimand`.
3. **The interval's estimand is named.** The paired interval is a bootstrap over the mean
   per-image difference, which is the per-image estimand; the table now says so and says it
   is not an interval for the change in the dataset's mAP. The dataset-level interval for
   the headline drop is **not built yet** (see the note at the end).
4. **The between-seed condition is compared against the standard deviation, not the
   variance.** The literal reading of the proposal's "larger than the variance between
   seeds" compared a difference to a squared spread, which accepts differences far inside
   the seed-to-seed noise. Both numbers are still reported. Gate:
   `::test_the_seed_rule_compares_against_the_standard_deviation_not_the_variance`, which
   uses seed means whose variance is 0.01 and whose SD is 0.1 around a difference of 0.05 -
   the case the old rule passed and the new one refuses.
5. **Two refusals, because a number with a footnote is not a result.** A row whose paired
   values are not finite (an image with no ground truth has no AP) is refused with
   "not evaluable: non-finite per-image values" instead of an interval around a NaN mean. A
   row whose differences are constant - including all-zero - is refused with "not evaluable:
   no variance in the differences": a signed-rank on zero variance has nothing to rank, and
   its p-value would describe the sample size. The constant test is a tolerance (1e-12 on
   the range) because a constant shift arrives as float noise, not exact equality. Refused
   rows print "-" in the estimate cells, never "+nan". Gates:
   `::test_a_row_with_a_non_finite_value_is_refused_instead_of_averaged_around`,
   `::test_an_identical_row_is_refused_rather_than_called_not_supported`,
   `::test_a_constant_shift_is_refused_too`,
   `::test_a_refused_row_prints_no_number_in_the_table`.

**One existing gate was changed on purpose, and this is the record of it.**
`test_no_difference_is_not_supported` asserted "not supported: interval includes zero" for a
row with identical values on both sides. That wording conflated two different claims: "we
found no difference" and "this comparison cannot answer the question". A row with zero
variance is the second. The verdict is now "not evaluable: no variance in the differences",
the test is renamed `test_an_identical_row_is_refused_rather_than_called_not_supported`, and
it asserts the new verdict, that no p-value exists, and the sentence that explains why. The
change was reviewed and approved as a deliberate verdict change; it is not a loosened test,
and nobody should later read it as one.

**Still owed:** the dataset-level interval for the headline drop (it needs a bootstrap that
re-scores resampled records, which is a different quantity from the per-image interval), and
the image-level transfer coefficient and Spearman with BRISQUE pinned by implementation and
version plus a known-value test, LPIPS-delta labelled as amount of change. Neither is
started; both are named in HANDOFF.md.

### D23. The dataset-level interval, for the estimand the headline claims

The headline sentence of the paper is "restoring the frame changes the dataset's mAP by
X". The interval that used to sit beside it came from the paired test, which is a bootstrap
over the **mean per-image difference**. That is a different quantity: mAP is a mean of
per-class APs computed from pooled detections, not a mean of per-image scores. The two are
close, and "close" is exactly the kind of thing a viva finds.

`src/stats.py::dataset_level_difference` computes the interval the headline needs: it draws
a bootstrap resample of images, recomputes mAP@0.5 for **both** arms on that same resample,
takes the difference, and reports the percentile interval of those differences. The shared
draw is what keeps the comparison paired. `scripts/run_stats.py` prints it in its own section,
"The headline drop, dataset level", labelled as the change in the dataset's mAP and
explicitly not the mean per-image difference, with `--no-dataset-level` to skip it (it costs
about two row bootstraps per comparison).

Three properties are gated, because each is a way the number could be wrong:

* the point estimate is the difference of the two rows' own mAPs, and the interval contains
  it (`tests/test_stats.py::test_the_dataset_level_interval_is_for_the_change_in_map_not_the_mean_image`);
* identical rows give a difference of exactly zero and a zero-width interval, so nothing is
  manufactured from a resample of a row against itself
  (`::test_identical_rows_give_a_zero_difference_and_a_zero_interval`);
* the two arms must hold the same images **in the same order**, because position is what
  pairs them; a different order is refused rather than compared
  (`::test_the_dataset_level_interval_refuses_rows_in_a_different_order`, verified to fail
  when the guard is disabled). Rows of different lengths are refused too.

Also gated: the bootstrap is reproducible from its seed
(`::test_the_dataset_level_bootstrap_is_reproducible_from_its_seed`), and the report prints
the section with its label, or says "Not computed ... the per-image tables above are not a
substitute for it" when the run holds no per-image records
(`::test_the_report_prints_the_dataset_level_drop_as_its_own_quantity`,
`::test_the_report_says_so_when_there_is_no_dataset_level_interval`).

**Still owed:** BRISQUE pinned by implementation and version with a known-value test, the
second implementation (piq) and the rank correlation between the two over a sample, and the
image-level transfer coefficient and Spearman at n = 2,557.

### D24. The primary quality axis, pinned to an implementation and a number

BRISQUE is the x-axis the transfer coefficient is read against, so "which implementation"
is part of the result. `src/quality.py` calls the reference implementation and nothing else:

* `opencv-contrib-python==4.14.0.94` in `requirements.txt`, and
  `opencv-contrib-python-headless==4.14.0.94` in `requirements-colab.txt`. `cv2.quality` is
  contrib-only, so the plain wheels - which the project pinned before this - had no BRISQUE
  at all.
* the two model files from `opencv_contrib` 4.x, downloaded at run time through the same
  verify-then-cache path as the external weights
  (`src/external.fetch_weights`): `brisque_model_live.yml`, 567,815 B,
  sha256 `4c44c7ee...e2782ff4`; `brisque_range_live.yml`, 1,356 B, sha256
  `a18427f4...1f914a9c`. Never committed.

**The known-value test is a known value, not a smoke test.**
`tests/test_quality.py::test_the_known_value_is_reproduced_exactly` asserts, with `abs=0.0`,
that the pinned build and the pinned model files return **24.360801696777344** on
`tests/fixtures/external_frame.png` and **44.29161071777344** on the same frame at half
brightness. A version bump that moves either number fails the suite rather than the paper.
`::test_a_worse_frame_scores_worse` pins the ordering claim the axis needs on its own.

**The install path had to change with it, and this is the part that could have broken a
session.** The Colab helper `install_opencv_headless` deliberately reinstalls the pinned
headless wheel last so exactly one OpenCV survives (ultralytics drags `opencv-python` back
in). Left alone, it would have replaced the contrib wheel with the plain one and removed
`cv2.quality` from an environment that had it - a quality axis that disappears halfway
through a session. It now installs `opencv-contrib-python-headless` and clears all four
distributions first; `tests/test_kaggle_helpers.py` pins the requirement line and now also
asserts that the plain headless wheel is absent.

**Stated limitation, recorded here so it cannot become a footnote.** BRISQUE is computed on
luma (`cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`, the reference recipe), so a restorer's
colour cast does not enter the primary axis. That is small for the in-house families and
large for the external arms, which are exactly the methods that shift colour while
brightening. Any claim about the external arms carries it. `::test_the_axis_is_computed_on_luma_and_the_conversion_is_the_reference_one`
pins the conversion: a pure colour change that leaves luma untouched does not move the score.

**The second implementation is used for the ordering only.**
`compare_orderings` computes `piq`'s BRISQUE on the same frames and reports the Spearman
between the two orderings with its n. The scales differ and are not compared; a slope is read
off the ordering, so a disagreement is a property of the metric. Neither implementation is
treated as correct when they disagree, and `agrees_in_sign` is part of the returned record.
On the four fixture frames (full, 75%, 50%, 25% brightness) the two order them identically,
rho = 1.0. `piq` is pinned (0.8.0) but it downloads its own SVM weights on first use, into the
torch hub cache, so its score depends on a file this project does not pin - another reason it
is never quoted as a score.

**Why the probe said 46.5042 and the pin says 44.2916 (asked for explicitly).** The two
numbers are the same frame, darkened the same amount, differing in *where the rounding
happens*.

* The probe darkened the frame **after** converting to greyscale and kept it in **float32**:
  `cv2.cvtColor(frame, COLOR_BGR2GRAY).astype(float32) * 0.5`. Multiplying in float keeps
  the fractional intensity, so 0.5 of an even value is exact and no information is lost
  before the score is computed.
* The pin darkens the **BGR uint8** frame first and lets the conversion happen afterwards:
  `(frame.astype(float32) * 0.5).round().astype(uint8)` then `cvtColor(..., BGR2GRAY)`.
  Rounding to uint8 **before** the luma conversion quantises each channel, and the
  conversion then averages three quantisation errors instead of one exact value.

The reference recipe takes a `uint8` frame; the probe never did. So 44.2916 is the score of a
uint8 frame that the reference implementation was given, and 46.5042 is the score of a
float32 array the reference implementation was never meant to see. The probe was not wrong
about BRISQUE, it was measuring a frame the pipeline cannot produce: `src.quality.luma`
returns a uint8 luma plane and every score the project reports comes from that path. Both
numbers are pinned by `tests/test_quality.py` so the distinction cannot be lost: the float32
route is pinned at 46.50420379638672 and the uint8 route at 44.29161071777344, and
`::test_the_score_depends_on_where_the_rounding_happens` says in its docstring why both exist.

**The failure message is actionable.** `_assert_pinned` prints the measured value, the
expected value, the difference, the implementation version and the two model-file hashes, and
names the three causes in the order they are likely: a different OpenCV build, a different
model file, or a change to the conversion. A bare "assert 44.29 == 41.7" leaves the reader to
work out which of those moved.

**Not yet wired:** the axis is not in the Stage 4 report. The per-image BRISQUE of a restored
frame needs the frame, and Stage 3 does not keep restored frames on disk; the design for that
is in HANDOFF.md (an observer on the per-image detection loop, quality stored per image id
beside the chunks). D25 builds it.

### D25. The quality axis reaches the report, at image level, paired by identity

D24 pinned the axis. This entry is what makes it a number in the paper rather than a module
with tests.

**Stage 3 measures quality per frame through an observer.**
`src.evaluate._predict_records` gained `observer: Callable[[str, np.ndarray, np.ndarray],
None] | None = None`, called as `observer(image_id, raw, restored)` **only in the transform
branch**, where both frames are in hand. The default is `None`, so every existing caller
(Stage 1's baseline scoring, the baseline rows) is byte-for-byte the code it was.
`src.stage3.QualityObserver` collects `{image id: {"raw": score, "restored": score}}` and any
failures, and `measure_row(..., measure_quality=True)` writes `quality.json` into the row
directory beside the chunks and puts four fields on the row: `quality_axis` (`brisque`),
`quality_images`, `quality_failures`, `quality_file`. A frame that cannot be scored is
recorded as a failure with its id, not skipped silently; the coefficient then refuses rather
than fitting on the frames that happened to work.

**The cache was invalidated deliberately, and it was free.** `cache_fingerprint` now carries
`quality_axis` (`"brisque"` or `"none"`), so a chunk written before the axis existed is
discarded rather than served to a row that now carries scores. It was free **precisely
because no real amp-off row exists yet**: nothing in the wild has a cache whose frames were
never scored, so no measurement is thrown away. From now on, turning the axis on or off
changes the fingerprint and costs a re-detection, which is the correct trade - the
alternative is a row whose `quality.json` is missing or partial while its detections look
complete.

For the same reason a chunk is **not reused when an observer is given**
(`collect_records(..., observer=...)`): a cache hit returns detections without loading the
frames the observer needs, so the row would carry a quality file for whichever chunks were
computed and none for the rest, and would look complete. The log says so when it happens. A
missing `quality.json` next to a row is still a warning in `scripts/run_stats.py` and the row
is excluded from the coefficient by name, never with an imputed axis.

**Two defects were found by writing the tests, both in the "silently wrong" class.**
`collect_records` did not accept `observer` at all, so `measure_row` would have raised
`TypeError` on the first real run while every existing test passed - the parameter was
threaded into `measure_row` and nowhere below it. And the observer was handed
`image_paths[index].name` (`000001.jpg`) while the record is keyed by `.stem` (`000001`): the
quality file would have described no record, and `image_level_transfer` would have refused it
as "a file from another run's frames" - the right refusal for the wrong reason, and a
permanently broken axis nobody could have diagnosed from the message. Both are fixed, and
`::test_the_quality_file_is_keyed_by_the_same_id_the_record_has` asserts the two id spaces
are one.

**The coefficient is computed where the claim is made.** `src.stats.image_level_transfer`
regresses the per-image change in AP on the per-image change in BRISQUE, paired **by image
id**: the quality file is a dict keyed by id, so a reordered file cannot pair one frame's
quality with another frame's detection, and an id in the quality file that the records do not
have **raises** ("that file describes a different run's frames") rather than dropping the odd
row. Missing ids for records that exist are refused with a note naming the count, because a
slope over the images that happened to have a score is a slope for a subset nobody chose.
`n_paired`, `paired_by` and `quality_axis` travel with the result, and
`scripts/run_stats.py` prints them in their own section ("The quality axis, image level"),
including the refusal text when there is no number. The section prints "Not computed" when no
row carried a `quality.json`, so a missing axis is visible rather than absent.

**Tests** (`tests/test_stats.py`, `tests/test_stage3.py`): the
slope is recovered on synthetic data (200 images, known 2/100 slope, inside 15%); a quality
file from another run raises; ten missing ids refuse with the count; repeated ids raise; the
report prints a reported row, a refused row and the not-computed text. The Stage 3 side, with
a stubbed metric so it needs no model files: the quality file's keys are the records' ids, an
identity restorer scores raw and restored the same, `measure_quality=False` writes no file, a
frame that cannot be scored is counted and kept as a failure with its reason, and the
fingerprint differs between an axis-on and an axis-off row.

### D26. The secondary axis, and what it means when the two disagree

D25 put the quality axis at image level. This entry adds the second reading the proposal asks
for, and the comparison between them.

**The secondary axis is an amount of change, and it is stored apart from the scores.**
`QualityObserver` now also records `change[image id] = LPIPS(raw, restored)`, written to
`quality.json` under `change` with `change_axis: "lpips-delta"` - never merged into `rows`,
because a BRISQUE score and a LPIPS distance are different quantities and a dict that held
both under one name would eventually be regressed as one. LPIPS says how far the restorer
moved the picture. A large value is neither good nor bad on its own, and nothing in this tree
reads it as a quality score.

`lpips` is pinned (0.1.4) but it is a second heavyweight dependency, so the observer builds
the network once and, when it cannot, records a per-frame failure and leaves the axis absent.
`row["quality_change_images"]` is 0 and `quality_change_failures` counts the frames.
`::test_a_missing_lpips_is_recorded_not_turned_into_zero` pins it: an amount of change that
quietly became zero would be worse than a missing one.

**One pairing function, two axes.** `image_level_transfer` gained `x_of` (how to read the x
value out of one entry) and `axis` (the name printed in the record). The default is
`restored - raw` (since D40: `raw - restored`, the improvement); the secondary axis passes
`lambda entry: entry["change_lpips"]`. The identity checks, the refusals and the bootstrap are
the same code for both, so the two axes cannot drift apart in how they pair images. The axis
name travels with the slope, so a LPIPS number cannot appear under a BRISQUE heading.

**Superseded by D41.** The check described below was removed: comparing the signs of a signed
quality axis and an unsigned amount-of-change axis produced a verdict that tracked the direction
of the effect rather than transfer. The text is kept as the record of what was built and why it
did not survive.

**The sign check is a comparison, not a verdict.** `two_axis_sign_check` returns
`{primary_slope, secondary_slope, agree, note}` where `agree` is `True`, `False`, or `None`
when either slope is missing. `None` is deliberately not `True`: an axis that was never
measured has not agreed with anything, and
`::test_a_missing_axis_is_not_agreement` held that line (it went with the check in D41).

The report prints one paragraph per comparison, and all three branches open with the same
sentence so the reader can tell what was compared before learning the answer:

* **agree:** "Agreement about the sign is consistent with the restorer's change carrying
  through to detection, and it does not establish that: the two axes are correlated by
  construction, because a restorer that moves a frame further will usually move its BRISQUE as
  well."
* **disagree:** "Disagreement about the sign means the coefficient is not identified by these
  data: the frame changing more and the frame being worse are different quantities, so which
  way the slope points depends on which of them is taken as the axis. The primary axis is the
  one the proposal names, and a disagreement is reported as a disagreement rather than settled
  by keeping whichever axis suits the argument."
* **one missing:** "With one slope missing there is nothing to compare, which is neither
  agreement nor disagreement."

`::test_the_report_says_the_same_thing_whether_the_axes_agree_or_not` asserted the shared
opening in all three and that each branch carried its own claim; it went with the check in
D41, and `::test_the_report_does_not_read_the_two_axes_as_agreeing_about_transfer` is what
holds the line now.

**Still not measured.** No row here has a real BRISQUE or LPIPS score, so both axes and the
comparison between them have only been exercised on stubs and synthetic data. The wiring is
complete and the numbers are not.

### D27. One working size, and why the baselines have to be re-measured with it

Amir's decision, twice and unprompted: downscale the frame, never crop it. A single
documented working size satisfies both statements, so `stage3.working_size` is **640**, the
detector's own `imgsz`.

**The size comes from the distribution, and the distribution is printed.** `src.preflight`
now reads every image header and reports a dimension histogram in the data line
(`640x480 x2400, 1024x768 x94, ...; largest long side 4320 px`), then applies one documented
rule to it - `recommended_working_size`: take the **modal long side**, round it **up** to a
multiple of 32, clamp to `[640, 2048]` - and **fails the data gate** when
`stage3.working_size` is 0, disagrees with that recommendation, or exceeds 2048. The number in
the config is therefore checkable against the run output, and a run cannot start on a size the
split does not support.

**Why 2048 is the clamp: arithmetic, not preference.** A frame whose long side is at most 2048
has an area of at most 2048^2 = 4,194,304 px, which is exactly `stage3.max_restore_pixels`. At
any working size the rule can return, **no frame lands above the restore budget** and the
tiling path cannot be reached - which is what also removes the above-budget problem for
Retinexformer, whose `GLOBAL_CONTEXT` design refuses tiling in the first place.
`::test_no_frame_can_be_above_the_restore_budget_at_the_recommended_size` pins the identity and
the bound, and **the bound is enforced at the config gate, not only by the rule that recommends
a size**: the data gate fails when `stage3.working_size` exceeds 2048 whatever the histogram
says, so a hand-edited config cannot walk past the arithmetic. None of this has been measured on the real split: the histogram prints on Amir's
first preflight, and if the modal long side is not 640 the gate fails and names the size it
expects instead. 640 is the current value because it is the detector's `imgsz` and ExDark's
known majority; the histogram is what will confirm or replace it.

**What each row records.** `working_size`, `frames_downscaled`, `frames_kept_at_size` (frames
already at or below it, left untouched) and `largest_source_area_px`, on restored rows and
baseline rows alike. The Stage 4 report prints them in one Frame geometry paragraph.

**The working size is not the network's input size, and both are recorded.** Read from the
pinned `ultralytics==8.4.233` source rather than from memory: our predict call passes `imgsz`,
`conf`, `iou`, `device` and `max_det` and nothing else, so `rect` keeps its default `False`.
`BasePredictor.pre_transform` builds `LetterBox(imgsz, auto=same_shapes and args.rect and ...,
stride=...)` and does not pass `scaleup`, which keeps its default `True`; interpolation is
`INTER_LINEAR`, the padding value is 114, centred. So `auto` is False and every frame is resized
by `r = min(640/h, 640/w)` with no clamp, then padded to a square 640x640. A 640x480 frame gets
`r = 1.0`: no resize at all, 80 px of padding top and bottom. A 1920x1080 frame that our rule
made 640x360 also gets `r = 1.0`. The same frame at native size gets `r = 0.333`, which produces
the identical 640x360 content: our downscale composes with the letterbox instead of fighting it,
and for large frames it changes which stage resamples and how many times, not what the network
sees. Every row therefore carries `working_size` **and** `network_input_imgsz`, and the report
prints both, because a reader comparing our 640 with a paper's 640 is otherwise comparing a
preprocessing size with a network input.

**The lower clamp is 640 for that reason.** With `scaleup` on, a working size below `imgsz`
would be downscaled here and upscaled straight back by the detector, which is the invented-pixel
path the rule exists to avoid, plus a resample of detail lost for nothing. The config gate
refuses any value in `1..639` and its message says why, and `recommended_working_size` clamps at
640 rather than 320.

**Instance areas, counted the way the published numbers are.**
`src.preflight.instance_area_counts` reads the split's YOLO labels, scales each box to the
working size, and reports COCO's buckets (`<1024`, `<9216`, `>=9216` px) **and** the project's
own strata bins (`<5%`, `<15%` of the frame), labelled separately because they are different
partitions of the same objects. Both go in the data line beside the dimension histogram, so our
counts and the published 570/2,529/4,018 become directly comparable on the first run that has
the data. Our Stage 3 row already records `instances = 7,117`, matching the published total
exactly; the buckets are the part that could not be checked here, and now will be.

**The geometry question, answered rather than assumed.** If the restored frames are downscaled
and the baseline rows stay at native size, a restored-versus-baseline difference is a
difference of geometry *and* of treatment, and no number in that table can be attributed to
the treatment. The option that avoids it is not "geometry does not enter" - it is that the
same resize is applied to **every arm, including the baselines**, which means the existing
baseline rows are superseded and must be re-measured. They are re-measured by
`scripts/run_stage3.py --baseline-only` at the same working size, which is one pass and is
already automated. That is the resolution, and it costs a baseline pass; nothing here pretends
otherwise.

Two things follow, and both are enforced rather than documented:

* `cache_fingerprint` and `baseline_fingerprint` both carry `working_size`, so a chunk computed
  at native size is discarded rather than served to a row that now works at 640.
* `require_same_geometry(rows)` raises when the rows handed to the statistics disagree, and
  `scripts/run_stats.py` stops with that message before it computes anything. A mixed table
  cannot be produced by accident.

**The mechanism.** `src.evaluate.unify_frame(frame, working_size)` returns the frame and the
factor it applied: it downscales so the long side is at most `working_size` with
`INTER_AREA` (the correct filter for shrinking), **never crops**, and **never upscales** - a
frame already smaller is left alone, because inventing pixels before restoration would be a
different experiment and the detector's letterbox treats small frames the same way in every
arm. `_predict_records` applies it before preprocessing or restoration, and scales that
image's ground-truth boxes by the same factor, so predictions and labels stay in one
coordinate frame. A record whose boxes stayed at native size while the frame shrank would
score every prediction against the wrong region and still produce plausible numbers;
`::test_the_boxes_are_scaled_with_the_frame` is that case.

**What every row records, and what the report prints.** `working_size`, `frames_downscaled`
and `largest_source_area_px` on the row; the Stage 4 report opens with a **Frame geometry**
paragraph naming the size, how many frames were downscaled, the largest source frame, and
that nothing was cropped or upscaled. A row that does not carry the size is read as native
(`0`), which is what every Stage 1 row is.

**Cost, stated.** Restoration now runs on a 640-long-side frame instead of native, so the
14 MP frames that used to be tiled are ordinary small frames and the tiling path stops
triggering. `stage3.max_restore_pixels` and the tiling code stay for the case where the
working size is raised again; they are not the path the grid will take.

### D28. The external arms in Stage 3: published weights, licence on the row, amp off

`scripts/run_stage3.py --external zero_dce retinexformer` measures the published arms through
the same loop as the trained families. What is different, and why:

* **The checkpoint record is marked `published`.** `src.stage3.published_checkpoint(family)`
  builds a `RestorationCheckpoint` from `src.external.EXTERNAL_WEIGHTS`: the pinned sha256 is
  the weights hash (so the cache is keyed on the real weights), `which="published"`, and
  `published=True` with the licence verbatim. The seed is `0` by convention and the row says
  `published: true`, so nobody reads that zero as a training draw.
* **The licence travels with the row.** Zero-DCE's code and weights are CC BY-NC 4.0;
  Retinexformer's code is MIT and its checkpoint repository declares no licence. Both strings
  are on every row (`licence`), because reporting the Zero-DCE arm without its condition is
  not something a later reader could fix.
* **amp is forced off for a published arm**, whatever `stage3.amp` says, and the log line
  says so. The fp16 path was this project's trainer's defect; a model that was never trained
  here has no such history and no reason to be run through the same half-precision pass.
* The row already records `amp`, so the report can show which arm ran in which precision.

**Not verified.** Neither arm has been measured: there is no GPU here and no dataset. What is
proven is the record, the fingerprint separation from a trained family, the licence and the
flag reaching the loop; `::test_a_published_arm_is_marked_published_and_carries_its_licence`
and `::test_a_published_arm_cannot_share_a_cache_with_a_trained_one` are the gates.

### D29. A cell that used `json` without importing it, and the check that would have caught it

**Symptom.** The Colab run died with `NameError: name 'json' is not defined` in the unpack
cell, *after* the tree had been replaced and the archive hash printed. So the session looked
like it had worked, and the record of which archive it ran from was the thing that failed.

**Root cause.** The cell's import line was `import hashlib, shutil, sys, urllib.request,
zipfile`, and the archive record at the bottom of the cell called `json.dumps`. Nothing in
the tree compiles cells in a way that would notice: `compile()` succeeds, because a missing
import is a runtime error, not a syntax error. `tests/test_notebooks.py` only compiled the
cells.

**Fix, two parts.**

1. `json` is imported, and the record write is wrapped: the `ARCHIVE` dict is printed
   regardless, and a failed write prints three loud lines saying the record was NOT written
   and to copy the printed dict into `outputs/archive_source.json` by hand. The tree is
   already unpacked at that point, so taking the cell down with an `OSError` would lose the
   record instead of surfacing it.
2. `tests/test_notebooks.py::test_every_cell_imports_every_name_it_uses` is a static check
   over every code cell of all three notebooks, in order: names used, minus names bound in
   this cell or any earlier one, minus builtins. A name bound in an earlier cell counts,
   because that is how a notebook runs. Cell magics (`%%writefile`) are skipped, because their
   body is a separate program. A wildcard import stops the check at that point (`break`, not
   `return`: an early return discards the findings already collected, which is how the first
   version of this test passed on a notebook that used `json` without importing it).

**Verified that the check bites.** Removing `json` from the import in a copy of the notebook
makes the test fail with `colab_continue.ipynb uses names it never imports: cell 4: json`.
Without that mutation the check would be another test that certifies nothing.

**No linter was available**: `ruff`, `pyflakes`, `flake8` and `pylint` are all absent from
this environment, and no network install was attempted. The AST check above is narrower than
pyflakes, and a green run is not a full static check: **it cannot see a name bound only inside
a function and used at module level**, because it treats every binding anywhere in a cell as
available to that cell. That limit is stated here rather than implied away.

**Notebook pushed on its own** (the zip was deliberately left untouched this pass, because a
Colab run was in flight): sha256 `f990afed9d7dbd889669a8bcc1344a2777177e3147549fb0bc854322f356ab79`,
48,077 B, 30 cells. Only cell 4's source changed; the Drive copy's cell ids and the failed
run's outputs are not carried into the pushed file.

### D30. What the classical baselines can and cannot be said to show

This entry exists so the sentence survives the paper. Measured deltas on the withdrawn
checkpoint, mAP@0.5, both detectors: CLAHE -0.009, gamma -0.022. The one published study that
ran restorer seeds reports a between-seed standard deviation of 0.004-0.011 mAP@0.5. The deltas
are of the same order as that variance.

The honest sentence, and the only one to use: **the classical baselines' effect is of the same
order as the variance a differently-initialised restorer would introduce, so this design cannot
resolve it either way.** Not "classical enhancement does not help": that is a claim about CLAHE
and gamma, and the design has no seed of either to vary, because both are deterministic. A
statement that cannot be wrong is not a result, and a reader who sees "does not help" in a table
will not go looking for the caveat.

What the design can say: the paired per-image interval on each delta, which is about frames and
not about training runs, and the comparison against the restorer between-seed SD as the yardstick
for resolution. The one-seed consequences list becomes the limitations section almost verbatim.

### D31. The data gate counted the annotation folder as dataset frames

**Symptom.** None yet on a real tree, which is why it survived: the tests built a flat ExDark
root, so a root-scoped count looked correct in every one of them.

**Root cause.** `data_check` counted `count_images(root/"exdark")`, took its extension
breakdown from the same directory, ran the decode check over it and built the dimension
histogram from it. The raw ExDark root holds `JPEGImages/` **and** the authors' annotations,
and that folder carries pictures of its own - `annotations.png` at its top, plus whatever the
archive includes beside the labels. A suffix test counts those as dataset frames, so a correct
tree would have read 7,364 against an expected 7,363 and the gate would have failed with a
message pointing at the download.

**Fix.** `exdark_images_root(root)` returns `root/"JPEGImages"` when it exists and the root
otherwise, so a tree extracted before that layout still gets a number instead of a zero. The
count, the extension breakdown, the decode check and the dimension histogram all use it.
The fixture now builds the real layout - `JPEGImages/<class>/` beside `annotations/<class>/`
with a stray `annotations.png` at the top - so
`::test_the_annotation_folders_own_picture_is_not_a_dataset_frame` fails if any of the four
looks at the root again. That is the case the old tests could not have caught: a fixture that
is simpler than the field certifies a gate that is simpler than the field.

**The official annotation archive is pinned by value, not only by use.**
`::test_the_official_annotation_archive_is_pinned_by_md5_and_size` asserts both configured
copies carry the published md5 and byte size (Universiti Malaya deposit `60b99899...`, 4,222,610
B; the authors' Google Drive zip `d5d477a6...`, 5,080,194 B). `download_official_annotations`
already compares both before using the file; pinning the values means a config edit that
swapped in an unpinned URL fails the suite rather than a download in a session.

**What is still not covered, and cannot be here.**
`data.exdark.annotations_source: auto` prefers the official archive and falls back to the
mirror's COCO files. The suite only exercises the official-archive path when that archive is
reachable, which it is not from a test run without network: the download and its md5
comparison are covered by a synthetic archive, and the real archive is covered only when
somebody runs the downloader in a session that can reach the deposit. So "the official
annotations were used" is evidenced by the run's own log and the archive's md5, not by the
test suite.

### D32. The audit's P0 findings, and what each one would have cost

An independent audit of `8eaa880b` found ten things. These are the four that would have cost
the grid night, fixed with a test each.

**Stage 4 raised `KeyError: 'ap50'` on every run with a quality file.** `per_image_scores`
returns `map50` and `map50_95`; the image-level branch indexed `ap50`, and Python evaluates the
arguments eagerly, so it raised even with an empty quality file - after the dataset-level loop
and before any table was written. The whole grid would have ended in a one-word traceback. Both
sites now use `map50`, and a test asserts the keys the branch indexes are exactly the keys
`per_image_scores` returns, which is the wiring the old suite never reached.

**The dataset-level interval was about thirty times too narrow.** `dataset_level_difference`
draws bootstrap replicates - each one a recomputed mAP difference on a resampled image set - and
then passed them to `bootstrap_interval`, which resamples its input and reports percentiles of
the *mean of the replicates*. That width shrinks like 1/sqrt(iterations), so at 1,000 iterations
it was roughly 0.005 where the percentile interval on the same replicates is 0.149. Every
interval excluded zero, including deltas the documents themselves call below the resolution of
the experiment. `percentile_interval` now returns the percentiles of the replicates themselves,
and the test simulates replicates with a known sampling SD and asserts the width is about
2 x 1.96 x SD - which the old path fails by a factor of ten.

**Resumption was broken in three places.** The resume check built its cache fingerprint without
the quality axis, so it computed `"none"` while `row.json` stored `"brisque"` and `_cached_row`
never returned a finished row. Chunk reuse was refused outright whenever an observer was
present, so an interrupted row recomputed every chunk it had. And the restore cell brought back
only the Stage 1 baseline records, never the Stage 2 run directories, so a session that died
after training retrained all three families from epoch 0. Now: the fingerprint carries the axis;
each chunk writes a `chunk_*.quality.json` sidecar and a chunk is reused when that sidecar
exists (and recomputed when it does not, with the reason logged); and `restore_stage2_runs`
copies trained runs back from the Drive, restoring only a directory that holds its own
`config.yaml` and a checkpoint, naming the ones that died before saving.

**The baseline reproduction gate pointed at the wrong cause.** Its message sent a reader to check
labels, preprocessing and weights, while the likeliest difference is that the recomputed row was
measured at `stage3.working_size` and the Stage 1 row at native size. The message now names that
first, with the working size and the number of resized frames. The comparison itself is
unchanged: settling it is a `--baseline-only` run, which has not been possible here (no GPU, no
dataset).

### D33. The audit's P1 findings: wiring, a p-value no sample can reach, Holm's scope, alpha rows

**The frame-geometry guard could not fire.** It read `working_size` from `results.csv` and
`baseline_reproduction.csv`, and neither had the column: `RESULT_COLUMNS` did not list it, so
`result_frame` dropped the field even though `row.json` carried it. Every row read as 0,
`require_same_geometry` passed, and the report printed "every row was measured at native frame
size" for a run at 640. `GEOMETRY_COLUMNS` are now in `RESULT_COLUMNS` and `with_geometry`
stamps them onto the frame written to the CSV, for restored rows and baseline rows alike. The
test writes a stamped frame to disk, reads it back and asserts the numbers survive, which is
the wiring the earlier test (of `require_same_geometry` alone) never touched.

**Spearman reported p = 0.0 whenever the ranks agreed perfectly.** The t approximation returns
0 for |rho| = 1, and no finite sample can attain it: with n pairs the smallest attainable
two-sided p is 2/n!. At n = 3 that is 0.333, so the old code printed a p-value orders of
magnitude below what three pairs can produce. The function now floors the p at 2/n! and names
it as the floor, and below five pairs it reports the correlation with its n and no p at all.
On a one-seed grid the seed-level correlation is refused outright with the reason, like the
seed-level coefficient.

**Holm covered one table while the report claimed all of them.** `compare_grid` corrects within
its own grid - one metric for one detector - and the report prints several tables side by side
for a reader to compare across. `correct_across_tables` now applies one correction over every
test that will be printed, rewrites `p_adjusted`, `holm_tests` and the verdict, and the report
says how many tests the correction covered. The test builds two grids and asserts the first
one's own correction covers 2 tests while the global correction covers 4 and leaves every
adjusted p at or above its raw p.

**The alpha dose response was being averaged into the family mean.** `families_from` grouped by
family name alone, so `ae(seed=0,alpha=0.5)` joined `ae(seed=0)` as if it were another seed:
four alphas averaged into the headline, and their spread counted as between-seed variance,
which could let a family reach "supported" on an alpha spread. Stage 3 had kept the two apart;
Stage 4 now does too, and a label is skipped unless its alpha is 1.

### D34. The audit's P2 findings: seven contradictions and three counters, and one that was worse than reported

**Docs that contradicted the code.** Seven, all confirmed against the source: `TRUSTED.md` still
said the ap50 result "stands" while `docs/PAPER_NOTES.md` withdraws it, for a reason the ap95 bug
never touched (the reference checkpoint is not reproduced here); `HANDOFF.md` said the archive
held 122 files against 133; `run_stats.py` described the correction as "across the whole
family-by-baseline grid" after D33 made it one pass over every printed test, and called the
between-seed figure a "variance" where the code uses a standard deviation; the preflight size
message said the recommended size is "clamped to [320, 2048]" against a clamp of 640; `README.md`
said a cached collection "never touches the detector" without the quality-observer exception, and
an observer pass is exactly the one that has to redo the restore because it needs the frames;
`docs/PAPER_NOTES.md` said non-finite values "are dropped" where the code refuses the row, which
is the difference between a sample nobody chose and a metric that did not compute; and
`configs/stage4.yaml` documented `alpha` and `min_pairs` that `run_stats.py` never read, so a run
that set them ran at the module defaults. The last one is fixed in the code rather than the
comment: both values now reach `compare_grid` and `correct_across_tables`.

**Two counters and a sign test.** A label whose image was missing incremented `missing_labels`,
the counter for the opposite fault, so a tree that lost its images read as a tree that lost its
annotations; it now has its own `missing_images` count. The data gate's histogram append sat
*below* the line that joins `problems` into `detail`, so the audit's "appended twice" was wrong in
the mechanism and the effect was worse than reported: on a failing tree the size histogram and the
instance counts were dropped from the message entirely, every time. It now appends before the
join, and the test asserts the histogram appears exactly once in a failing gate's detail.
`two_axis_sign_check` read a slope of exactly zero as negative, so a primary axis that measured no
change was reported as disagreeing with a secondary axis that rose; a flat slope now returns
`agree: None` with the reason, since it points neither way.

**`--limit-val-batches`.** A validation pass over the whole split is minutes on a GPU, and a smoke
run had no way to shorten it. The flag caps the pass, defaults to `None` so a real run is
unchanged, and the run's own log states the cap and how much of the split it covers, so a capped
score cannot be read as the run's validation result. One test drives a three-batch validation
twice, capped and uncapped, and asserts both log lines.

**The notebook's sections.** Two cells were headed "10. What this notebook does not do", with the
Stage 4 statistics cell between them and no heading of its own: a reader following the headings met
the closing section in the middle of the run and then an unlabelled cell. The sections are now
numbered once, 1 to 15, in the order the cells run, the Stage 4 cell has its own heading and prose,
the stale duplicate is gone. **That entry also claimed every cross-reference had been
updated, and four had not** - the intro still pointed at the old section 3, two cells still said
"section 6b", and `TRUSTED.md` still cited 5, 4b, 6 and 6b. The second reviewer found them; D35
records the correction rather than leaving a ledger entry describing work that was not done.

### D35. Two reviewers, one tree that could not run, and what the second pass found

**The gap that produced everything else: no test called `main()`.** `scripts/run_stage3.py` and
`scripts/run_stats.py` were covered function by function, and their last forty lines were not
covered at all. Three defects lived there, and each stopped a real run after the expensive work
was done: `run_stage3.py` read `entry` one line before assigning it, so the first baseline row
raised `UnboundLocalError` after every restored row had been measured;
`baseline_reproduction.csv` was written from a nine-key field list carrying none of the geometry
columns, so Stage 4's guard saw rows measured at 0 px and refused a run that was uniformly 640;
and `run_stats.py` guarded `if not tables:` before `tables` was ever assigned, so Stage 4 exited 1
and never wrote its report. A fourth came out of writing the test: the geometry guard was handed
`list(rows)` where `rows` is a DataFrame, so it received column names and raised on the first row
of every run. `tests/test_end_to_end.py` now drives both scripts through `main()` on a three-frame
fixture and asserts the files each stage leaves behind.

**The metric cross-check had two tolerances and the looser one was on the reference arm.**
`src/stage3.py::_metric_cross_check` raised above `evaluation.cross_check_tolerance` (0.005);
`src/evaluate.py::_cross_check`, which every baseline row goes through, hard-coded 0.10 and only
warned below it. The baseline rows are the reference for every delta in the thesis. Both metric
checks now raise at the configured tolerance; the end-to-end half keeps a wider, named limit
(`END_TO_END_TOLERANCE = 0.10`) because it runs Ultralytics' own loader and validator, and that
reason is written where the constant is.

**Spearman reported p = 0.0 for a constant input.** `np.corrcoef` returns nan, the
perfect-agreement branch is False for nan, the t approximation is nan, and the incomplete beta
clamps nan to 0.0: the strongest p-value there is, from a comparison that measured nothing. A
zero-variance input now returns `rho: None` with the reason.

**A sidecar written with `write_text` could poison the next run.** A truncated
`chunk_*.quality.json` was present and unparsable, so the next session died on it where the old
behaviour would simply have recomputed the chunk. Sidecars and the cache marker are written
through a `.part` file and a rename now, and an unparsable one is treated as absent.

**A resumed row reported `frames_downscaled: 0`.** The geometry was accumulated only by the
chunks computed in the call, so a row that came back entirely from cache claimed nothing had been
resampled - the one claim the column exists to prevent. A reused chunk's geometry is read from
its source frames now, and the test asserts the resumed numbers equal the measured ones.

**Stage 3 could measure a withdrawn checkpoint.** `discover_restoration_runs` took every finished
Stage 2 run, and the restore cell brings the withdrawn amp-on runs back from the Drive. Discovery
now filters on the run's own recorded recipe, names what it skipped, and has `--any-recipe` for a
reader who wants the comparison; the notebook's Stage 3 cell passes the approved recipe the same
way its training cell does.

**Smaller, and each one a check that could not have failed:** the register certified Stage 3 and
Stage 4 while running no test that touched either (it now runs `tests/test_end_to_end.py`);
`missing_images` was counted and never printed, and missing from the docstring that lists the
counters; `cache_fingerprint` carried no `working_size` while `baseline_fingerprint` did; the Holm
refusal sentence named the pair count where it meant the correction's span, and every table
printed the global test count as its own contribution; `families_from`'s `",alpha=1"` clause was
unreachable text that read stronger than the guard it was; a non-finite transfer point was dropped
by the finite mask where every other non-finite value in the project refuses the row; and
`src/metrics.py` described IoU-ordered matching where the code visits predictions in confidence
order.

**One thing the ledger had wrong.** D32 said a test pinned the keys the image-level branch
indexes. There was no such test. It exists now, in `tests/test_end_to_end.py`, and D32's claim is
true from this push rather than before it.

### D36. A deliberate tightening on the Stage 1 path, recorded so it is not read as an accident

`src/evaluate.py::_cross_check` now raises when the metric half disagrees with Ultralytics by more
than `evaluation.cross_check_tolerance` (0.005). It used to warn up to 0.10 and raise only beyond
that. The measured agreement between the two scorers is about 5e-5, three orders of magnitude
inside the new limit, so this should never fire on a correct run - but it is a new hard gate on
the path that produced the reference rows, and the next person to see it stop a run should know
it was tightened on purpose: the baseline rows are the reference for every delta in the thesis,
and they had the looser gate while the restored rows had the tight one. The end-to-end half of
the same function keeps a wider, named limit (`END_TO_END_TOLERANCE = 0.10`) because it runs
Ultralytics' own loader and validator, and that is a different comparison.

### D47. The baseline reproduction compared against a name that did not exist

**Symptom.** None yet: the line is on the path that only runs once Stage 1 rows exist under
`outputs/runs` and Stage 3 re-measures the same baseline. On that path it raised
`NameError: name 'frame' is not defined` and the Stage 3 run died before it wrote a table.

**Root cause.** `scripts/run_stage3.py` built the recomputed row as a dictionary, and the
comparison against the Stage 1 `results.csv` frame was written against `frame`, a variable the
function had before the entry was turned into a dict. Nothing in the suite exercised the call:
the comparison function is tested directly, and the script's other tests stub out the baseline
step.

**Class.** Harness.

**Cost.** Zero so far, because Stage 3 has not run with a Stage 1 row present. It would have cost
the first baseline reproduction in the grid, after the restoration rows had already been
measured.

**Fix.** The layout is now built by `src.evaluate.results_frame`, the same function that writes
`results.csv`, so the comparison sees the per-class rows the Stage 1 file carries instead of the
overall line alone; `scripts/run_stage3.py::compare_baseline_reproduction` is the one call site.

**Gate.** `tests/test_baseline_reproduction.py`, in particular
`::test_a_moved_per_class_number_fails_the_comparison` and
`::test_the_call_site_does_not_reference_an_undefined_frame`.

### D48. The same photograph was in two splits, and nothing looked

**Symptom.** The split was described as held out, and it was held out by file name only. ExDark
ships the same picture under two names, so a validation or test frame could also be a training
frame with no name in common.

**Root cause.** Every integrity check in `src/data/verify.py` compares names, counts and boxes.
Nothing in the pipeline compared pixels, so a duplicate could only be found by a person who
happened to open both files.

**Class.** Measurement. A held-out set that is not held out makes every number measured on it
optimistic by however much the duplicated frames contribute.

**What was actually there, measured on the real dataset.** The figures in this paragraph were
superseded twice and the number to quote is D49's: **26 confirmed duplicate pairs, 10 of them
crossing a split boundary.** What this entry established, and what still stands, is the shape of
the fault: the pipeline compared no pixels, so a duplicate could only be found by a person who
opened both files; the 33 pairs that hash at 0 of 64 bits apart include twelve pairs of
*different* near-black photographs, which is why a hash alone cannot be the answer; and the five
pairs named below are all real. The counts this paragraph carried are history and none of them
should be quoted: 13 groups and 5 crossing when the entry was written, 22 pairs and 7 crossing
after the first correction. D49 records what went wrong and why the number kept moving, and its
26 and 10 are the only figures to quote.

The threshold is a number, not a claim. A rule that groups on dimensions, object count and all
five luma statistics flags `2015_03854` / `2015_01214` as a duplicate; their hashes are 27 bits
apart and they are two different photographs. The scan reports the threshold it used.

**Fix.** `src/data/duplicates.py` (dHash, 64 bits, Hamming threshold 2 of 64, transitive
grouping, cross-split flag) and `src/data/verify.py::verify_duplicates`, wired into
`verify_all` as a warning that names every crossing group. It does not stop a run: a duplicate
is a property of the dataset, and the run has to know about it rather than be blocked by it.
A crop, a flip or a colour re-grade of the same frame is still not caught, and the module says so.

**Gate.** `tests/test_duplicates.py`: the identical copy, the re-encoded copy, the
different-picture-same-statistics false positive, the cross-split flag, the transitive group, and
the mirrored copy that must not be claimed.

### D49. The duplicate scan called twelve different photographs duplicates

**Symptom.** `verify_data` on the real tree reported 39 duplicate groups at Hamming <= 2, 19 of
them crossing a split boundary, one of them a 38-image blob whose members were up to 10 bits
apart. D48's own entry, and the commit that added the check, said 13 groups and 5 crossing.

**Root cause.** A 64-bit dHash is not a fingerprint of a near-black frame. On ExDark, 33 pairs of
*different* photographs hash to the same value, because in a very dark crop every one of the 64
neighbour comparisons is noise; 12 of those 33 pairs are not the same picture at all (their
normalised pixel correlation runs 0.32 to 0.99). Transitive grouping then chained the collisions:
218 pairs sit within 2 bits, and union-find merged chains of them into the 38-image group. The
count that reached the report was therefore inflated (19 crossing a split) while the number D48
quoted was not reproducible from the code at all.

**Class.** Measurement. The check that exists to keep a held-out split honest was reporting a
number that no run of it produces.

**Cost.** Two costs. The report over-stated leakage, which invites a correction to the thesis
that is not needed; and because the inflated groups were treated as the answer, nobody noticed
that the real cross-split count is 10, not 5. Five more pairs cross a split boundary and none of
them is in the five Amir is deciding about: `2015_01626`/`2015_04841.JPEG`, `2015_04200`/`2015_07203`,
`2015_00253`/`2015_06378`, `2015_01506`/`2015_01800.JPEG`, `2015_05227`/`2015_05407`.

**Fix.** The hash now only nominates candidates. `src/data/duplicates.py::scan_duplicates`
confirms each candidate pair on pixels: both frames are reduced to a 64x64 greyscale thumbnail,
each is centred and scaled to unit norm, and the correlation has to reach `VERIFY_SIMILARITY`
(0.99). The candidate threshold moved from 2 to 8 bits for the same reason: three pairs are the
same photograph at two resolutions, 4 and 5 bits apart, and all three cross a split boundary, so a
threshold of 2 never looked at them. Measured on the real tree with both changes: 13,478
candidates, 26 confirmed pairs, 10 crossing a split boundary - `2015_00253`/`2015_06378`
(val/train), `2015_01506`/`2015_01800.JPEG` (train/test), `2015_01626`/`2015_04841.JPEG`
(val/test), `2015_01767`/`2015_04798` (test/val), `2015_04079`/`2015_07094` (val/train),
`2015_04082`/`2015_07095` (val/train), `2015_04200`/`2015_07203` (test/val),
`2015_05191`/`2015_05374` (train/test), `2015_05227`/`2015_05407` (val/test),
`2015_06308`/`2015_06550` (train/val). `verify_duplicates` reports the confirmed count, the
candidate count, the threshold and the correlation, and names every crossing pair.

**Correction (D56).** Four of those ten labels were written with their sides reversed: they
followed the order the pairs were found in, not the split column of `imageclasslist.txt`. The
labels above are now the official assignment (1 = train, 2 = val, 3 = test), re-read on
2026-12-15: `2015_00253` is val and `2015_06378` train, `2015_01767` is test and `2015_04798`
val, `2015_04079` is val and `2015_07094` train, `2015_04082` is val and `2015_07095` train.
Nothing downstream was harmed, because D49 only reported the pairs; D56 is where one side of
each pair was actually dropped, and dropping by position rather than by split would have deleted
four training frames.

**Gate.** `tests/test_duplicates.py::test_a_hash_collision_between_two_dark_frames_is_not_a_duplicate`
(two ramps that hash identically and correlate at 0.22) and
`::test_a_copy_is_confirmed_on_pixels_not_only_on_its_hash`.

### D50. Nothing checked the SSIM the project reports against a published implementation

**Symptom.** Every gate on PSNR and SSIM compared this repository's implementation with
itself: a hand-computed case, a float64 rewrite of the same formula, an identical pair. None of
them can fail if the definition in `src/image_metrics.py` is not the published metric. The module
also never said, in one citable sentence, which definition its numbers are.

**Root cause.** The definition was written down in prose ("the standard formulation") but not
tied to an independent implementation, and the difference to the obvious alternative was never
measured. scikit-image's `structural_similarity` defaults to a 7x7 uniform window and averages
only the interior; this module uses an 11x11 Gaussian window with sigma 1.5 and averages the full
zero-padded map. On `tests/fixtures/external_frame.png` the two differ by 0.023 (0.7620 against
0.7388), which is larger than the between-family differences the thesis reports.

**Class.** Measurement. A table that mixes the two definitions, or a reviewer who recomputes with
scikit-image, moves every SSIM by about 0.02 with no code looking wrong.

**Fix.** No change to the definition, which is correct: the gate and the sentence.
`src/image_metrics.py` now states the reported definition in one paragraph a table can cite.
`tests/test_image_metrics.py` gates it three ways: against scikit-image's Gaussian 11x11/sigma 1.5
path on the same interior of the map (agreement to 1e-7 on the fixture), against scikit-image's
default (they must differ by more than 0.01, so a silent swap fails), and PSNR against
`peak_signal_noise_ratio`. `scikit-image==0.25.2` is pinned in the test section of
`requirements.txt`; it computes no reported number.

**Gate.** `tests/test_image_metrics.py::test_ssim_matches_skimage_on_the_same_gaussian_definition`,
`::test_the_ssim_this_project_reports_is_not_skimages_default`,
`::test_psnr_matches_the_skimage_reference`.

### D51. The evaluation path, traced end to end, and three things it said that were not true

**What was traced.** Raw predictions (`src/evaluate.py::_predict_records`) -> per-image
`ImageRecord`s -> `src/metrics.py::match_predictions` -> `score_dataset` / `_ap_per_threshold` ->
`src/evaluate.py::score_records` -> `results.csv`, `results.json`, the markdown summary and the
figures; and on the restoration side `evaluate_checkpoint` -> `ScoreAccumulator` -> `TestScore` ->
`aggregate`.

**What the trace found correct, with the reason.** IoU thresholds are the ten COCO values, and
matching is greedy by descending confidence per image and per class, each prediction taking the
best free object above the threshold, so a duplicate detection behind a confident one counts as a
false positive rather than a second hit. AP is the 101-point interpolated COCO AP and is checked
against `pycocotools` at 1e-6 on the same detections
(`tests/test_metrics.py::test_ap_matches_pycocotools_when_it_is_installed`). mAP is the unweighted
mean over the twelve ExDark classes in COCO label space, which is the right denominator for this
dataset and is not the 80-class COCO mAP. Empty ground truth scores 0 rather than crashing, and
every class has at least 164 test instances, so no class enters the mean as a zero. Predictions of
COCO classes outside the twelve are dropped, not counted as false positives; that is stated in
`configs/stage1.yaml` and is what makes the number an ExDark number. Scores are sorted once,
stably, descending, and the bootstrap re-weights cumulative counts instead of re-sorting.
Confidence is 0.001, so the precision-recall curve is not truncated. Rounding happens once, on
write: five decimals in the CSV and JSON, four in the markdown, three for the per-class precision
and recall, and the printed figure is formatted from the same fields the CSV carries.

**The three defects found.**
1. `match_predictions` filled `matched_gt` from column 0 of its per-threshold match table, which
   is the lowest threshold the caller passed rather than 0.5 as documented. Dormant with the
   default thresholds; wrong for any caller that asks for thresholds above 0.5. Fixed to read the
   0.5 column by value and to compute the 0.5 match once when it is absent.
2. `_bootstrap` was annotated `-> tuple[np.ndarray, np.ndarray]` and returned a dict of four
   arrays. The annotation now matches the return value.
3. `evaluate_restoration` measures PSNR, SSIM and LPIPS on the unclamped model output, while
   `src/stage3.py` clamps to [0, 1] before writing the frame the detector reads. Both are correct
   for their purpose; nothing in the repository said so, so a reader recomputing from the saved
   frames would not reproduce the table. The module docstring now states which frame each number
   describes. No number changed.

**Class.** Measurement (1 and 3) and a wrong type annotation (2).

**Cost.** None of the three changed a reported number: 1 is a field nothing reads yet, 2 is a
signature, 3 is documentation. They are fixed because each one is a trap for the next reader.

**Gate.** `tests/test_metrics.py::test_matched_gt_is_the_iou_05_match_whatever_thresholds_were_asked_for`
fails on the old code; the other two are documentation.

**One test in this area fails in this environment and did before these changes:**
`tests/test_stage3.py::test_a_resumed_row_reuses_chunks_whose_quality_sidecar_exists` returns zero
rows here because this box has `opencv-python` without the contrib modules, so BRISQUE is missing.
It is not caused by this cycle and needs the documented two-step OpenCV install to run.

## Part 2. Why the readings came out bad

This is the part that matters for the re-run, and it needs one distinction kept straight: a code defect is
something that made the code do something other than what it says. A recipe or measurement problem is the code
doing exactly what it says, and the answer still being bad.

**Of the bad readings, none was caused by a code defect.** Every number in the results tables was computed by
code doing the arithmetic it claimed:

- D4 corrupted the mAP@0.5:0.95 column only. The mAP@0.5 numbers, 0.6509 falling to 0.2586, were never touched
  by it. Any ap95 claim from that report is void; the ap50 claims stand.
- D5 and D6 changed what we could see, not what was computed.
- D1, D2 and D3 cost delivery time and never reached a number in a table.
- D7's clip was measured to be a no-op, ratio 1.000, so it did not change any result.
- D10 is unmeasured on the T4 and measured at zero skips on the CPU probe.

That leaves four things that actually made the results what they are.

### A. The base recipe's numbers are compromised, and its "overfitting" is unproven

The base run climbed to 14.09 dB validation PSNR by epoch 20 and decayed to 12.68 by
epoch 43, with the training loss flat from about epoch 20. We read that as overfitting:
440 pairs is a small set for this network, so every further epoch fits the training pairs
better and the held-out 45 worse. The strong recipe was designed to fix it.

That reading is no longer safe. The base run was trained with amp on, and amp on is the
defect (D9). Its published figures, 15.503 dB best and 12.485 dB at the last epoch, were
produced under the same half-precision SSIM path that took the strong recipe from 14.5 dB
to 10.6 dB in two epochs. A run whose gradient norm is 20 to 250 times what it should be
does not decay because it memorised 440 pairs; it decays because it is being pushed off
its minimum.

So: the base numbers must be re-measured with amp off before any conclusion is drawn
from them, and the control run (base recipe exactly as shipped, amp on) belongs here as
the evidence that the decay was the defect rather than the data. Until that control
lands, this entry is a withdrawal of a claim, not a replacement claim.

The one thing that still stands on its own: at around 14 dB (withdrawn - see `TRUSTED.md`;
the checkpoint was trained with mixed precision on) the model is mostly
brightening. Its test LPIPS came out worse than the untouched dark frame's, which is what
brightening in the wrong colour space does to a perceptual metric. That was measured on a
checkpoint produced under the defect, so it too is provisional, but nothing about the
defect makes a 14 dB restorer into a good one.

### B. The strong recipe diverged, and the cause was mixed precision

Same data, same seed, same card, one variable:

| | gradient norm per epoch | validation |
| --- | --- | --- |
| amp on | 21, 27, 61, 191, 123, 211, 253 | 14.1 dB at epoch 5, 11.6 by epoch 10, loss turning up |
| amp off | 1.213, 0.711, 0.652, 0.687, 0.690, 0.708, 0.824, 0.807, 0.799, 0.781 | 17.719 dB best at epoch 9, loss monotone 0.5741 to 0.2879 |

That is the whole finding. The recipe was not the problem: with the same knobs and fp32,
it beats the base recipe's 100-epoch best by 2.2 dB in nine epochs.

The detail that pointed there before the arm ran: `l1` and `ssim` both turned up by about
10% while the gradient norm grew twelvefold, with the learning rate decaying smoothly. A
raw training loss that rises while the learning rate falls is not overfitting and not a
learning rate that is too high. L1 is bounded by construction and cannot be the exploding
half. The SSIM term can: its gradient scales like 1/(local variance + C2), and half
precision destroys the local variance of a smooth dark crop. The arm confirmed it.

One caveat that makes the reading stronger, not weaker: the reported validation curve
comes from EMA weights with a 1000-step window, and the run had done about 336 steps by
epoch 12. The curve is heavily smoothed toward early weights, so a 3.9 dB drop in it
means the live weights moved violently.

### C. The detection collapse is a real result, and the measurement path does not explain it

mAP@0.5 falls from 0.6509 to 0.2586 on yolo26s and from 0.6334 to 0.2418 on yolo11s, paired over 2,563 images
of the pre-exclusion split, with a rank-biserial correlation of about -0.9. No row from that run carries a
"supported" verdict: the grid is one checkpoint per family, so the decision rule's third condition is not
evaluable and every row says so. What the run measured is the interval, the Holm-adjusted p-value and the
effect size; the verdict words came later.
Restoration did worse
than no preprocessing, worse than CLAHE, worse than gamma.

Three things in the measurement path could have contributed, and here is how far each one goes:

1. **Domain shift.** The detector was trained on dark ExDark frames and is being scored on brightened ones. Real
   and expected. But gamma and CLAHE also shift the statistics away from the training distribution and lost far
   less, so distribution shift alone cannot account for 0.39 mAP. What is left is what the restorer does to
   structure: blur, colour error and hallucinated texture on a model that scores 14 dB (withdrawn - see
   `TRUSTED.md`; that figure comes from an amp-on checkpoint). My inference, and it is the most likely reading.
2. **69 frames restored at reduced scale** (D12). This biases against restoration, so it cannot manufacture the
   drop, and it is 2.7% of the frames.
3. **fp16 restoration pass** (D12). Small, applies only to restoration rows, and unverified rather than measured.

So the collapse stands as a finding about this checkpoint, and the re-run should confirm it with the reduced-scale
frames removed and the fp16 path checked. It is also worth saying plainly: a 14 dB restorer (withdrawn - see `TRUSTED.md`; the
figure is from an amp-on checkpoint) that makes detection much worse is a publishable negative result, and a more
honest one than a marginal improvement would have been.

### D. The SSIM fp16 NaN, and what it does to a GradScaler

On a smooth dark crop the SSIM term's variance, `E[x^2] - E[x]^2`, cancels in half
precision. Measured on real LOL dark crops at patch 64 and patch 256: the fp16 backward
pass returned NaN in 849 to 14,741 gradient entries where fp32 was finite at the same
values, and the forward value differed from fp32 in the third decimal. Two synthetic
constant frames do the same, with negative local variance on 21.8% of pixels on a
near-constant crop.

What it does during training depends on which shape of the failure it takes:

- **NaN in the gradient.** The GradScaler sees a non-finite gradient, skips the entire
  step (including the L1 part that was fine) and halves the scale. Repeat and the scale
  collapses to 1, the mechanism is effectively off, and the loss printed for the epoch
  was computed forward before the step and still looks reasonable. Training does not
  crash. It stalls, quietly, and looks like slow learning.
- **Variance rounded toward zero.** The gradient stays finite and becomes enormous,
  because the term divides by that variance. This is what the T4 run shows: norms of 21
  to 253 against 0.65 to 1.21 in fp32, with the loss turning up.

The fix is that the term now computes in fp32 with autocast switched off around it, and
that `amp` is false in every training config. The counter on the epoch line is the alarm
for the first shape; the gradient norm is the alarm for the second.

## Part 3. Rules that survive us

Six rules, each with the mechanism that enforces it, because a rule with no mechanism is a note that asks
politely.

1. **One writer per artifact.** Every shared file has exactly one agent allowed to write it. Anyone else sends
   the change. Mechanism: the writer is named in the task, and the recovery copy is byte-identical, so a lost
   build is recoverable.
2. **A gate that fails the build, not a note.** A check that can only warn will be ignored at the worst moment.
   Mechanism: `scripts/build_archive.py` runs the completeness check and exits non-zero, so the bad artifact
   cannot exist.
3. **Evidence on stdout, not only in a log.** If the evidence is not in the cell output, it does not count as
   evidence. Mechanism: the fingerprint and the verify verdict print to stdout, with a test each.
4. **Completion is defined per run type.** A single marker for all run types made finished runs look crashed.
   Mechanism: `RUN_MARKERS` in `src/runs.py`, and selection refuses anything without its own marker.
5. **No stability claim from a harness that cannot show instability.** A stability claim names the device, the
   precision and the patch size, and says so in the same sentence when that is not the target device. Mechanism:
   the rule, plus the contradiction printed at the top of `RUN_STAGE2_STABLE.md` where the old claim lives.
6. **Every fix ships with the test that would have caught it.** Mechanism: the gate column above is empty for
   nothing, and the suite runs before every push. The count is not repeated here because it moves with
   every new test; `HANDOFF.md` section 1 carries the current one.

Two more that came out of this ledger:

7. **A number carries its measurement path.** Every reported metric names the device, the precision, the frame
   set, and any resizing or caching between the model and the metric (D12).
8. **Ordering is by content, never by name or timestamp.** Names lie about what a directory holds; the marker
   does not (D3, D6).

---

### D17. A restore path assumed to be the fast one

**Symptom.** The continue notebook's data cell read the 2.25 GB tar from the Drive mount: disk
grew from 0.08 GB to 0.74 GB in 13 minutes (about 0.85 MB/s, so about 45 minutes in all), then
stopped completely, with the cell still running and no error.

**Root cause.** The data was "already on the Drive", so the Drive tar was tried first and
assumed fast. Nobody measured it. The same data downloaded from the internet in 370 s. The
mounted Drive is a network filesystem, and reading a large file through it can crawl and then
stall without raising.

**Class.** Unmeasured assumption, with a silent wait as its failure mode.

**Cost.** A session sat in a hung cell for 13 minutes before anyone could tell it was stuck.

**Fix.** Download first. The Drive tar runs only if the download fails, prints a warning that
this path has stalled before, and has a 20 minute wall-clock cap that turns a hang into an
error. Also: the restoration pass in Stage 3 is now fp32 (`stage3.amp: false`), for the reason in D9
and D12.

**Gate.** `test_the_data_cell_downloads_first_and_caps_the_drive_tar`,
`test_the_restoration_pass_is_fp32`. The 20 minute cap is a guess about when a read is stuck,
not a measurement; the freeze itself is not reproducible here.

## The pattern to design against

Four defects today are one defect: **something silently carried the wrong thing forward
instead of failing.** D1 (a filter dropped `src/data`), D14 (a copy step left the evidence
behind), D15 (a search matched chunk files by shape and took Stage 3 caches for baseline
rows) and D16 (a training cell ran the base recipe instead of the grid's, and a resume call
searched for a run name that cannot exist and found nothing). None crashed. Each produced
something that looked right. The design rule: a selector names the identity it wants and
reports everything else as "found but not selected"; a helper called with the wrong shape
raises; a run that is not the intended recipe refuses to start. `src/preflight.py` is that
rule applied before any expensive work, and the training cell asserts the recipe again
itself, so nothing depends on a person noticing.

## Part 4. What this changes in the re-run

1. `amp: false` in every training config, and the fp32 SSIM term kept as defence in
   depth for the day a different GPU makes the fast path worth having.
2. Every reported number names its device, precision and frame set. Validation and test
   metrics are computed in fp32, and that is now stated rather than assumed.
3. The epoch line carries gradient norm, the SSIM term, skipped steps and the AMP scale,
   so the next divergence is diagnosed from the log rather than reconstructed three runs
   later.
4. The archive is checked against the tree before it exists, and only one writer touches
   it.
5. Selection reads completion markers, so an interrupted run can never be resumed as if
   it were finished.
6. The detection measurement either restores every frame at full size or reports the
   reduced-scale frames apart.
7. The fp32 equivalence guarantee is extended to the fp16 CUDA path, or fp16 stays off
   for measurement runs and says so.

### The command that proves the fix on the T4

The default now is fp32, so the proof is the arm that turns mixed precision back on and
shows it behaves:

```
python scripts/train_restoration.py --family ae --seed 0 \
    --config configs/stage2_strong_stable.yaml --epochs 10 \
    --override stage2.restoration.amp=true
```

What it has to show, against the fp32 run of the same command without the override:

- `grad norm` in the same range as the fp32 arm, order 1, not tens to hundreds.
- `skipped 0/N` on every epoch line. A non-zero count means the SSIM term is still
  reaching the scaler as a non-finite gradient, and the fix is not doing its job.
- validation PSNR tracking the fp32 curve, 16 to 17.7 dB by epoch 9 or 10, instead of
  14.1 falling to 11.6.

## What we still cannot measure

- Whether the T4 run skips optimizer steps under amp. The counter prints per epoch, and the re-run is amp off,
  so the answer only matters for the proof arm in Part 4. That arm is the one that settles it.
- How much of the detection drop is the checkpoint and how much is the distribution shift. Scoring the detector
  on the bright reference frames would bound it from above, and it has not been run.
- Whether the fp16 restoration pass changes any detection. An identity restorer under `amp=True` on CUDA would
  settle it exactly, and needs a GPU.

### The closing lesson

A green suite is not evidence that the pipeline completes. Every one of the defects that would
have cost the grid night lived in the last mile - the last forty lines of a `main()`, or a branch
that only opens at the real cardinality - and the suite was green for all of them, twice. The
fixture was the size that took the branch nobody had run: three frames where the real run then had
2,563, an identity restorer where the real one varies, a hand-built interval where the real
producer returns a dict. The test that would have caught each one is the same test: execute the
program the user executes, at a size that reaches the branch, and consume the producer's own
output rather than a shape written to match the consumer.

### D37. The check and the producer disagreed about cardinality, on the recovery path

Narrowing Stage 3 to the primary detector introduced this one, and it is the closing lesson a
third time. The baseline pass writes one row per detector per preprocessing variant; the
notebook's check demanded the literal six, and `restore_baseline_rows` required the same six from
the other side. A session that had to recompute the baseline - which is what section 9 exists
for - produced a correct three-row cache, failed its own check for the three rows it was never
going to produce, and stopped before training, every session, forever. It was invisible while the
six-row Drive copy still verified, which is precisely the condition the recovery path is built to
survive.

The count now comes from `baseline_rows_for(detectors)`, one function used by the check and by
the restore, and the detector list is a single line in the notebook. The same pass also fixed two
things around it: the two published external arms are now passed to Stage 3 (they are part of the
grid, and the notebook never asked for them), and their row cache moved from `~/.cache` to
`outputs/cache/stage3-external`, because a cache outside `outputs/` is never carried to the Drive
and `per_image.json` then points at a path the next session cannot see. The per-image fallback
names the rows it is missing instead of downgrading every family to the seed-level comparison in
silence.

### D38. Enabling the published arms exposed a cache key that did not include the arm

`_row_dir` built a published arm's row directory from `run_dir.name`, and every external family's
`run_dir` is the same weights cache, so `zero_dce` and `retinexformer` resolved to one path. The
second arm's fingerprint deleted the first arm's chunks and both wrote the same `row.json` and
`results.csv`; the run's `results.csv` then carried the second arm twice with the first arm's
numbers missing, while Stage 3's in-memory table and its log printed both correctly. The artifact
that lied was the file the paper reads. The path now carries the arm's own name, and a test asserts
two published families never share a directory. The same pass made a missing row cache a hard
failure that names the row instead of a warning: a resumed session used to drop both published arms
from every table and still look complete.

### D39. The seed-level statistics read columns that file does not have

A review of the statistics against the paper's own protocol found five faults and one that was
worse than a fault: the seed-level half of Stage 4 was reading `results.csv` for fields that only
exist in the row dicts.

`load_rows` returned the whole file, and `results.csv` holds one line per class and then the
overall line for every row. So `frame.iloc[0]` was the **bicycle** line, and the numbers read off
it were one class's AP wearing the dataset's name. It never got that far, because the same file
has no `seed`, no `restoration_run` and no `map50` at all - its columns are
`RESULT_COLUMNS`, which calls the metrics `ap50`/`ap50_95`. Three consequences, none of them
visible in a log line:

* `seeds_per_family` counted `str(None)` once per family, so `one_seed` was **true on every
  run**. The report's most prominent caveat - "every row measures one checkpoint per family" -
  was true by accident, and would have stayed true after a three-seed grid, refusing the
  seed-level coefficient as "not evaluable on a one-seed grid".
* `seed_level_points` (then inline) read `restoration_run`, got `None` from `stage2_metrics`,
  found no LPIPS, and skipped every row: `delta_map` was always empty, so the proposal's
  section 5.5 coefficient could not be fitted at any number of seeds, and at three seeds it
  would have refused with "0 point(s) is below the 3 a slope is reported for" - a data-shaped
  message for a code-shaped cause.
* the documented seed-level fallback did `frame.iloc[0]["map50"]` and raised `KeyError` instead
  of falling back.

**Gate.** `load_rows` filters to `level == "overall"` once, and the fields that are not in that
file are read from `stage3.json`'s row dicts (or the `row.json` beside a row's cache) through
`load_row_records`. The two readings are now functions - `seeds_behind` and `seed_level_points` -
so they can be tested without a run directory.
`::test_the_rows_read_from_results_csv_are_the_overall_ones` pins the filter and asserts the
missing columns; `::test_a_three_seed_grid_produces_the_points_the_seed_level_coefficient_fits`
builds a nine-point grid and requires a slope and a seed count of three; the one-seed case is
pinned beside it.

### D40. The transfer coefficient's sign was documented backwards for the axis it is computed on

`image_level_transfer` built its x axis as `restored - raw`, and the note travelling with every
coefficient read "a coefficient near zero or negative means image quality does not transfer to
detection". BRISQUE is lower-is-better, so on that axis a **negative** slope is what transfer
looks like: a better frame moves x down, a better detection moves y up, and the slope is
negative. The sentence was written for the seed-level LPIPS axis, where larger really is worse,
and was carried onto the axis the paper's headline coefficient uses.

**Gate.** Every axis is now oriented so larger is better - the image level passes the BRISQUE
improvement `raw - restored`, the seed level passes the LPIPS improvement `input - restored` -
the record carries `quality_direction`, the report prints it beside the slope and states the
reading in one sentence, and `docs/PAPER_NOTES.md` says it too.
`::test_the_image_level_coefficient_recovers_a_known_slope_and_its_sign_convention` requires a
**positive** slope from a restorer that improved frames, and requires the mirrored data to give
the opposite sign; `::test_the_coefficient_says_which_way_its_axis_points` pins the note.

### D41. The two-axis sign check tracked the direction of the effect, not transfer

`two_axis_sign_check` compared the signs of the BRISQUE slope and the LPIPS-delta slope and the
report read agreement as "consistent with the restorer's change carrying through to detection".
The two axes do not share an orientation: one is a signed quality change, the other an unsigned
amount of change. A restorer that **improved** frames gave a negative BRISQUE slope and a
positive delta-LPIPS slope, which the report printed as disagreement and "not identified by
these data"; a restorer that **destroyed** frames gave two negative slopes, which the report
printed as agreement. The verdict was the sign of the effect wearing the name of transfer.

**Gate.** The check is deleted, along with the three branches it drove. Both slopes are printed
side by side with their orientation named, and one paragraph says why they are not compared.
`::test_the_report_does_not_read_the_two_axes_as_agreeing_about_transfer` asserts both the
presence of that paragraph and the absence of the two old claims.

### D42. Three smaller ones, each pinned

* The tie-corrected normal approximation could report a p below the smallest value the sample
  can produce (0.026 against a floor of 0.031 at six pairs with tied magnitudes), while the
  module's docstring promised it never would. The floor is now applied on that path too; it
  cannot change an alpha = 0.05 decision at `min_pairs = 6`, and at 2,557 pairs it is immaterial.
* `per_image_ap`'s docstring said a frame with no ground truth "can be dropped from a paired
  test". `paired_test` refuses the whole row on any non-finite difference, which is the
  behaviour `PAPER_NOTES` describes. The docstring now says that.
* `aggregate_table` averaged over the seeds whose metric computed while printing every seed in
  the row. The table now prints the seeds the mean used, names the ones it dropped, and carries
  `seeds_used` beside `seeds`.

### D43. The cross-check was described as if it validated the labels

**Symptom.** The verification story read as though the cross-check against Ultralytics'
evaluator had checked the ground truth, so a methods section written from it would have said the
labels were validated by an independent evaluator.

**Root cause.** `src.crosscheck.score_with_ultralytics` re-scores this project's own
`ImageRecord` objects, ground truth included: `record.gt_boxes` and `record.gt_classes` are the
same arrays `src.metrics` scores. The two scorers therefore agree by construction. The only
cross-source check in the repo, `compare_sources`, compares box counts per image and says in its
own docstring that it does not compare coordinates.

**Class.** Reporting, and a gap in coverage behind the claim.

**Cost.** No wrong number: the box convention was checked from outside the code and is right
(the parsed boxes equal the mirror's `[x, y, w, h]` on 7,362 of 7,363 images). What was wrong was
the claim. Measured on a deliberately corrupted ground truth, the two scorers differ by exactly
0.0 while mAP@0.5 moves from 1.0 to 0.0 (boxes halved) and from 1.0 to 0.9167 (one class
remapped), so the 0.005 gate cannot see either.

**Fix.** The module docstring of `src/crosscheck.py`, `src/evaluate.py::_cross_check`, two places
in the README and a paragraph in `docs/PAPER_NOTES.md` now say what each half checks, state that
both halves share the ground truth, and name what validates the labels:
`verify_labels_against_official`, which re-derives every box from the authors' files, and the
comparison of the parsed boxes against another copy of the same annotations.

**Gate.** Documentation, with the measured numbers in it so the claim can be re-checked. The
per-box re-derivation is `tests/test_exdark_to_yolo.py` and the `yolo.official_boxes` check in
`verify_data.py`.

### D44. The ExDark-to-COCO map existed twice with nothing comparing the values

**Symptom.** Editing `data.coco_class_map` in a stage file changed what the data verification
accepted as an ExDark category while the scoring, which reads
`src.constants.EXDARK_TO_COCO_ID`, stayed on the other mapping. Nothing failed.

**Root cause.** `load_config` checked that `data.classes` and the keys of `data.coco_class_map`
agreed and never compared the values with the constants.

**Class.** Configuration validation.

**Cost.** None yet: the two copies are identical today. It is a silent-drift path, and the drift
would show up as a verification that passes or fails for the wrong reason.

**Fix.** `load_config` now raises `ConfigError` naming each class whose configured COCO name
differs from `EXDARK_TO_COCO`.

**Gate.** `tests/test_config.py::test_a_coco_class_map_that_disagrees_with_the_constants_is_rejected`.

### D45. A plain restored row recorded zero changed frames

**Symptom.** A checkpoint that had collapsed to identity produced a row with the baseline's mAP
and nothing in the row saying so. The effective-n field, `blend_changed_frames`, was only
counted by `BlendTransform`, so every plain `alpha == 1.0` row carried 0 whether or not the
restorer had done anything.

**Root cause.** The count lived in the wrong object. `RestorerTransform` did not compare its
output with its input, so the one number that says "the detector is looking at a different
picture" existed only on the blended path.

**Class.** Observability, and a measurement that could be mistaken for another.

**Cost.** A restored row could have been reported as a restoration result when it was the
baseline under another name, which is the one path where a restored frame and a raw frame are
indistinguishable downstream.

**Fix.** `RestorerTransform` counts the frames it changed; `collect_records` keeps that count in
the chunk sidecar so a resumed row reports it too, and `cache_fingerprint` carries a marker that
invalidates chunks written before the count existed. `measure_row` refuses a row whose restorer
changed no frame (`RuntimeError`, nothing written), `allow_unchanged=True` exists for a
deliberate identity control and writes `status: no_change`, and the table prints the count for
every restored row plus a loud note for a row that changed nothing or only part of the split.

**Gate.** `tests/test_stage3.py::test_a_restorer_that_changes_no_frame_is_refused`,
`::test_a_plain_row_records_the_frames_it_changed` and
`::test_the_transform_counts_the_frames_it_actually_changed`.

### D46. Training trusted a committed LOL split file

**Symptom.** A hand-edited `configs/lol_split_440_45.json` that moved a pair from train to
validation would have trained silently, because the union of stems was unchanged.

**Root cause.** `resolve_split` compared only `set(train) | set(val)` with the stems on disk.
`check_split_document`, which recomputes the validation half from the file's own seed and
re-derives the fingerprint from the recorded lists, ran in preflight and in
`scripts/make_lol_split.py`, not where training starts.

**Class.** Selection.

**Cost.** None yet: the committed file is the split its seed produces (recomputed from the real
485 stems, fingerprint `d06923c4...`, and it matches). The check was simply not on the path that
matters.

**Fix.** `resolve_split` now runs `check_split_document` on any file whose union matches the disk
and raises, naming the problems and `scripts/make_lol_split.py`, instead of returning it. Every
caller gets the check, the trainer included.

**Gate.** `tests/test_lol_split.py::test_a_file_edited_without_changing_its_union_is_refused`.

### D52. A point effect size was printed in a table where every other number carried an interval

**Symptom.** Every row of every statistics table printed a 95% interval for the mean
difference, then a bare rank-biserial such as `+0.62`. Cohen's dz was computed and stored in
the frame behind the table and never printed at all.

**Root cause.** The interval was built for the estimand the verdict turns on (the mean) and
the effect sizes were treated as summary decoration. They are sample statistics with their own
sampling error, and the same characters came out of a comparison over 440 images and one over
15, so a reader could not tell which of the two a cell was.

**Class.** Measurement. An effect size is what stops a small p-value being read as a large
difference; printing it without its interval invites the opposite error.

**Cost.** None yet: no table has been published from these numbers.

**Fix.** `src/stats.py::effect_intervals` resamples the paired differences and returns a
percentile interval for the rank-biserial and for dz, using the same iterations and confidence
as the mean's interval and its own bootstrap seed (`seed + 2`), so no existing number moves.
`paired_test` carries both on the `PairedTest`, `to_dict` writes them, and
`scripts/run_stats.py` prints `+0.62 [+0.41, +0.78]` under a `rank-biserial [95%]` header. A
resample with no spread is dropped rather than contributing a zero-width interval, and a
comparison refused for its own reason reports no effect interval.

**Gate.** `tests/test_stats.py::test_an_effect_size_is_reported_with_an_interval_that_narrows_with_n`,
`::test_a_refused_comparison_has_no_effect_interval_to_quote` and
`::test_the_table_prints_the_effect_size_with_its_interval`.

### D53. The run summary named the LPIPS backbone and not the LPIPS version

**Symptom.** A run recorded `lpips: alex` and nothing else about the metric it reported.

**Root cause.** The backbone is the visible half of the definition. The other half is the
package's own bundled linear weights, which turn a feature distance into LPIPS, so two releases
of `lpips` are two different numbers under one name. `requirements.txt` pins 0.1.4, which keeps
the environment right and does not make the run directory say what it reported.

**Class.** Measurement, and provenance.

**Cost.** None yet. It becomes a cost the moment a machine drifts off the pin and a table is
compared with one produced elsewhere.

**Fix.** `src/image_metrics.py::lpips_version()` reads the installed distribution version; the
run summary records it as `lpips_version` beside `lpips` (null when LPIPS is off, where there is
no metric to name).

**Gate.** `tests/test_image_metrics.py::test_the_lpips_version_is_readable_beside_the_backbone`
and `tests/test_stage2.py::test_the_run_summary_records_the_lpips_version_not_only_the_backbone`.

### D54. Nothing asserted that a resumed run ends where an uninterrupted one ends

**Symptom.** The resume path, its docstrings and the run summary all say a resumed run is the
same run. Three defects on that path were found and fixed one at a time today - the epoch handed
to the loader, the CUDA RNG state moved to the CPU, the split fingerprint - and each has its own
unit test. No test trained a run, killed it, resumed it and compared the result with a run that
was never interrupted.

**Root cause.** Each fix was verified against the mechanism it repaired, and the property the
three of them exist to protect was never the subject of a test. Three green unit tests read as
coverage of the claim.

**Class.** Reproducibility. This is the claim a reader of the paper relies on when a session
dies, and it was the one thing not measured.

**Cost.** None observed: with the test in place the property holds, at `num_workers=0` and at
`num_workers=2`, and both worker counts give the same weights.

**Fix.** `tests/test_resume_checkpoint.py::test_a_resumed_run_ends_where_an_uninterrupted_one_ends`
trains three epochs straight, trains the same seed again with a simulated session death after
epoch 1's checkpoint is written, resumes from that checkpoint, and compares both the weights
(every parameter and buffer, hashed) and the epoch history with the clock column removed.

**Gate.** That test, mutation-checked: setting the epoch counter back to 0 on resume makes it
fail, so it bites on the resume path rather than on two runs being equal by construction.

### D55. The headline test counted 2,563 images from three runs as independent replicates

**Symptom.** Every statistics table carried a Wilcoxon signed-rank p-value with n = 2,563, a
Holm-adjusted p beside it, and a verdict of "difference supported" when the three conditions
held. Nothing in the row said that all 2,563 images came from one training run.

**Root cause.** `compare_grid` averaged a family's seeds per image and then ran the test over
the images, so the unit of analysis was the image. The treatment is assigned to a training run:
the images of an arm are that run's output, and the image-to-image spread the interval measured
is not the spread a second training run would show. A p-value over them counts one run as
thousands of independent pieces of evidence, which is pseudoreplication. The seed-level
comparison already existed in `src/stats.py::seed_level_compare`, and its docstring described
it as the fallback that "decides nothing"; it was reached only when the per-image records were
missing, so the one comparison the design cannot support was the one the report led with.

**Class.** Measurement, and reporting.

**Cost.** No number has been published from it, so no quoted figure has to be withdrawn. Every
p-value the report would have printed was smaller than the design can support by an unknown
factor, and a verdict of "difference supported" beside it would have been quoted as a result
about the family rather than about three checkpoints.

**Fix.** `seed_level_compare` is the headline comparison and no longer a fallback: one point per
seed, the mean per-seed paired difference, a percentile bootstrap interval over those points, and
a verdict that says no significance test is claimed, because the smallest two-sided p three pairs
can produce is 0.25. `as_descriptive` relabels the image-level comparison: its numbers stay, its
verdict becomes "descriptive only: images are not independent replicates", and its Holm
adjustment is dropped rather than carried, since a corrected p reads as a test result. The rows
carry a `level` column in `stats.csv`, `stats.json` and `stats.md`, the markdown header names the
unit of analysis and says the p column is descriptive, and the report opens with what each level
is. Holm now covers only headline rows, which carry no p-value, so the report states that no
multiplicity correction is applied instead of correcting numbers that support nothing.

**Gate.** `tests/test_stats.py::test_the_headline_row_is_the_seed_level_comparison`,
`::test_the_image_level_row_is_labelled_descriptive` (built on a fixture where the image-level
test does reach "difference supported", so the relabelling is what removes the claim), and
`::test_the_seed_level_headline_never_reports_a_significant_difference`.

### D56. Ten duplicate pairs crossed a split boundary and both copies stayed in the splits

**Symptom.** The scan D49 built confirmed 26 duplicate pairs on the real ExDark tree, 10 of them
with one copy in one split and the other copy in another. A frame used to train a detector, or to
choose a restoration model's best epoch, was therefore also a frame in the set the paper reports
its numbers on. `verify_data` reported the pairs and stopped there: the dataset was described as
clean while the leak was still in it.

**Root cause.** Nothing ever acted on the scan. The pairs were found, named and left in place, and
the official split list was read straight into the converter, the verifier and the data card, so a
duplicate could only be removed by editing the downloaded `imageclasslist.txt` - a change outside
version control that the next download would undo.

**Class.** Measurement. The split is what the reported numbers rest on, and a test frame that is
also a training frame makes the test number optimistic by an amount nobody can quantify.

**Cost.** Every ExDark figure measured before this commit was measured on a test split of 2,563
images that contained copies of six images used for training or validation, and a validation half
that contained copies of four training images. Those numbers are not directly comparable with any
measured afterwards, and the paper has to say which split each one was measured on.

**Fix.** `configs/exdark_excluded_images.json` is a committed list of the ten frames that leave
their split, applied by `src/data/exclusions.py` in the converter, the verifier and the data card;
the downloaded classlist is never edited. The rule is Amir's: keep the copy in train and drop the
other copy when a pair involves train; when a pair is inside validation and test only, keep the
validation copy and drop the test copy. Nothing is deleted from the dataset - the image stays in
the raw tree and in the download's own totals, and only its split membership goes.

The ten pairs, with the split each side is actually in (1 = train, 2 = val, 3 = test, re-read from
`imageclasslist.txt`; D49 had four of these the other way round), and the side that was dropped:

| pair | splits | dropped |
| --- | --- | --- |
| `2015_00253` / `2015_06378` | val / train | `2015_00253` |
| `2015_01506` / `2015_01800.JPEG` | train / test | `2015_01800.JPEG` |
| `2015_01626` / `2015_04841.JPEG` | val / test | `2015_04841.JPEG` |
| `2015_01767` / `2015_04798` | test / val | `2015_01767` |
| `2015_04079` / `2015_07094` | val / train | `2015_04079` |
| `2015_04082` / `2015_07095` | val / train | `2015_04082` |
| `2015_04200` / `2015_07203` | test / val | `2015_04200` |
| `2015_05191` / `2015_05374` | train / test | `2015_05374` |
| `2015_05227` / `2015_05407` | val / test | `2015_05407` |
| `2015_06308` / `2015_06550` | train / val | `2015_06550` |

No training frame leaves: four frames leave validation and six leave test. The split a run now
uses is **3,000 train / 1,796 validation / 2,557 test, 7,353 images**, against the official
3,000 / 1,800 / 2,563 and 7,363. The download still holds all 7,363 images and 23,710 boxes;
`data.exdark.expected` in `configs/stage1.yaml` describes the download, and the verifier compares
the membership it sees against those totals minus the ten exclusions.

**Gate.** `tests/test_exclusions.py`: exactly one side of each of the ten pairs is dropped, no
train frame is dropped, the per-split drop counts are 0 / 4 / 6, applying the list leaves no pair
spanning two splits, and an entry naming the wrong side is refused rather than applied.
