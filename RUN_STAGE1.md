# Running Stage 1

Stage 1 is the ground the rest of the thesis stands on: the datasets, the verified labels, the
data card, and the frozen-detector baseline every restoration delta is subtracted from. It is one
step of the pipeline now, not a script you remember to run afterwards.

```bash
python run_grid.py              # the whole pipeline, Stage 1 included as step 2
python run_grid.py --skip-stage1  # leave Stage 1 out
```

**What the step runs, in order.** The download, the verification, the label conversion and the
manifest are step 1 of the same command, so Stage 1 picks them up from there rather than
repeating them:

| Step | What it does | Run by |
| --- | --- | --- |
| the download | ExDark images from the configured mirror; the authors' annotation archive checked against the size and md5 `configs/stage1.yaml` pins | `scripts/download_data.py`, step 1 |
| the verification | the official totals, the split and the per-class counts | `scripts/verify_data.py`, step 1 |
| the conversion | the split the config names, minus the committed exclusions, into YOLO and COCO-space trees | `scripts/convert_labels.py`, step 1 |
| the manifest | one sha256 per image, so a run can name the exact files behind its numbers | `scripts/make_manifest.py`, step 1 |
| the data card | the dataset's descriptive numbers and figures | `scripts/make_data_card.py`, step 2 |
| the baseline | the frozen COCO detector on the raw test split, three preprocessing variants, one row per model and variant | `scripts/run_baseline.py`, step 2 |

The detector weights are fetched on first use and checked before they are loaded: a pinned name
is resolved to a file whose byte size and sha256 are the published ones
(`src/external.py`, `DETECTOR_WEIGHTS`), and a local file that does not match is not used.

**A stale tree is rebuilt, not refused.** The converted tree is derived, and an exclusion added
after it was built leaves a frame in it that the split no longer names - the archived baseline of
12 December was measured on 2,563 frames for exactly that reason, where this config's split is
2,557. Step 2 re-derives the membership from the raw split list and the exclusion file, and when
the tree disagrees it re-runs the conversion and the manifest before anything is scored. A tree
that still disagrees after that stops the run instead of producing a number.

**Where the numbers land.** `<runs root>/<stamp>_baseline/` holds `results.csv`,
`results_strata.csv`, `results.json`, `summary.md` and the per-variant figures, with the same six
provenance files as every other run: the commit and whether the tree was dirty (`git.json`, and
`provenance.git` in `metadata.json`), the sha256 of the resolved configuration
(`config_hash`, and `provenance.config`), and the package set. The Stage 1 table a run reports is
the one that run measured. `archive/stage1-2026-12-12/` is a record of the 12 December runs on a
different split and is not an input to anything here.

**Nothing in the chain needs a person, with one exception.** There is no licence click: the
images come from a mirror and the annotations from a deposit whose terms are stated in
`README.md`. The exception is a machine that cannot reach either mirror; then the archives have to
be put on disk by hand at the paths `configs/stage1.yaml` names, and the same command runs
unchanged. If a future dataset does need a manual step, this step stops with a message naming it
rather than skipping it quietly.

**`--skip-stage1`.** For a run that already has a baseline, or a machine that cannot fetch the
detector weights. It leaves out the data card and the baseline together, and the run says so in
its log and in its closing summary: the baseline table is then whatever an earlier run measured,
and nothing in this run checks that it is on the split this config names.

**What a smoke run exercises.** `python run_grid.py --smoke` builds four synthetic frames on the
CPU and runs every step on them, so the chain is exercised without the ExDark download and
without a GPU:

| Step | In smoke | How |
| --- | --- | --- |
| the download | no | the synthetic tree stands in for it; the official-totals gate is skipped and says so |
| the verification | no | nothing is verified: the tree is synthetic |
| the conversion | yes | the four frames are converted by the real script, with no exclusion list |
| the manifest | yes | the real script hashes the four frames |
| the data card | no | it describes a whole dataset; four synthetic frames would be a figure of noise |
| the baseline | yes | the real script, one detector, no cross-check, 25 bootstrap resamples |

The numbers a smoke run writes mean nothing; the paths, the run directories, the reconversion and
the provenance are what it proves. `tests/test_stage1_step.py` covers the reconversion in both
directions on a synthetic tree, the order of the card and the baseline, the smoke skip and
`--skip-stage1`.
