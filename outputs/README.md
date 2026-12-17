# outputs/

Every script writes into a new directory `outputs/runs/<timestamp>_<stage>/` and
never overwrites an earlier run. A run directory contains:

A run directory is written in this order, and every script that starts a run
(`check_gpu.py` does not) writes the first six entries:

| File | Written by | What it is |
| --- | --- | --- |
| `run.log` | every script | the full log, including warnings |
| `config.yaml` | every script | the merged, resolved configuration the run actually used |
| `config.source.yaml` | every script | the untouched stage file you pointed at |
| `metadata.json` | every script | timestamps, command line, seed, Python/torch/Ultralytics versions, GPU name and VRAM, provenance (`provenance.git`: commit, branch and whether the tree was dirty, or why git could not be read; `provenance.config`: the sha256 of the resolved `config.yaml` and of `config.source.yaml`, also at the top level as `config_hash`); rewritten at the end with the duration and outcome |
| `git.json` | every script | commit, branch and whether the tree was dirty |
| `pip-freeze.txt` | every script | the exact package set of this run |
| `figures/fig_curves_*`, `figures/fig_confusion_*` | `run_baseline.py` | curves and confusion matrices per model and variant |
| `ultralytics/cross_check/` | `run_baseline.py` | Ultralytics' own validation artefacts |
| `results.csv`, `results_strata.csv`, `results.json`, `summary.md` | `run_baseline.py` | per-class and overall mAP with intervals, strata, latency, parameters |
| `figures/fig_map50_*`, `figures/fig_ap50_per_class.png`, `figures/fig_pipeline.png` | `run_baseline.py` | the summary figures |
| `verification.json` | `verify_data.py` | every check with its result |
| `figures/label_samples/` | `convert_labels.py` | annotated sample images |
| `exdark/`, `lol/` | `make_data_card.py` | data card CSVs, summary JSON and figures |
| `benchmark.csv`, `benchmark.md`, `benchmark.json`, `figures/fig_benchmark.png` | `benchmark_latency.py` | latency and throughput, with the hardware named |
| `figures/fig_detection_grid.png` | `make_detection_grid.py` | the side-by-side detection grid |
| `manifest_check.json` | `make_manifest.py --verify` | missing, changed and extra files |

`outputs/runs/` is ignored by git; the numbers that matter go into the thesis,
not into the repository.

## The runs are kept on Drive

`outputs/runs/` is not in this repository: it is results rather than code, it grows
with every run, and the checkpoints a training run writes (`last.pt`, `best.pt`)
are hundreds of megabytes each and are reproduced by training. The complete set of
runs is kept outside git, in one archive on Google Drive:

| | |
| --- | --- |
| File | `results-backup.zip` |
| Size | 67,023,208 bytes, 505 files |
| Link | https://drive.google.com/file/d/15DB05NqanSF0SW2orHr4AE0jEIVF5Vuh/view |

The archive was taken from `outputs\runs` on 17 December 2026. Model checkpoints
(`*.pt`) and `*.npz` arrays were excluded when it was made; everything else is in
it: every `run.log`, resolved and source `config.yaml`, `metadata.json`, `git.json`,
`pip-freeze.txt`, every CSV, JSON and Markdown metrics table, and every figure. The
`weights/` directories are present but empty for the same reason.

## Runs in the archive

Twenty-one run directories, in the order they were written. The command is the one
recorded in each run's `metadata.json`.

| Run directory | Command | Output |
| --- | --- | --- |
| `20261216-130303_download` | `download_data.py` | log and config only |
| `20261216-132812_verify` | `verify_data.py` | `verification.json` |
| `20261216-132914_convert` | `convert_labels.py` | twelve annotated label samples under `figures/label_samples/` |
| `20261216-133018_verify` | `verify_data.py` | `verification.json`, re-run after conversion |
| `20261216-133622_datacard` | `make_data_card.py` | ExDark and LOL data cards: six CSV and JSON summaries and six figures |
| `20261216-134303_baseline` | `run_baseline.py --models yolo26s` | `results.csv`, `results_strata.csv`, `results.json`, `summary.md`, per-class AP, curves and confusion matrices for the three variants, `ultralytics/cross_check/` |
| `20261216-135045_stage2-ae` | `train_restoration.py --config configs\stage2_strong_stable.yaml --family ae --seed 0` | `history.csv`, `history.json`, sample and training figures, `checkpoints.json`, `summary.md`, and a Stage 3 evaluation of the last checkpoint |
| `20261216-153151_stage2-vae` | `train_restoration.py --family vae --seed 0 --config configs\stage2_strong_stable.yaml` | the same set for the VAE |
| `20261216-164745_stage2-gan` | `train_restoration.py --family gan --seed 0 --config configs\stage2_strong_stable.yaml` | the same set for the GAN |
| `20261216-192615_stage2-test` | `evaluate_stage2.py` | `test_results.json`, `test_table.csv`, `test_table.md` |
| `20261216-192741_stage3` | `run_stage3.py` | `per_image.json`, `results.csv`, `results_strata.csv`, `stage3.json`, `stage3_table.csv`, `stage3_table.md`, the baseline reproduction tables, per-image curves and confusion matrices |
| `20261216-200445_stage4` | `run_stats.py --stage3-run outputs\runs\20261216-192741_stage3` | `stats.csv`, `stats.json`, `stats.md` |
| `20261216-202005_stage3-grid` | `make_stage3_grid.py` | `figures/fig_stage3_grid.png` |
| `20261216-202422_stage6` | `run_stage6.py` | four arms (`none`, `ae`, `vae`, `gan`), each trained and evaluated: `train/` and `eval/` per arm with histories, curves, confusion matrices and `results.csv`; `arms.json`, `membership.json`, `stage6.json`, `stage6_table.csv`, `stage6_table.md` |
| `20261217-143155_stage4` | `run_stats.py --stage3-run outputs\runs\20261216-202422_stage6` | `stats.csv`, `stats.json`, `stats.md`, over the Stage 6 run |
| `20261217-143520_recipe` | `make_recipe_table.py` | `recipe.csv`, `recipe.json`, `recipe.md` |
| `20261217-143629_capacity` | `make_capacity_table.py` | `capacity.csv`, `capacity.json`, `capacity.md` |
| `20261217-143736_failure_cases` | `find_failure_cases.py` | `failure_cases.csv`, `failure_cases.json`, `failure_cases.md`, `failure_cases_all.csv` |
| `20261217-143906_claim_index` | `make_claim_index.py` | `claims.csv`, `claims.json` |
| `20261217-144028_claim_index` | `make_claim_index.py` | `claims.csv`, `claims.json`; the later of the two claim-index runs |
| `20261217-144243_runtime` | `make_runtime_table.py` | `runtime.csv`, `runtime.json`, `runtime.md` |

Each run's `metadata.json` and `git.json` name the commit it was made from. All of
these runs record commit `b57cd1c01663`, which is no longer reachable in this
repository after the history rewrite on 17 December 2026; the files the runs
produced are unaffected.
