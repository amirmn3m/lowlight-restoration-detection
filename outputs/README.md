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
