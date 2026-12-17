# Restoration before detection

Does making a low-light photograph look better actually help a computer see what is in it?

This repository is the code, data pipeline and measurements behind a master's thesis that asks
that question the hard way. Three restoration networks - an autoencoder, a variational
autoencoder and a generative adversarial network - share one backbone, one training budget and
one parameter count, so the only thing that differs between them is what they are trained to
optimise. Each one's output is then fed to the same object detector on the same low-light test
frames, and the detector's accuracy is compared with what it scores on the untouched frames.

The answer, on these checkpoints: the network that produced the best-looking restorations
produced the worst detections, and every learned restorer scored below the raw frame. With a
frozen detector, mean average precision at IoU 0.5 was 0.6503 on raw ExDark frames against
0.6018 on the GAN's output; with a detector trained on each domain, 0.6881 against 0.6175. The
paper's claim is deliberately narrow: at nearly equal capacity, image quality did not identify
the better input for detection.

## Start here

1. **`PROMPT.md`** - the whole project handed over in one document: the question, the data, the
   three objectives, both protocols, the statistics, every headline number with the run it came
   from, the code map and the order to run it, the repository history that matters for
   reproducing the numbers, and a prompt you can paste into a fresh session.
2. **`docs/PROJECT.md`** - the standing description of the design, stage by stage.
3. **`README.md` section 0** (below) - build the environment and run the pipeline once.
4. **`docs/PAPER_NOTES.md`** - how to read each number, and what the design cannot settle.
5. **The app** - `streamlit run app/streamlit_app.py`, then pick *Compare arms* or *Upload a
   picture* to see raw and restored frames with the detector's boxes side by side.

If you only read one thing before changing code, read `DEFECTS.md`: every fault found while
building this, with the gate that now prevents it from coming back.


**What is in the tree, and in what state.** Stage 1 builds the ground the rest of the thesis stands on: the two datasets, the verified ExDark labels in YOLO format, the descriptive statistics, and the frozen-detector baseline that every later enhancement will be compared against. Nothing is trained in Stage 1, and every number this stage produces comes from a run that is reproducible from the config file.

| What | Where it comes from | Status |
| --- | --- | --- |
| LOL (500 pairs: 485 train / 15 test) | Hugging Face `geekyrakshit/LoL-Dataset` | downloaded, verified |
| ExDark (7,363 images, 23,710 boxes, official 3,000 / 1,800 / 2,563 split; the split a run uses is 3,000 / 1,796 / 2,557 after the ten duplicate frames are taken out of their splits, `configs/exdark_excluded_images.json`) | boxes from the authors' own `ExDark_Annno` release, images from Hugging Face `fuhao7i/ExDark`, split list from the ExDark repository | downloaded, verified, converted to YOLO |
| Baseline: frozen YOLO26s (primary) and YOLO11s (reference) on raw ExDark | published COCO weights, no training | implemented |
| Data card: per-class counts, brightness, image sizes | computed from the converted dataset | implemented |
| Dataset browser and statistics GUI | Streamlit | implemented |
| Stage 2: the three restoration families (AE, VAE, GAN) on one backbone | LOL pairs (485 train / 15 test), 256 px crops | trained by `scripts/train_restoration.py`; resumable, CPU dry run included |
| Stage 3: the frozen detector on the restored ExDark test split | each Stage 2 checkpoint, Stage 1 protocol, one row per checkpoint | `scripts/run_stage3.py`; chunked and resumable, one row or the whole grid |
| Stage 6: protocol B, the detector trained on ExDark | the ExDark training and validation splits, and the frames a Stage 2 checkpoint restored | `scripts/run_stage6.py`; one detector training run per arm, evaluated once on the Stage 3 test split; `RUN_STAGE6.md` |
| Stage 6's per-image records: the same trained detectors, run once more over the test split | the trained detectors a Stage 6 run left behind, and the test split protocol A reports | `scripts/run_stage6_images.py`; chunked and resumable, writes the `per_image.json` Stage 4 pairs frames from; `RUN_STAGE6.md` section 9 |
| Stage 4/5: the seed-level headline, the descriptive image-level rows, effect sizes, transfer coefficient | the rows themselves for the headline; the per-image detections Stage 3 caches for the descriptive rows | `scripts/run_stats.py`; `RUN_STAGE4.md` |

`docs/PAPER_NOTES.md` is the prose a reader of the thesis needs: the protocol against the published conventions, the limitations stated plainly, and how to read each number. `DEFECTS.md` is the ledger of the faults found while building this project, each with the gate that now prevents it from coming back. Read it before changing anything. Mixed precision is off in every training config: on a T4 it cost the run its stability and bought no measurable time, and `DEFECTS.md` and `RUN_STAGE2.md` carry the numbers.

---

## 0. Get the code and run it once

**What this is.** The code, configs and notebooks behind the thesis. Stage 1 builds the two
datasets, the verified labels, the descriptive statistics and the frozen-detector baseline;
Stages 2 to 4 train the three restoration families, measure the detector on their output, and
run the paired statistics. Every number in the thesis comes from a run of one of the scripts
here, and every run records the commit that produced it.

**Clone it.** The repository is public:

```bash
git clone https://github.com/amirmn3m/lowlight-restoration-detection.git
cd lowlight-restoration-detection
```

**Run it, after section 2.** The grid imports `torch` in its first step, so it needs the
environment section 2 builds. On a machine that has not run that install it stops at once with
`ModuleNotFoundError: No module named 'torch'`, raised from `run_grid.py`'s `gate()`; a missing
`ultralytics`, `opencv-contrib-python` or `pandas` fails the same way in the first step that
imports it. There is no dependency guard before that point and no fallback: the first package
that is missing is the error you see. `python scripts/check_gpu.py` is the quickest way to prove
torch and the GPU are there before starting.

One command then runs the whole grid, in order, and is safe to run again after a crash (in VS
Code this is one launch configuration: section 0b):

```bash
python run_grid.py
```

It runs the eight steps as subprocesses of this project's own scripts, so the commands are exactly
the ones section 3 lists: the data (download when absent, verify, convert the labels, hash every image into a manifest), the
Stage 1 step (`RUN_STAGE1.md`: the data card and then the frozen detector on the raw test split,
with the converted tree rebuilt first when it is not the split the config names, and
`--skip-stage1` to leave it out), a
one-step VRAM probe per family, training ae, vae and gan at seed 0 for 100 epochs each with
resume, `eval15` once per trained model, the frozen detector on the raw, gamma, CLAHE and
restored frames, the paired statistics, and then the figures: the dataset's descriptive figures,
the detection grid and the Stage 3 grid, each drawn into a run directory of its own under
`outputs/runs` beside the numbers it describes. That is three training runs and five
restoration rows - the three families and the two published arms - plus the three baseline
variants re-measured at the same working size, at one seed, on `yolo26s`; the timing table in
section 6 is for exactly this grid. It stops before training if the recipe in
`configs/stage2_strong_stable.yaml` is not the approved one.

The figures the training and Stage 3 steps write themselves - the per-epoch curves, the restored
samples, the precision-recall curves and the confusion matrices - land inside the run directory
of the step that produced them, so the figure step only adds the two that need their own run: the
detection grid and the Stage 3 grid. The data card is drawn by the Stage 1 step, before the
baseline it describes; a `--smoke` run skips it, because it describes the whole dataset, and still
runs the baseline and draws both grids from its synthetic tree.

**The grid measures one detector.** `run_grid.py` runs `yolo26s` only. The reference detector
`yolo11s` is a deferred cross-check, not part of the grid: a second detector would double the
most expensive step, so the agreed grid is the primary detector alone. `--models yolo26s yolo11s`
in the examples below runs that cross-check by hand, one row per checkpoint, and no number in
the paper comes from a `yolo11s` row until it has been run.

Two things it will not do quietly. It refuses to run on the CPU: `--device cuda` is the
default, and a machine without a visible GPU stops at the first check with what to do about it,
because a grid on the CPU takes about a day instead of a few hours. And it probes VRAM with one
training step per family before an hour is spent, so a batch size that does not fit in the card
is reported before training starts, not during it. `--allow-cpu` is there for a deliberate CPU
run, and `--smoke` proves the whole plumbing on a synthetic tree in about a minute.

**The test suite** needs no data, no GPU and no download, and takes a few minutes:

```bash
python -m pytest -q
```

**One command that checks the setup.** `scripts/verify_setup.py` runs every check the delivery
needs in one pass and prints one line per check - the interpreter, torch and the GPU, the one
OpenCV that carries BRISQUE, the commit and whether the tree is clean, the configs and the
approved recipe, and the data tree. Anything that failed says what to do about it, and the exit
status is 0 only when nothing that matters failed:

```bash
python scripts/verify_setup.py            # the fast checks, a few seconds
python scripts/verify_setup.py --full     # adds the test suite, the smoke run and the claim index
python scripts/verify_setup.py --data-root D:/thesis/data
```

On the laptop after section 0b's install, before the data is downloaded, it looks like this (the
versions, the GPU and the commit are that machine's; yours will differ):

```text
checking lowlight-restoration-detection at ...
mode      fast: the checks that take seconds (--full adds the suite and the smoke run)

PASS  python          3.11.18 CPython, 64-bit
PASS  torch           2.14.1+cu130 (CUDA 13.0), NVIDIA GeForce RTX 3060 Laptop GPU, 6.0 GB VRAM (5.4 GB free)
PASS  opencv          opencv-contrib-python 4.14.0.94 (cv2 4.14.0), cv2.quality imports
PASS  git             7d7acee on main, clean
PASS  configs         7 stage configs load (base.yaml is the fragment they extend), including stage2_strong_stable.yaml
PASS  recipe          configs/stage2_strong_stable.yaml is the approved recipe (071e18075299)
SKIP  data            nothing at data: the data has not been downloaded yet, and the three data checks below are skipped for that reason
                      -> python scripts/download_data.py (about 1.9 GB, resumable), then run this again
SKIP  data.lol        data/raw/lol/lol_dataset is not there, so LOL has not been downloaded
SKIP  data.exdark     data/raw/exdark is not there, so ExDark has not been downloaded
SKIP  data.converted  data/processed/exdark_yolo holds no conversion_report.json, so the YOLO tree has not been built
                      -> python scripts/convert_labels.py

6 passed, 0 failed, 4 skipped: every check that ran passed; the skipped ones are named above.
```

A `SKIP` is not a failure: it says the check could not run here, and why. The one to read is the
data tree - a fresh clone has not downloaded it, and the three data checks say so instead of
failing. `--full` adds three lines: `tests` (the suite's own pytest summary), `smoke` (the run
directories `run_grid.py --smoke` wrote) and `claims` (`N claim(s) from M run(s) with a report:
0 unmatched, 0 mismatch`, which is the claim index over that smoke run). It never runs the real
training or the real baseline.

**The steps by hand**, if you would rather see the parts (section 3 has the details):

```bash
python scripts/download_data.py      # about 1.9 GB, resumable
python scripts/verify_data.py
python scripts/convert_labels.py
python scripts/run_baseline.py
```

**What it fetches, and from where.** All of it lands in `data/`, which git ignores, and none of
it is in the repository (both datasets carry research-only terms):

| What | Where from |
| --- | --- |
| LOL, 500 pairs (485 train / 15 test) | Hugging Face `geekyrakshit/LoL-Dataset` |
| ExDark images, 7,363 frames | Hugging Face `fuhao7i/ExDark` |
| ExDark boxes, 23,710 | the authors' own `ExDark_Annno` release |
| Detector weights, YOLO26s and YOLO11s | the published COCO weights, fetched by `ultralytics` on first use |

`scripts/download_data.py` is the only thing that fetches data, and `scripts/verify_data.py`
checks it against the published totals and the official split before anything uses it.

**The frozen snapshot.** The tree is tagged `frozen-stage1-2026-12-14`, and the tag points at
the second commit on `main` (`3d83cdf`, 136 files), which is the frozen Stage 1-4 tree. The first
commit (`b5df650`) holds one file, a one-line README: it is the repository's initial commit, not
the snapshot. The tag's name is historical - the snapshot it marks covers Stages 1 to 4.

What the tag marks is the frozen migrated tree, and there is no run artifact in that tree:
`TRUSTED.md` withdraws every measured restoration number produced before the amp-off re-run.
Checking it out gives you the code exactly as frozen, which is what a reader needs to see the code
a later run was made from; it does not reproduce a result. The measured Stage 1 runs of 12 December
2026 arrived on `main` after the tag and are kept there as a frozen copy under
`archive/stage1-2026-12-12/` - seven run directories, with their own README as the provenance -
which is a record of numbers already measured, not an input to anything (section 16).

```bash
git checkout frozen-stage1-2026-12-14
```

What the paper will report, and which file produces each number, is section 15.

Nothing in the code names a path outside the checkout: the project root is found from the file
that is running (`Path(__file__).resolve().parents[1]`), and every data and output path is
resolved from `configs/base.yaml`'s `paths.data_root` and `outputs.root`, which are relative.

## 0b. Running in VS Code (Windows 11)

Steps 1 to 3 are one-time. After them, a run is: open the folder, press F5, pick a
configuration. The `.vscode/` files are committed, so they are already there after the clone:
`tasks.json` holds the install, `launch.json` holds the runs, `settings.json` points the editor at
the project's `.venv`.

**1. Install what VS Code needs.** VS Code, the Python extension (VS Code offers it when the
folder opens; `.vscode/extensions.json` names it), Python 3.11 64-bit, and an NVIDIA driver -
`nvidia-smi` must work in a terminal.

**2. Open the folder, not a file.** File > Open Folder, on the clone. Every run needs the project
root as its working directory, because the configs, the data paths and the run directories are
all relative to it. Keep the path short, such as `C:\thesis\lowlight-restoration-detection`: the
converted dataset paths are deep enough to reach the Windows 260-character limit (section 9).

**3. Install the environment.** Terminal > Run Task > **Setup: install everything (run once)**.
It creates `.venv`, installs PyTorch from the CUDA index, installs the rest of
`requirements.txt`, leaves exactly one OpenCV in the environment and finishes by printing the
GPU. It needs internet and about 6 GB of disk, mostly the CUDA wheel, and takes 10 to 20 minutes
on a normal connection; running it a second time is safe. It runs the commands of section 2, in
an order that matters in two places: PyTorch comes from the CUDA
index, because the PyPI Windows wheel is CPU-only and would make every run 20 to 40 times slower
while still working, and the OpenCV step comes last, because `ultralytics` installs
`opencv-python` on top of `opencv-contrib-python` and would take `cv2.quality` (BRISQUE) with it.
If the last task does not end with the GPU's name and "The pipeline can use this GPU.", stop and
read what it printed.

**4. Run it.** Run and Debug (Ctrl+Shift+D), choose a configuration in the dropdown, press F5
(Ctrl+F5 runs it without the debugger, which is marginally faster for a long run).

| Configuration | What it does | How long |
| --- | --- | --- |
| **0. Check the GPU** | prints Python, torch, the CUDA build, the GPU and its VRAM | seconds |
| **1. Full grid (GPU)** | the whole pipeline: data, the VRAM probe, three training runs, eval15, the detector rows, the statistics, the figures | several hours on the 3060 |
| **2. Smoke run on the CPU (about 1 minute)** | proves the plumbing on a synthetic tree, on the CPU, without touching the real data | about a minute |
| **3. One family, one seed (AE, seed 0)** | one Stage 2 training run: the first real look | one GPU session |

Run **2** once before the full grid: it writes its own tree under `data/smoke` and cannot disturb
the real data. Every number it produces is meaningless, and it says so; what it proves is that
the environment, the resume and the run directories work. For a different family in **3**, change
`ae` to `vae` or `gan` in the configuration's `args`.

The configurations pass the commands of section 3, not variants of them: **1** passes no
arguments at all (`run_grid.py` defaults to `--device cuda` and stops rather than fall back to
the CPU), **2** passes `--smoke`, and **3** is `scripts/train_restoration.py --family ae --seed 0`.
**3** runs the training script and not `run_grid.py` on purpose: `run_grid.py` has no `--family`
flag and rejects one, because it runs the whole grid; the family and the seed are arguments of
`scripts/train_restoration.py`.

**5. When a run stops.** Read the `STOPPED:` block: it names the step, the exit status and what
to do about it. Fix that, then press F5 again with the same configuration. Every step that can
resume, resumes, and nothing already finished is thrown away.

**6. Where the results are.** `outputs/runs/<timestamp>_<stage>/`, listed in the Explorer pane;
`run_grid.py` prints the paths of the table, the statistics report and the figures when it
finishes. Sections 4 and 15 say what each file is.

---

## 1. Prerequisites

* Windows 11, which is what the project was developed and tested against, or Linux. Section 2 gives the setup commands for both. Section 0b (VS Code) is Windows only. A free Colab T4 (section 13) and a free Kaggle GPU (section 14) run the same scripts from a notebook
* Python 3.11 (64-bit) - `python --version` must say 3.11.x
* An NVIDIA GPU with a recent driver. The project targets the RTX 3060 Laptop (6 GB VRAM); `nvidia-smi` must work in a terminal
* At least 12 GB of free disk. The preflight enforces the number (`MIN_FREE_GB = 12.0` in
  `src/preflight.py`) and refuses to start below it; it covers ~1.5 GB of ExDark images, ~350 MB
  of LOL, the run directories and a working margin. The converted datasets are hard links to the
  downloaded images (`conversion.image_mode: hardlink`), so they cost a few megabytes of labels,
  not a second copy; set it to `copy` and you need about 2 GB more
* Internet access for the first download and for the pretrained detector weights

Everything is pinned in `requirements.txt`, and in `requirements-colab.txt` for Colab and Kaggle (the same file: both platforms ship their own torch, so it is left out there).

## 2. One-time setup

In VS Code this is one task (**Setup: install everything (run once)**, section 0b). The commands
below are what it runs, in that order, for anyone working from a terminal.

Run these from the project root: PowerShell on Windows, bash on Linux. The two blocks run the
same four steps in the same order, and only the virtualenv layout differs. Every `python
scripts/...` command in sections 3 to 6 is identical on both platforms; those fences are labelled
`powershell` because the Windows path came first.

```powershell
# 1. virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. PyTorch with CUDA - install this BEFORE the rest, from the CUDA index.
#    The Windows wheel on PyPI is CPU-only and would silently make every run
#    unusably slow.
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

# 3. everything else
pip install -r requirements.txt

# 4. one OpenCV, and it is the contrib build. ultralytics declares opencv-python as a
#    dependency, so step 3 installs that on top of opencv-contrib-python; two distributions
#    share one cv2/ directory, and whichever wrote last decides whether cv2.quality (BRISQUE)
#    is there. Remove all of them and reinstall the pinned contrib wheel last.
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python==4.14.0.94

# and prove it: this prints 4.14.0 and fails if cv2.quality is missing
python -c "import cv2, cv2.quality; print(cv2.__version__)"
```

If PowerShell refuses to activate the environment, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

The same four steps in bash, which is what a Linux reader runs. They were walked in a bash shell
on Ubuntu: the virtualenv, the activation, the pinned contrib wheel and the `cv2.quality` proof
all behave as written, and the CUDA index resolves `torch 2.14.1+cu130` for Linux.

```bash
# 1. virtual environment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 2. PyTorch with CUDA - install this BEFORE the rest, from the CUDA index. On Linux the
#    wheel on PyPI is a CUDA build already, but taking it from the same index keeps one
#    command line and one pin for both platforms.
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

# 3. everything else
pip install -r requirements.txt

# 4. one OpenCV, and it is the contrib build. Same trap as on Windows, and the order is the
#    same: clear all four distributions first, then install the one you want last. A bare
#    server or container has no libGL, and there `import cv2` fails with "libGL.so.1: cannot
#    open shared object file"; on such a machine reinstall
#    opencv-contrib-python-headless==4.14.0.94 instead of the line below, which carries the
#    same cv2.quality and needs no window library.
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python==4.14.0.94

# and prove it: this prints 4.14.0 and fails if cv2.quality is missing
python -c "import cv2, cv2.quality; print(cv2.__version__)"
```

Uninstalling the four and installing one last is not tidiness. Installing the contrib wheel first
and removing the plain one afterwards leaves a broken `cv2`, because the two distributions share
one `cv2/` directory and the uninstall takes part of it with them. What a reader sees depends on
what else was in that directory: walked in a bash shell, one such order ended in
`ModuleNotFoundError: No module named 'cv2'`, and another in a `cv2` that imports but has no
`__version__` and no `cv2.quality`. Both are the same mistake. Clear first, install last.

**Check the GPU before anything else:**

```powershell
python scripts/check_gpu.py
```

It prints the torch version, the CUDA version, the GPU name and its VRAM, and exits with status 1 if PyTorch cannot see a GPU. Fix that before running the pipeline: every script defaults to `cuda` and refuses to fall back to the CPU silently.

## 3. Running the pipeline

Each stage is one command, and each command writes a fresh directory under `outputs/runs/`.

```powershell
# 1. download LOL and ExDark (~2 GB, resumable). ExDark also fetches the authors'
#    ExDark_Annno annotation archive (~5 MB) and uses it for the boxes
python scripts/download_data.py

# 2. check the download against the published ExDark totals and the official split
python scripts/verify_data.py

# 2b. hash every downloaded image once, so any run can name the exact files it used
#     (the notebooks run this right after the conversion step; the order does not
#     matter, it hashes the raw images and conversion does not touch them)
python scripts/make_manifest.py

# 3. convert ExDark annotations to YOLO labels + draw checkable samples
python scripts/convert_labels.py

# 4. descriptive statistics: per-class counts, brightness, image sizes
python scripts/make_data_card.py

# 5. the baseline: frozen YOLO26s and YOLO11s on the raw ExDark test split,
#    every preprocessing variant, with intervals, strata and figures
python scripts/run_baseline.py

# 6. latency and throughput per model, on GPU and on CPU
python scripts/benchmark_latency.py

# 7. the side-by-side detection grid: raw versus preprocessed, boxes drawn
python scripts/make_detection_grid.py

# the GUI: dataset browser, raw-versus-restored comparison, upload-and-detect, statistics
streamlit run app/streamlit_app.py
```

Stage 2 is its own command, and it needs the data from steps 1-3:

```powershell
# 0. write the 440 / 45 split of the 485 training pairs (already committed; --check verifies it)
python scripts/make_lol_split.py --check

# 1. prove the training code works on this machine before spending a GPU-night on it
python scripts/dry_run_stage2.py

# 2. train the families the config lists (ae, vae, gan x seeds 0, 1, 2)
python scripts/train_restoration.py

# 3. or one family and one seed, which is what a first real look costs
python scripts/train_restoration.py --family ae --seed 0

# 4. continue a run a Colab or Kaggle session cut short
python scripts/train_restoration.py --family ae --seed 0 --resume outputs/runs/<run>/last.pt

# 5. the test number: eval15, scored once per trained model, never during training
python scripts/evaluate_stage2.py

# Stage 3: the detector on frames restored by a trained checkpoint. One row per
# checkpoint; point it at every run to build the whole grid. Chunked and resumable.
python scripts/run_stage3.py
python scripts/run_stage3.py --checkpoints outputs/runs/<stamp>_stage2-ae

# the Stage 3 figure: the same scenes raw, restored and with boxes
python scripts/make_stage3_grid.py
# the other half of it: the frames a failure-case table ranks worst, not a sample
python scripts/make_stage3_grid.py --failure-cases outputs/runs/<stamp>_failure_cases/failure_cases_all.csv

# the VAE ablation the config lists but does not run
python scripts/train_restoration.py --family vae --beta-kl 0.0001
```

Useful flags:

| Flag | Where | What it does |
| --- | --- | --- |
| `--dataset exdark` / `lol` | `download_data.py` | download only one dataset |
| `--force` | `download_data.py`, `convert_labels.py` | redo work that already exists |
| `--no-official-totals` | `verify_data.py` | skip the published-count comparison (only for a deliberate subset) |
| `--limit 200` | `make_data_card.py` | measure 200 images per split instead of all |
| `--models yolo26s` | `run_baseline.py` | evaluate a subset of the configured detectors |
| `--variants none gamma` | `run_baseline.py` | evaluate a subset of the preprocessing variants |
| `--no-cross-check` | `run_baseline.py` | skip the Ultralytics comparison pass (faster) |
| `--force-dataset` | `run_baseline.py` | rebuild the COCO-space dataset before evaluating |
| `--verify` | `make_manifest.py` | check the data against an existing manifest |
| `--scenes 6` | `make_detection_grid.py` | how many scenes the grid shows |
| `--device cpu` | `run_baseline.py`, `train_restoration.py` | run without a GPU (slow, correct) |
| `--family ae` / `--seed 0` | `train_restoration.py` | train a subset of the configured grid |
| `--epochs 5` | `train_restoration.py` | override the epoch count (a short run, or extending one) |
| `--resume <run>/last.pt` | `train_restoration.py` | continue a run at the next epoch |
| `--limit-batches 3` | `train_restoration.py` | stop each epoch after three batches (a smoke run) |
| `--beta-kl 0.0001` | `train_restoration.py` | the VAE KL ablation, one value at a time |
| `--checkpoint best` | `evaluate_stage2.py` | score the best-by-validation checkpoint instead of the last |
| `--no-lpips` | `evaluate_stage2.py` | PSNR and SSIM only |
| `--override key=value` | every script except `check_gpu.py`, which takes no arguments | change any config value, e.g. `--override paths.data_root=D:/data` |

### What each stage checks

* **`verify_data.py`** compares the download with the published ExDark numbers: 7,363 images, 23,710 boxes, 3,000 / 1,800 / 2,563 images in the train / validation / test split, and the per-class image counts from the dataset README. It then applies `configs/exdark_excluded_images.json`: ten frames are the same photograph as a frame in another split, and each of them leaves its own split, so the membership a run sees is 3,000 / 1,796 / 2,557 (7,353 images) and the split-size check compares against that. Nothing is deleted: the image stays in the raw tree and in the download's totals (DEFECTS.md D56). It also checks that every LOL dark frame has its bright frame, that every listed image exists on disk, that the annotation source is the authors' own release, and that the converted labels still carry every box. With the authors' files present it re-derives all 23,710 boxes from them and compares each with the line that was written, and it compares the two annotation sources image by image so a source that quietly loses boxes is named. A failure exits with status 1; a discrepancy it can account for (one ExDark image whose header says 1920x2560 while the file is 2560x1920) is reported as a warning and the converter normalises that image by its real size.
* **`convert_labels.py`** writes one YOLO text file per image (normalised `class cx cy w h`), keeps the official split, and drops nothing silently: boxes that stick out of the image are clipped and counted, boxes with no area are counted, and an image with no boxes is kept as a background image and reported.
* **`run_baseline.py`** scores the frozen detectors exactly as the protocol says: confidence 0.001, one fixed NMS IoU of 0.6, 640 px input, for every model, on every configured preprocessing variant (`none`, `gamma`, `clahe`). ExDark's twelve classes are mapped into COCO label space on the *ground truth* (bicycle, boat, bottle, bus, car, cat, chair, cup, dog, motorcycle, person, dining table), so predictions of the other COCO classes have no ground truth and are ignored instead of being counted as false positives. On top of the mAP it reports a bootstrap confidence interval over images, mAP per brightness bin and per object-size bin, and it cross-checks the unprocessed variant against Ultralytics' own evaluator.
* **`make_manifest.py`** writes `data/manifest.json` with a SHA-256 and a byte count per image, and `--verify` compares the data on disk against it, reporting missing, changed and extra files.

## 4. What appears in `outputs/`

Every run gets `outputs/runs/<YYYYMMDD-HHMMSS>_<stage>/` and never overwrites an earlier one: a second run in the same second gets a `-01` suffix instead. A baseline run writes the following, in this order. The directory name in the block is an example, not a run that exists. Every script that starts a run (`check_gpu.py` does not) writes the same first six entries and then its own results.

```
outputs/runs/20261211-093000_baseline/
  1  run.log                    the full log; opened before anything else is written
  2  config.yaml                merged, resolved configuration the run actually used
  3  config.source.yaml         the stage file you pointed at, untouched
  4  metadata.json              command, seed, requested device, Python/torch/Ultralytics versions,
                                GPU name and VRAM, and the provenance record; rewritten at
                                the end with the duration and the outcome
  5  git.json                   commit, branch, whether the tree was dirty
  6  pip-freeze.txt             the exact package set of this run
  7  figures/fig_curves_<model>_<variant>_precision_recall.png              written while
     figures/fig_curves_<model>_<variant>_f1_confidence.png                 each model and
     figures/fig_curves_<model>_<variant>_precision_recall_confidence.png   variant is scored
     figures/fig_confusion_<model>_<variant>_raw.png
     figures/fig_confusion_<model>_<variant>_normalised.png
  8  ultralytics/cross_check/   Ultralytics' own run directory for the cross-check pass, kept
                                because it is where that evaluator writes. Empty unless
                                Ultralytics' plotting is switched on, which the cross-check
                                keeps off; the numbers it produced are in results.json
  9  results.csv                per-class and overall mAP with intervals, latency, parameters
 10  results_strata.csv         mAP per brightness bin and per object-size bin
 11  figures/fig_map50_by_variant.png        the summary figures, drawn once every model
     figures/fig_ap50_per_class.png           and variant has been scored
     figures/fig_map50_by_brightness.png
     figures/fig_map50_by_size.png
     figures/fig_pipeline.png
 12  summary.md                 markdown tables ready for the thesis
 13  results.json               the same, nested, with the class map, environment and cross-check
```

What the other stages add, each in its own run directory:

| Stage | Files |
| --- | --- |
| `verify_data.py` | `verification.json`, every check with its result |
| `convert_labels.py` | `figures/label_samples/`, a handful of images with the converted boxes drawn on them |
| `make_data_card.py` | `exdark/` with `data_card_per_class.csv`, `data_card_images.csv`, `data_card_brightness_histogram.csv`, `data_card_lighting.csv`, `data_card_summary.json` and six figures (`fig_brightness_histogram.png`, `fig_class_counts.png`, `fig_image_sizes.png`, `fig_label_distribution.png`, `fig_box_density.png`, `fig_lighting_distribution.png`); `lol/` with `data_card_lol_pairs.csv`, `data_card_lol_summary.json` and `fig_lol_brightness_pairs.png` |
| `benchmark_latency.py` | `benchmark.csv`, `benchmark.md` (a table that names the hardware), `benchmark.json` and `figures/fig_benchmark.png` |
| `make_detection_grid.py` | `figures/fig_detection_grid.png` |
| `make_manifest.py` | writes `data/manifest.json` rather than a run directory of results; with `--verify` it also writes `manifest_check.json` into the run directory |

The figures a baseline run writes:

| File | What it shows |
| --- | --- |
| `fig_map50_by_variant.png` | mAP@0.5 per model and preprocessing, with the bootstrap interval as error bars |
| `fig_ap50_per_class.png` | AP@0.5 per class for the unprocessed variant, with intervals |
| `fig_map50_by_brightness.png` | mAP@0.5 per brightness bin, per preprocessing, with intervals |
| `fig_map50_by_size.png` | mAP@0.5 per object-size bin, per preprocessing, with intervals |
| `fig_curves_<model>_<variant>_precision_recall.png` | precision-recall curve at IoU 0.5, one line per class |
| `fig_curves_<model>_<variant>_f1_confidence.png` | F1 against confidence |
| `fig_curves_<model>_<variant>_precision_recall_confidence.png` | precision and recall against confidence |
| `fig_confusion_<model>_<variant>_raw.png` | confusion matrix in counts, including background |
| `fig_confusion_<model>_<variant>_normalised.png` | the same, row-normalised |
| `fig_pipeline.png` | the evaluated pipeline, with the preprocessing branch and the planned Stage 2 restoration drawn as planned |

A Stage 2 run writes its own directory per family and seed (example name again, not a run that exists):

```
outputs/runs/20261212-214500_stage2-ae/
  1  run.log                    the full log
  2  config.yaml                merged configuration, including the restoration block
  3  config.source.yaml         the stage file, untouched
  4  metadata.json              command, seed, device, packages, GPU, provenance
  5  git.json, pip-freeze.txt   commit and the exact package set
  6  history.csv                one row per epoch: every loss term, PSNR, SSIM, LPIPS,
                                the dark-frame baseline, the learning rate, seconds
  7  history.json               the same, for a script
  8  last.pt                    the primary checkpoint: generator, EMA, discriminator, both
                                optimisers, the AMP scaler, the history, the RNG states
  9  best.pt                    the best-by-validation epoch, kept as a secondary result
 10  figures/fig_training_<family>_s<seed>.png   loss, PSNR, SSIM (and LPIPS when measured)
 11  figures/fig_samples_<family>_s<seed>.png    low-light / restored / reference frames
 12  results.json               primary and secondary metrics, the split and its fingerprint,
                                the parameter budget, the objective, the KL series, the guard
                                verdict, the checkpoint paths
 13  summary.md                 a short markdown table ready for notes
```

and `evaluate_stage2.py` writes one more directory, `outputs/runs/<stamp>_stage2-test/`, with
`test_table.csv`, `test_table.md` and `test_results.json`: the test split scored once per model,
per family and per seed, with the mean and spread across seeds.

`run_stage3.py` writes the same six entries into `outputs/runs/<stamp>_stage3/`, then
`stage3_table.md`, `stage3_table.csv`, `results.csv` (every row, in the baseline table's own
columns), `results_strata.csv` and `stage3.json`. Each row also leaves its own directory beside the
checkpoint that produced it, `outputs/runs/<stage2-run>/stage3/<detector>__<checkpoint>/`, holding
`row.json`, that row's `results.csv` and `results_strata.csv`, its figures and the resumable chunk
cache. Section 6 describes both.

The training figure draws the loss and the three validation numbers on separate panels, because a loss near 0.1, a PSNR in tens of dB and an SSIM in 0..1 would flatten each other on one axis. The PSNR and SSIM panels also draw the dark frame's own score against the reference, which is the number a restorer has to beat: a curve that never crosses it has learned nothing worth reporting. When EMA is on, both the averaged weights (the reported ones) and the weights before averaging are drawn, so a lagging average is visible instead of being hidden. The training figure a Stage 2 run writes is `plot_restoration_training_history`, which draws the loss, validation PSNR, SSIM and LPIPS with the dark-frame baseline on the same axes; the generic detector-training version was removed because a reader could not tell which of the two had produced the figure in the paper.

### How the baseline is scored

* **Preprocessing variants.** Every configured variant is evaluated for every model, so one run answers whether simply brightening the image already closes the gap. `none` is the untouched ExDark frame and is required; `gamma` applies `out = 255 * (in / 255) ** gamma` through a 256-entry lookup table (gamma < 1 brightens); `clahe` applies contrast-limited adaptive histogram equalisation to the L channel of CIELAB. All three are deterministic and configured in `configs/stage1.yaml` under `evaluation.preprocessing`. Each is one operator at one setting, chosen before the grid and never tuned on the test split, so a delta is a delta for that setting and not a verdict on classical enhancement.
* **Bootstrap intervals.** mAP is recomputed on `evaluation.bootstrap_iterations` resamples of the test images (with replacement), and the percentile interval is reported at `evaluation.bootstrap_confidence`. The seed is fixed, so the interval is reproducible. Resampling images rather than boxes is what keeps the interval honest about image-level variation.
* **Strata.** Each annotated object is placed in a brightness bin (mean luminance of its image) and a size bin (`sqrt(box area) / sqrt(image area)`, so it does not depend on resolution). A bin scores only the objects in it: a detection that matched an object in another bin is ignored, the way COCO's area ranges ignore it, and a detection that matched nothing counts as a false positive in the bin its own box falls in. Dropping those unmatched detections instead would leave each bin with nothing but hits and pin its precision at one. Per-bin intervals use `evaluation.strata_bootstrap_iterations` resamples.
* **Confusion matrix.** Matched class-agnostically at IoU 0.5 and `evaluation.confusion_confidence`, so a car called a truck lands in the car row and the truck column instead of vanishing. The last row and column are background.
* **Which head ran.** YOLO26 ships an end-to-end, NMS-free head, but the released weights load with `end2end=False`, so the numbers come from the one-to-many head with NMS at IoU 0.6. `results.json` records `head` per model (end2end flag, NMS, input size, confidence, IoU, detection cap) instead of leaving it to be assumed, and the run log prints it.
* **Cross-check.** On the unprocessed variant the run compares its mAP with Ultralytics' twice, and records both. The **metric check** re-scores this run's own detections with Ultralytics' matcher (`_match_iou`) and AP code (`ap_per_class`): the detections are held fixed, so a difference there is a difference in the metric itself, and this is the check the verdict rests on. The **end-to-end check** runs `model.val` on the same data yaml with its NMS `multi_label` flag pinned to the single-label convention `model.predict` uses, which exercises the labels on disk, the data yaml and the loader without that convention's offset. Exercised, not validated: it loads and parses the label files, so a malformed file or a frame-geometry mismatch shows up, but it scores the same ground truth this project does, so a wrong box convention or class mapping agrees on both sides. What validates the labels is the per-box re-derivation in `verify_data.py` and the comparison of those boxes against another copy of the same annotations; see the limits below. The two are gated differently, because they measure different things: a **metric** difference above
`evaluation.cross_check_tolerance` (0.005) fails the run outright, since the detections are
identical and only the metric can have moved; the **end-to-end** difference is compared to the same
tolerance and warns above it, and fails only above `END_TO_END_TOLERANCE` (0.10), the limit past
which the two are not scoring the same task. `results.json` records both numbers, the settings behind them (`conf`, `iou`, `max_det`, `imgsz`, both `multi_label` flags, whether the patch was applied), and the per-class AP of both sides, so a later disagreement can be localised to the classes that moved instead of being investigated from scratch.

### Limits of these numbers

Written down so they are not discovered in a viva.

* **Where the boxes come from.** The boxes are the authors' own: `ExDark_Annno`, one text file per image, from the archive the ExDark repository links to and from the Universiti Malaya data repository deposit (DOI `10.22452/RD/JUSQEK`, deposited by Chee Seng Chan). Both copies were downloaded and compared file by file on 2026-12-12 and are byte-identical: 7,363 annotation files, 23,710 boxes. The conversion re-derives every one of those boxes from the authors' file and compares it with the written label, so a lost, moved or relabelled box fails `verify_data.py` instead of surviving into a table.
* **What the cross-check does not cover: the ground truth.** Both halves of the cross-check score the same `ImageRecord` objects, so they share the labels. A box convention read wrong (corners taken for width and height, a half-pixel shift) or a class mapped to the wrong COCO index passes both halves and passes them identically, because the two scorers agree by construction. Measured on a deliberately corrupted ground truth: the difference between the two stays exactly 0.0 while mAP@0.5 moves from 1.0 to 0.0 (boxes halved) or from 1.0 to 0.9167 (one class remapped). So the cross-check is evidence about the metric and, end to end, about the loader and the frame geometry. It is not evidence that the labels are right. The labels are validated by `verify_data.py`, which re-derives all 23,710 boxes from the authors' files, and by comparing those boxes against the mirror's COCO copy, which agrees on 7,362 of 7,363 images (the exception is the image the mirror drops). The parsed convention itself, `class l t w h` plus seven unused columns, was confirmed that way: identical to the mirror's `[x, y, w, h]` on every shared image, so it is not a corner format and carries no half-pixel offset. A methods section should say exactly this and no more.
* **What the mirror cost, and why it is only a fallback.** The `fuhao7i/ExDark` mirror's boxes are an exact copy of the authors': all 23,703 of its boxes matched an official box with zero pixel difference and no class label differed, but it carries 7 fewer, because its annotation file for `2015_00391` is named `2015_00391.jpg.txt` while the image is `2015_00391.JPG`, the one image in the dataset whose annotation and image extensions differ in case. That image is in the *validation* split, so it changes no Stage 1 number, but a run built from the mirror is short those 7 boxes and `verify_data.py` now says so. `scripts/download_data.py` fetches the archive itself under `annotations_source: auto` or `official` and only warns when it cannot, so the authors' files are the ones on disk; `verify_data.py` prints `exdark.annotation_source` with the folder it read, and `convert_labels.py` writes the same value into its conversion report, so a reader can tell which files a run used without opening the code. The mirror remains the fallback for a machine that cannot reach either archive.
* **The intervals are percentile bootstrap intervals over images**, 500 resamples, not BCa intervals. They describe how much the number would move if a different sample of test images had been drawn. They do not include any variance from training, because nothing is trained in Stage 1.
* **Per-bin intervals use 100 resamples** (`evaluation.strata_bootstrap_iterations`), so the error bars on the per-bin charts are coarser than the headline interval. A resample can empty a sparse bin; those resamples are dropped from the interval rather than turning it into NaN, and every bin records how many were dropped (`empty_resamples` in `results_strata.csv`). A bin whose interval is unavailable is hatched in the figure and says so in `summary.md`, rather than showing a bar that looks measured.
* **The bin edges are a choice.** Brightness is cut at 0.10 and 0.20 with a wide 0.20-1.0 bin, because ExDark is dark by construction. Size is cut at 0.05 and 0.15 of `sqrt(box area) / sqrt(image area)`; on a 640x480 frame those are boxes about 28 px and 83 px on a side, close to but not identical to COCO's 32 px and 96 px small/medium boundaries. Different edges give different per-bin numbers; the edges are in the config so a reader can see them.
* **Detections are capped at `baseline.max_det`, set to 1000.** At confidence 0.001 a COCO detector returns about 110 detections per image on ExDark across all 80 classes, with a 95th percentile near 300 and a maximum near 570, measured on 150 test images; Ultralytics' default of 300 truncates a handful of images and truncates a different number for each preprocessing variant, which would confound the none/gamma/clahe comparison. The cap is in the config (`baseline.max_det`, default 1000, so a config written before the key existed still loads), applied to the run and to the cross-check alike, and recorded in `results.json`.
* **One image in the dataset disagrees with its own header.** `2015_05337.jpeg` carries EXIF orientation 6: the annotation file declares 1920x2560 while the stored pixels are 2560x1920, and the boxes are written in the stored frame. The converter now normalises it by the real file size and the evaluator reads pixels with EXIF orientation ignored, so the labels are right. That image sits in the *validation* split, so no Stage 1 number depends on it; Ultralytics' own loader honours EXIF, so if a later stage evaluates the validation split, its cross-check would differ on that single image.
* **One run per model.** The detector is frozen, so repeating a run reproduces the number apart from nondeterministic GPU kernels; there is no seed spread to report for Stage 1, and none should be invented for it.
* **The cross-check against Ultralytics' evaluator** compares like with like, and the convention it had to pin is worth stating in a methods section. This project scores one class per box: `model.predict` keeps the highest-scoring class for each detection. Ultralytics' detection validator does not: `DetectionValidator.postprocess` asks for `multi_label=True`, which turns every (box, class) pair above the confidence threshold into its own detection, so a dark image where the model gives a box 0.30 for dog and 0.29 for horse scores a dog detection under the validator and nothing under the predictor. So a stock `model.val` reads higher than the numbers here, and that is expected rather than a discrepancy. **How much higher is not supported by any surviving artifact.** This paragraph used to quote 0.024 mAP@0.5 with a per-detector pair (0.65089 single-label against 0.67483 multi-label for yolo26s, 0.63339 against 0.66032 for yolo11s); the archived baseline run's `results.json` holds only the matched-convention comparison, no multi-label pair, and the two detectors' gaps do not even agree on one number (0.024 and 0.027). So the gap has to be re-measured before it is quoted, with `model.val` on the same split and the `multi_label` flag switched. What the archive does support, and the two checks say different things. On the **very same
detections**, re-scored with Ultralytics' matcher and AP code (the metric check), the two agree
exactly: `metric_check.difference` is **0.0** on mAP@0.5 in `results.json` of run
`20261212-113742_baseline`, which is what a correct metric looks like when the detections are held
fixed. **End to end**, through `model.val` with the NMS convention pinned, Ultralytics reads 0.65105
against this project's 0.65089: `difference` **0.00017** on mAP@0.5 and `difference_95` **0.00094**
on mAP@0.5:0.95, the residue of the two pipelines' image transforms (the predictor upscales images
whose long side is under 640, the val dataset pads them). Quote the metric check as the agreement of
the metric and the end-to-end number as the agreement of the pipelines; they are not the same
statement. The tolerance is 0.005 for that reason: the metric check has no reason to differ at all, so a wider one leaves room for a real disagreement to pass unnoticed, which is why `tests/test_crosscheck.py` pins the matcher and the AP code and why its real-image test asserts that mAP is above zero - a fixture that scores zero on both sides agrees whatever the metric does.

## 5. Stage 2: the three restoration families

The question this stage answers is whether low-light restoration actually helps a detector. To answer it, three families are trained on one backbone, on one data pipeline, with one budget, so that the only thing that differs between the runs is the training objective.

**One recipe is the comparison.** `run_grid.py` trains `configs/stage2_strong_stable.yaml` and
refuses to start if that file's recipe fingerprint is not the approved value
(`APPROVED_RECIPE_FINGERPRINT` in `src/preflight.py`). The other two files are not alternatives
for the grid: `configs/stage2.yaml` is the base recipe and the default for
`scripts/train_restoration.py` when no `--config` is given, and `configs/stage2_strong.yaml` is
the earlier strong recipe, kept for the records in `RUN_STAGE2_STABLE.md`. A run trained from
either of them is not a grid row: the grid selects a finished run by its recipe fingerprint, so
such a run is skipped with the reason printed instead of being measured as if it were the
approved recipe.

### The backbone

`src/models/` holds it. Three down stages and three up stages at 32-64-128 channels, a spatial attention block after each of the six stages, the bottleneck at an eighth of the input resolution, and a sigmoid head so a restored frame is in `[0, 1]`, the range the data loader produces and the range PSNR, SSIM and L1 are defined in.

| Family | What differs | Generator parameters |
| --- | --- | --- |
| `ae` | a deterministic 1x1 latent code | 1,560,085 |
| `vae` | the same code, twice: a mean map and a log-variance map | 1,576,597 |
| `gan` | the same generator as `ae`, trained adversarially | 1,560,085 |

The spread is **1.06 percent**, against the 5 percent the proposal allows, and it comes from the one thing that cannot be shared: a VAE needs two statistics per latent element and the others need one. `check_parameter_budget` runs before training starts and raises rather than training a comparison that is secretly a capacity comparison.

The GAN's discriminator is a conditional 70x70 PatchGAN (2.77 M parameters, three stride-2 convolutions and two stride-1 ones, instance norm, leaky ReLU). It is a training device that is thrown away afterwards and is deliberately outside the budget; counting it would make the GAN look twice the size of the autoencoder it shares a generator with. So "capacity matched" is a claim about the three **generators**: the GAN's training procedure differs by construction, with a critic and an ImageNet perceptual term, and that difference is what the family is there to test.

### The objectives

| Family | Loss | Where it is defined |
| --- | --- | --- |
| `ae` | `1.0 * L1 + 1.0 * (1 - SSIM)` | `src/losses.py` |
| `vae` | the same reconstruction `+ 1.5e-4 * KL`, the KL summed over the latent dimensions | `src/losses.py` |
| `gan` | `1.0 * L1 + 1.0 * (1 - SSIM) + 0.1 * perceptual(VGG16) + 0.1 * BCE(D(low, restored), real)` | `src/losses.py` |

The SSIM term is added for every family, `gan` included (`src/losses.py`): the GAN's objective is the autoencoder's reconstruction term plus the perceptual and adversarial ones, and there is no family without it. The weights are `stage2.restoration.loss` in `configs/stage2.yaml`, not constants in a function, so the recipe is part of the run's record. PSNR and SSIM are implemented in `src/image_metrics.py` rather than imported, so the window, the range and the reduction are written down and unit-tested; LPIPS uses the published `lpips` package, because the learned linear weights are what make LPIPS LPIPS, and a run without the package records `null` and says so instead of reporting a different distance under the same name.

### The split: 440 train, 45 validation, and eval15 untouched

LOL ships 485 pairs for training and 15 for testing. Using the 15 to choose the best epoch is model selection on the test set, and the number reported afterwards would be the best of many looks at the same 15 frames. So the 485 are split once, by `scripts/make_lol_split.py`, into **440 train / 45 validation** with a fixed seed, and the result is committed as `configs/lol_split_440_45.json` (440 stems, 45 stems, the seed, and a SHA-256 fingerprint of both lists).

* The trainer reads that file and hands each loader only its half; `eval15` is never opened during training.
* The split is a deterministic function of the sorted stem list and the seed (`stage2.restoration.data.split_seed`), so it is identical on every machine and in every clone. A run never rewrites the file: if the data on disk is not the standard release, the trainer stops, names the pairs that disagree and points at `scripts/make_lol_split.py`, which is the one command that regenerates it. The seed and a SHA-256 fingerprint of the halves go into every run summary and into every checkpoint, and a resume or a family mean that would mix two different fingerprints is refused.
* The trainer also refuses to start if a filename appears in both `eval15` and the train/validation halves.
* The test number comes from `scripts/evaluate_stage2.py`, which loads a saved checkpoint, scores `eval15` once and writes the table. Nothing in the training loop can produce it.

`python scripts/make_lol_split.py --check` verifies the committed file against the data on disk.

### A fixed budget, and what "the result" means

Every family and every seed trains the configured **100 epochs**, and the **last epoch is the primary result** - the number the comparison uses. A run that stopped at epoch 62 would not be comparable with one that ran to 91.

Two things are kept beside it:

* **best by validation** - the epoch with the highest validation PSNR, what `best.pt` holds. It is a secondary result, recorded so the two can be compared, and it never decides how long a run is.
* **the divergence guard** - the only thing that can end a run early. It fires on a non-finite loss, a training loss more than 10x its best, or a validation metric that stays more than 5 dB below its best for 10 epochs. When it fires, `results.json` says `budget_completed: false` and the run's numbers are marked incomparable rather than quietly reported. A plateau is not in the list, because a plateau is what a fixed budget expects.

### The loop

* **Data.** The 440 training pairs, random 256 px **crops** from the native 600x400 frames rather than resizing them to a square, which would squash the scene the detector is later run on. The 45 validation pairs are scored whole, at native size, so the PSNR is comparable with the published LOL numbers. Horizontal flip and a plus-or-minus 10 percent brightness jitter, applied identically to both frames of a pair.
* **Optimiser.** AdamW at a peak learning rate of 1e-4 (the proposal's number), weight decay 1e-4, one epoch of linear warmup, cosine decay to 1 percent of the peak, gradient-norm clipping at 1.0, and an EMA of the weights at 0.999.
* **What is reported, stated plainly.** Every number in `results.json`, `summary.md` and the figures is measured with **the EMA average of the generator weights**, not the raw weights of the last step. The raw weights are scored in the same pass and recorded as `val_*_raw`, and both curves are drawn, so a lagging average is visible instead of hidden. The test step reports the EMA weights too, and writes `reported_weights` into every row of its table.
* **Resumability.** Every epoch writes `last.pt` with the generator, the EMA, the discriminator, both optimisers, the AMP scaler, the history, the RNG states and the fingerprint of the 440/45 split; `--resume <run>/last.pt` continues at the next epoch, which is what makes a free Colab or Kaggle session usable for a 100-epoch run. A resume refuses a checkpoint from another family, seed, recipe or split, because continuing one would report a run of a recipe or a data set it was not trained with.
* **Its own health report.** The finished history goes through `src/diagnostics.py`, and the run summary states where the validation metric peaked, whether the loss gap opened, and whether the guard fired.

### The VAE, and the question it invites

The VAE is spatially latent: the bottleneck produces a mean map and a log-variance map at `128 x H/8 x W/8`, the KL is summed over the latent dimensions and averaged over the batch (the textbook formulation), the reconstruction term is L1 + SSIM like the autoencoder, and evaluation uses the mean rather than a sample. That is the only formulation that keeps the backbone identical across the three families.

`beta_kl` is 1.5e-4, and it was chosen by a stated criterion rather than tuned: the KL should be about 10 percent of the loss on the first batch at initialisation, visible enough to shape the latent and not dominant enough to stop the reconstruction training. Measured through the real pipeline at initialisation, the reconstruction is 0.350 (L1 0.183 + 1-SSIM 0.167) and the KL 252.6 nats, so `0.10 * 0.350 / 252.6 = 1.4e-4`, taken as 1.5e-4. The log-variance is not clamped - only `exp(logvar)` is bounded, for overflow - because a clamp on logvar has zero gradient past the bound, so a collapsed posterior could sit on it and stop paying; unclamped, the `-logvar` term grows linearly with a gradient of -0.5 per element. The criterion, the measurement and the reasoning are in `configs/stage2.yaml` and `docs/PAPER_NOTES.md`.

The obvious question - "then how is this different from the autoencoder?" - has a number behind it: the KL is recorded every epoch (`train_kl`, `train_kl_share`, `train_kl_saturated` in `history.json`) and summarised in `results.json` and `summary.md` as its mean over the run, its value at the last epoch, the share it actually took and the fraction of elements at the numerical floor, next to beta. If the first real epoch comes out outside 5 to 15 percent, re-derive beta from that run's own numbers rather than tuning it by hand. The configured ablation is `stage2.restoration.ablation.beta_kl: [0.00015, 0.00003, 0.00075]`, one order of magnitude around the chosen value, run one value at a time with `--beta-kl`; nothing is swept unless it is asked for.

### What the dry run proves, and what it does not

`python scripts/dry_run_stage2.py` writes a synthetic LOL-shaped tree in a temporary directory and trains all three families on the CPU for a few epochs: about 15 seconds on one core for three families at 64 px. It asserts that a forward pass returns a frame of the right shape inside `[0, 1]`, that the backward pass reaches **every** generator parameter with a finite gradient, that `last.pt` and `best.pt` are written, that a resume continues at the next epoch rather than starting over, that both figures come out of that run, and that the separate test step scores the held-out frames and nothing else.

What it cannot prove: how long a real epoch takes, whether batch 8 at 256 px fits in 6 GB, and what the numbers look like on real pairs. Those need the GPU and the downloaded data.

### Overfitting controls for the detector-aware stage

The `stage2` block above the restoration block in `configs/stage2.yaml` (patience counted in mAP, mosaic and mixup augmentation, the detector learning rate) belongs to the detector-aware fine-tuning that comes after this stage. It is kept as written so the two recipes cannot be confused: the restoration trainer reads `stage2.restoration` and nothing else.

The values below are `configs/stage2.yaml`'s, which is the base recipe. **The grid trains
`configs/stage2_strong_stable.yaml`, and that file differs from this table in two values**: weight
decay `0.01` (here `0.0001`) and gradient clip `0.5` (here `1.0`). It also sets `dropout: 0.0`;
this file sets no dropout key at all, so the base recipe's value is the loader's default, `0.0`
(`src/config.py`), and the `0.1` that made dropout worth arguing about belongs to
`configs/stage2_strong.yaml`. A run's own `config.yaml` records which values it used.

| Control | `configs/stage2.yaml` | What it does |
| --- | --- | --- |
| `stage2.restoration.guard.enabled` | `true` | Stop a run that has diverged (never one that has merely plateaued) |
| `stage2.restoration.guard.nonfinite_patience` | `2` | Consecutive epochs with a non-finite loss that end a run |
| `stage2.restoration.guard.explosion_factor` | `10.0` | Training loss this many times its best value ends a run |
| `stage2.restoration.guard.collapse_drop_db` / `collapse_patience` | `5.0` / `10` | Validation PSNR this far below its best, for this many epochs, ends a run |
| `stage2.restoration.optimizer.weight_decay` | `0.0001` | L2 regularisation, the first knob to raise when overfitting |
| `stage2.restoration.optimizer.ema` | `true` | Exponential moving average; the reported checkpoint |
| `stage2.restoration.optimizer.ema_decay` | `0.999` | EMA horizon, ramped in over about eight epochs |
| `stage2.restoration.optimizer.warmup_epochs` | `1.0` | Linear warmup before the cosine decay |
| `stage2.restoration.optimizer.grad_clip_norm` | `1.0` | Gradient-norm clip; a guard, not a knob |
| `stage2.restoration.param_tolerance` | `0.05` | Largest allowed spread between the three generators |

`src/diagnostics.py` reads a finished history and reports, in the run summary rather than only in a plot:

* the epoch where the validation metric peaked, and how many epochs since;
* the gap between the validation loss and the training loss at the start and at the end of the run;
* whether that gap opened, and a plain warning when overfitting is likely, with what to change;
* where the validation metric peaked and how far the last epoch is from it.

It keeps two signals apart: the loss gap (training loss falling while validation loss rises) and the stall (the validation metric peaking and then not improving). A run whose validation loss is simply higher throughout is not accused of overfitting.

### Where ExDark enters

Not in this stage. The supervised training is LOL pairs, because that is the only paired source: PSNR, SSIM and LPIPS all need a reference. ExDark has no bright reference, so the only objective a family could train on there is unsupervised, and an autoencoder or a VAE trained to reconstruct its own input learns the identity. ExDark therefore enters at the next stage, as the detection benchmark the restored frames are scored on, and as a qualitative check of frames the restorer never saw. Training only the GAN on it would break the controlled comparison the thesis rests on, so it is a decision for the supervisor rather than a default.

## 6. Stage 3: the detector on restored frames

Stage 3 is the measurement the thesis turns on: does a restoration network help the detector? One command takes a trained Stage 2 checkpoint, restores the ExDark test split with it, runs the frozen detector on the restored frames, and writes one row that belongs in the baseline table next to `none`, `gamma(0.6)` and `clahe`.

```powershell
# one checkpoint, one row
python scripts/run_stage3.py --checkpoints outputs/runs/<stamp>_stage2-ae

# the whole grid: every finished Stage 2 run under outputs/runs
python scripts/run_stage3.py

# both detectors, from the best-by-validation checkpoints (the yolo11s rows are the deferred
# cross-check; the grid itself measures yolo26s only)
python scripts/run_stage3.py --checkpoint best --models yolo26s yolo11s

# a smoke test: the first 12 test images, nothing cached, on the CPU
python scripts/run_stage3.py --checkpoints outputs/runs/<stamp>_stage2-ae `
    --limit 12 --no-cache --device cpu
```

**What makes a new row comparable to the baseline row above it.** Four things, and each of them is enforced by code rather than by care:

* **The same detector run.** The frames go through `_predict_records`, the function the baseline uses: the same weights, `imgsz`, `conf`, `iou`, `max_det`, batch size, the same filtering to the twelve ExDark classes in COCO space, and the same per-image timings.
* **The same scoring.** `score_records` is the code that produces a baseline row - one mAP implementation, one bootstrap over images, one set of strata, one per-class AP - and the row is written in `results.csv`'s own column layout, so a Stage 3 file concatenates with a Stage 1 file instead of merely looking similar.
* **The same frame geometry.** Every frame, restored or not, goes through the same downscale to `stage3.working_size` (640 by default) before it is preprocessed or restored, and its ground-truth boxes are scaled by the same factor, so object scale and aspect ratio do not move between rows. No restored image is written to disk: the detector consumes each frame in memory. Section 6e has the rule and why it is ours.
* **Two independent checks.** The row re-scores its own detections with Ultralytics' matcher and AP code and records the difference (`metric_cross_check`), and the frame path itself is tested: an identity restorer reproduces the baseline's `none` detections bit for bit (`tests/test_stage3.py`).

**What it costs.** Measured on one CPU core, and estimated for a T4 from those measurements divided by the 20-40x factor this project states for a CPU against a laptop GPU:

| Step | Measured here (1 CPU core) | Measured on a Colab T4 |
| --- | --- | --- |
| Restore 2,557 frames (U-Net, 32-64-128, fp16) | 670 ms per frame at 640x480 | 65 ms per frame, so 2 min 46 s |
| Detect 2,557 frames (YOLO26s, 640 px) | 170 ms per frame | 10.9 ms per frame, so 28 s |
| Score, bootstrap, strata, figures | 3-5 s | 1-2 min |
| **One restored row** | - | **4 min 34 s** (measured on a Colab T4 on 2026-12-13, run `20261213-144346_stage3`; that session's per-image chunks no longer exist, so this is a record of the measurement and not something a reader can re-open - a new row is measured again) |
| **One baseline row** | - | **1 min 50 s to 2 min 51 s** (measured) |
| **One training run** (100 epochs, 440 pairs, 256 px) | - | **about 45 min** (25.8-28.2 s per epoch, measured on a T4 with amp off; `RUN_STAGE2.md` has the five epoch times, and 100 x 27 s is the 45 minutes) |
| **The grid as `run_grid.py` runs it** (3 training runs at seed 0, then 5 restoration rows and the 3 baselines re-measured at the working size) | - | **about 3 hours** (3 x 45 min of training, about 23 min of restored rows and 8 min of baselines; arithmetic on the measurements above, not a measured grid) |

A free Colab session holds that comfortably, and nothing about it has to fit in one session: the run is chunked and resumable.

**Resumable, by chunk.** The split is processed `stage3.chunk_images` images at a time (512 by default, so five chunks over the 2,557 test images). Each chunk's per-image detections are cached beside the checkpoint that produced them, in `outputs/runs/<stage2-run>/stage3/<detector>__<checkpoint>/`, one `chunk_*.npz` per range of images, together with a fingerprint of the settings that produced them. Re-running the same command skips every finished chunk and finishes a row in seconds; a chunk from another detector, another checkpoint or another image size is discarded rather than mixed in. `--no-cache` keeps nothing on disk, `--no-resume` recomputes, `--force` re-measures a row that already exists, and `--cache-dir` puts the cache somewhere else. Nothing else is cached: re-scoring a fully cached row is what a table rebuild costs.

**Frames larger than one forward pass.** At the default working size this cannot happen: a frame whose long side is at most 2048 has an area of at most 2048^2 = 4,194,304 px, which is exactly `stage3.max_restore_pixels`, so no frame reaches the tiling path. The path is still there for a run that raises the working size: a frame above `max_restore_pixels` is restored **at its own resolution in overlapping 1024 px tiles with 128 px of context**, never downscaled. Tiling is exact except within the network's receptive field of a tile seam, which the margin covers, and `tests/test_stage3.py` pins bit-equality with a single pass for the shared backbone; a restorer that declares global context is refused rather than tiled. Before the working-size rule existed, 69 of the 2,563 test frames of the pre-exclusion split took that path, the largest being 4320x3240. Stage 4 refuses to run unless every row, restored and baseline, was scored on exactly the same frames in the same order and at the same working size.

**What a Stage 3 run writes.**

```
outputs/runs/<stamp>_stage3/
  stage3_table.md      the headline table: baseline rows, then one line per family
  stage3_table.csv     the same, per detector and family, with the spread over seeds
  results.csv          every row, in the baseline table's columns
  results_strata.csv   every row's per-brightness and per-object-size bins
  stage3.json          the rows in full: intervals, per-class AP, timings, cross-checks
  run.log, metadata.json, config.yaml, git.json, pip-freeze.txt

outputs/runs/<stage2-run>/stage3/<detector>__<checkpoint>/
  row.json             this row, complete
  results.csv          this row, in the baseline table's columns
  results_strata.csv   this row's strata
  figures/             confidence curves and confusion matrices, as in Stage 1
  chunk_*.npz          the resumable per-image detections, one file per image range
```

The table reports one line per family as the mean and the sample standard deviation over seeds, because a single run says nothing about how much the number moves between runs. Two checkpoints of the same seed (a run and its resumed continuation, or `last` next to `best`) count once, and the extra rows are named in the notes instead of being averaged in as if they were another seed. A row measured on part of the split (`--limit`) is marked as a subset everywhere it appears.

**The figure.** `python scripts/make_stage3_grid.py` draws the same scene raw, raw with the detector's boxes, and restored with the boxes, one column per trained family and seed, for `figures.detection_grid_scenes` scenes drawn from the same deterministic sample the Stage 1 grid uses. It is the figure a reader looks at to judge whether the boxes moved, appeared or disappeared.

A sample is the right figure for the typical case and the wrong one for a null result, which needs the frames where restoration cost the most. `--failure-cases <csv>` draws those instead, taken from the table `scripts/find_failure_cases.py` writes, ranked by the objects each frame loses under any arm; the figure lands as `fig_failure_grid.png` beside the sample, and each row's title carries what that frame lost. The two are different claims and both are printed: the sample says what usually happens, the failure grid says what happened when it went wrong.

## 6b. External restoration arms: Zero-DCE and Retinexformer

The three in-house families answer "which objective helps". These two answer "does a
published low-light restorer help a detector". Both are used at their published weights and
both expose the same interface as the in-house families - a `torch.nn.Module` whose
`forward` takes `[B, 3, H, W]` RGB `float32` in `[0, 1]` and returns `.restored` - so a Stage
3 row, the chunk cache, the tiling and the scoring work on them unchanged.

The weights are **downloaded at run time**, never committed and never vendored
(`.gitignore` refuses `*.pth`), and are verified by byte size and sha256 before the first
forward pass:

| Arm | File | Bytes | sha256 | Licence |
| --- | --- | --- | --- | --- |
| `zero_dce` | `Epoch99.pth`, Li-Chongyi/Zero-DCE | 320,017 | `a4395acb...f74c3612` | CC BY-NC 4.0, non-commercial, academic research only (code **and** weights) |
| `retinexformer` | `LOL_v1.pth`, HF CaiYuanhao/Retinexformer | 6,475,021 | `9b4810dc...a2ff32cd1` | MIT for the code; the checkpoint repository declares no licence of its own |

Both URLs are pinned to a commit or revision, so a moved branch cannot change what this
project measured. `einops` is pinned in both requirements files because the vendored
Retinexformer architecture imports it.

**They are measured through the same Stage 3 loop.** `python scripts/run_stage3.py --external
zero_dce retinexformer` builds each arm from its published weights, records it as
`published: true` with the licence verbatim on every row, and forces `amp` off for it whatever
the config says: the fp16 pass was this project's trainer's defect, and a model that was never
trained here has no such history. The seed on such a row is 0 by convention, and the `published`
flag is what says so.

**Zero-DCE is non-commercial.** Its repository has no LICENSE file and its README states
that the implementation is for non-commercial use only, under Attribution-NonCommercial 4.0.
That covers the code and the published weights. This thesis and its paper are academic,
non-commercial work, so the arm is usable here, but the paper has to say so in the
implementation section, and the weights must not be redistributed with the code. The
architecture is vendored (`src/vendor/zero_dce_model.py`) precisely because the weights
cannot be.

### Prove both arms before they may produce a row

```
python scripts/validate_external.py                 # both arms, CPU, downloads the weights
python scripts/validate_external.py --family zero_dce --cache-dir /content/weights
```

Four checks per arm, and the script exits non-zero if any of them fails: frame-level
equality with the method's own reference implementation on `tests/fixtures/external_frame.png`
(1e-6 Zero-DCE, 1e-5 Retinexformer), range and shape assertions that raise rather than clip,
determinism across two passes, and a 37x53 frame plus the tiling behaviour of that arm. The
same four run offline against seeded weights in `tests/test_external.py`.

### One behaviour that differs from the in-house families

Retinexformer attends over the whole frame, so its output at a pixel depends on every pixel.
Tiling it does not approximate the single pass, it computes a different image.
`src/stage3.py::RestorerTransform` therefore **refuses** to tile a restorer that declares
`GLOBAL_CONTEXT = True` instead of quietly restoring those frames differently. Zero-DCE is
seven 3x3 convolutions with no stride, so it tiles like the in-house backbones.

## 6c. The alpha dose response

A restored row either helps the detector or destroys it, and one number cannot say which
of two different things happened: the restorer's output is wrong, or any change to the
frame hurts this detector. `--blend` shows the detector
`alpha * restored + (1 - alpha) * raw` for each value in `stage3.blend_alphas`
(default 0.25, 0.5, 0.75, 1.0):

```
python scripts/run_stage3.py --blend
python scripts/run_stage3.py --blend --override stage3.blend_alphas="[0.5, 1.0]"
```

What makes those rows comparable and honest:

* **alpha 1.0 is the plain row.** It returns the restorer's frame untouched, not a
  weighted sum that happens to equal it, and it keeps the plain row's name, so a sweep
  cannot put two entries in the table for one measurement.
* **alpha 0 is refused.** That row is the baseline, and Stage 1 already measured it.
* **each alpha has its own identity**: its own cache fingerprint (a chunk from one alpha
  is never served to another), its own row directory, and its own row name
  (`ae(seed=0,alpha=0.5)`).
* **each row records how many frames changed** (`blend_changed_frames`), the effective n
  of that row: a frame the restorer left byte-identical contributes nothing to the
  comparison. It is recorded for every restored row, plain ones included, and the per-seed
  table prints it beside the row. A row whose restorer changed no frame at all is refused
  before it is written, because it would be the baseline row under the restorer's name;
  `measure_row(allow_unchanged=True)` exists only for a deliberate identity control, and
  such a row is written with `status: no_change` and marked in the table as not a result.
* **the curve is not a slope.** The alphas are chosen, not sampled, so the table reports
  rows through fixed points and says so; a slope across them would be a description of
  these rows, not an estimate of a dose response.

## 6d. The quality axis: BRISQUE, pinned

The transfer coefficient is measured against BRISQUE, so which implementation produced the
score is part of the result. `src/quality.py` calls the reference implementation and nothing
else: `opencv-contrib-python` (pinned in both requirements files, because `cv2.quality` is
contrib-only) with the two model files from `opencv_contrib` 4.x, downloaded at run time into
the same cache the external weights use and verified by byte size and sha256:

| file | bytes | sha256 |
| --- | --- | --- |
| `brisque_model_live.yml` | 567,815 | `4c44c7ee...e2782ff4` |
| `brisque_range_live.yml` | 1,356 | `a18427f4...1f914a9c` |

The model files are never committed. `tests/test_quality.py` pins the exact scores the pinned
build produces on `tests/fixtures/external_frame.png` (24.360801696777344, and 44.29161071777344
for the same frame at half brightness), so a version bump that moves the number fails the suite
instead of the paper. It also checks that the axis is computed on luma: a pure colour change
that leaves luma untouched does not move the score.

**Stated limitation, not a footnote: BRISQUE scores luma, so a restorer's colour cast does not
enter the primary axis.** For the in-house families, trained on RGB pairs, that is a small
omission. For the external arms it is a large one - Zero-DCE and Retinexformer are exactly the
methods that shift colour while brightening - so a row where BRISQUE improves and the detector
does not may be saying something about colour this axis cannot see. Any claim about the
external arms has to carry that.

`piq`'s BRISQUE is computed on the same frames and the two orderings are compared with
Spearman (`compare_orderings`). The absolute scales differ and are not compared; what matters
is whether the two order frames the same way, because a slope is read off that ordering. A
disagreement is reported as a property of the metric, and neither implementation is treated as
the correct one.

**The axis reaches the report at image level.** Stage 3 scores BRISQUE on the raw and the
restored frame of every image, through an observer on the detection loop that is off by default
so Stage 1 and the baseline rows are untouched, and writes `quality.json` beside the row's
chunks keyed by image id. `image_level_transfer` regresses the per-image change in AP on the
per-image change in BRISQUE, **paired by image id**: a quality file holding ids the records do
not have raises (it describes another run's frames), and missing ids are refused with the count
named rather than fitted on a subset nobody chose. Because a chunk cache hit skips the frames
the axis needs, giving an observer switches chunk reuse off, and both cache fingerprints carry
the axis.

**The second axis is an amount of change, not a quality score.** LPIPS between the raw and the
restored frame says how far the restorer moved the picture, and a large value is neither good
nor bad on its own; it is stored under `change` in the same file and never merged with the
scores. The report reads the slope on both axes and prints one paragraph per comparison. If they
agree about the sign, that is consistent with a transfer effect and does not establish one,
because the axes are correlated by construction. If they disagree, the coefficient is not
identified by these data, and the report says so rather than keeping whichever axis suits the
argument. If one axis has no slope, that is neither agreement nor disagreement.

## 6e. One working size, and what the network actually sees

Every frame, in every arm, is reduced to one documented working size before it is preprocessed
or restored. `stage3.working_size` defaults to 640. The rule is downscale-only:

* a frame whose long side exceeds the working size is resized with `INTER_AREA` until it fits;
* **nothing is cropped**, because a crop changes which objects are in the frame and the ground
  truth would no longer describe the picture;
* **nothing is upscaled**, because a restorer scored on invented pixels is a different
  experiment, and the detector's own letterbox already handles small frames the same way in
  every arm;
* the ground-truth boxes are scaled by the same factor, so predictions and labels stay in one
  coordinate frame.

**The size comes from the data, not from taste.** The preflight prints a dimension histogram of
the split (`640x480 x2400, ...; largest long side 4320 px`) and recommends a size by one rule:
the modal long side, rounded up to a multiple of 32, clamped to `[640, 2048]`. The data gate
fails when `stage3.working_size` is 0, disagrees with that recommendation, or is outside the
clamp, so a run cannot start on a size the split does not support. The clamps are not taste
either: below 640 the detector's letterbox would upscale the frame straight back, and above 2048
a frame's area would exceed `stage3.max_restore_pixels` and the restore path would tile again.

**What the network is shown is a different number, and both are recorded.** The detector
letterboxes every frame to a square `imgsz` canvas (640x640), preserving aspect ratio and
padding, with `scaleup` on and `rect=False` in `ultralytics==8.4.233`. A 4:3 frame therefore
reaches the network as 640x480 of content inside a 640x640 canvas, in every arm. So the working
size is the resolution a frame was preprocessed or restored at, and `network_input_imgsz` is
what the network saw; every row carries both, and the Stage 4 report prints both, because a
reader who compares our 640 with a paper's 640 needs to know which one it is.

**The baselines are re-measured at the same size.** A restored row at 640 next to a baseline row
measured at native size would differ in geometry as well as in treatment, and no number in that
table could be attributed to restoration. `scripts/run_stage3.py --baseline-only` re-measures
`none`, `gamma` and CLAHE at the working size, both cache fingerprints carry the size, and
`require_same_geometry` stops the statistics before it computes anything if rows disagree.

**Why this convention is ours.** The published conventions are 608 long side with keep-ratio
padding (mmdetection family) and 640x640 (Ultralytics family). Downscale-only at the detector's
`imgsz` is neither, and it is stated as ours in `docs/PAPER_NOTES.md`; what it buys is that no
pixel the network sees was invented.

## 7. The GUI

```powershell
streamlit run app/streamlit_app.py
```

Opens in the browser at `http://localhost:8501`.

* **Dataset browser** - pick ExDark and a split, browse or filter images, see the boxes drawn on the image and the brightness of the raw frame (mean, median, 5th percentile, share of pixels below 0.10, luminance histogram). Switch to LOL to see a dark frame next to its bright reference with the PSNR between them.
* **Compare arms** - one ExDark test frame restored by the newest AE, VAE and GAN checkpoint, with the detector's boxes drawn on the raw frame and on each restored frame in one row, plus whether each arm improved, left unchanged or degraded that frame against the raw one, and which objects it gained or lost.
* **Upload a picture** - the same comparison for any picture from the laptop, for a live demo, with the share of improved, unchanged and degraded frames per arm over the evaluated test set.
* **Stats** - the newest data card (per-class counts, brightness distribution, image sizes, saved figures) and the newest baseline results, as tables and charts.

Both comparison pages end with **Explain this result**: a plain-language report built only from the numbers on screen (what was found, what each restorer found, what was gained or lost, whether this frame is typical of the evaluated set), offered in English and Arabic and downloadable as a text file. The app's palette lives in `.streamlit/config.toml`; it changes no number or threshold.

The comparison pages draw a box only above the confidence shown in the sidebar (0.25 by default, the threshold the confusion matrices use); the detector itself always runs at the protocol's floor of 0.001, which is what mAP integrates, and the caption states both. Matching for the improved/unchanged/degraded verdict is class-aware at IoU 0.5, the same rule the failure-case table counts objects with. Nothing on these pages trains, evaluates or writes a file.

The sidebar takes a config path and an optional data root, so the GUI follows the same configuration as the scripts.

## 8. Tests

```powershell
pytest                       # the fast suite: everything but the slow tests, no downloads, no GPU
pytest -m slow               # the end-to-end runs that load a real detector
pytest -m ""                 # everything, slow included
```

A full environment reports every test passing, with the two `slow` ones deselected. The count is
not repeated here on purpose: it changes whenever a test is added, and a number written into this
file went stale exactly that way. `pytest -q` prints it in the last line. The two deselected are
the tests marked `slow`, which load a real frozen detector and fetch its weights; `-m slow` runs
them and `-m ""` runs everything. `pytest.ini` deselects the `slow` marker by default, so the plain
command never downloads weights. The suite is CPU-bound: 711 tests took about four minutes on a
single CPU core (measured on Python 3.11), less on a laptop with more cores.

The suite covers the label geometry against hand-computed values, the official split, the failure paths that matter (missing image, stem collision, missing LOL pair, out-of-range coordinates), configuration validation, and an end-to-end run over a small synthetic dataset that converts, builds the data card, remaps the labels into COCO space and (in the slow test) evaluates a real frozen detector.

`tests/test_no_drive_ids.py` is the gate on how the project is addressed. It reads every text file
in the tree - code, notebooks, configs and this prose - and fails on a Google Drive file id, on a
Drive download URL in a notebook, or on an absolute path into somebody's home directory. The
project used to travel as a zip addressed by a Drive file id, and every re-upload broke the paths
built on one; the gate is what stops that coming back. It has no exception: the id of the shared
archive folder is recorded nowhere in the tree, this file included, and the gate fails on the shape
of a Drive id rather than on a list of ids somebody remembered to write down.

`tests/test_stage3.py` adds twenty tests around the measurement. Three of them are the ones that matter: a Stage 3 row is written through `write_results`, the function a baseline run uses, and the two files must be equal column for column; an identity restorer must give back the frame the baseline would have detected on, to the last bit, including on a frame whose size needs padding; and a chunked, cached collection must produce exactly the records an unchunked one produces, with the second pass reading them off the disk instead of running the detector again. A quality observer (BRISQUE) is the one case that used to force a recompute, because the frames are what it measures; each chunk now writes its scores to a sidecar beside itself, so a reused chunk brings its scores back with it and the restore is not repeated either.

Two of the slow tests cover the cross-check, and they are the ones that keep it honest. `tests/test_crosscheck.py` pins this project's matching and AP against Ultralytics' own (`_match_iou`, `ap_per_class`) on a fixed synthetic detection set, and builds the NMS disagreement in miniature: one box that clears the confidence threshold under two classes, which the predictor scores once and the stock validator scores twice. `test_cross_check_on_real_images_agrees_and_is_not_vacuous` runs the whole evaluation over twelve real ExDark test images, one per class, fetched from the mirror, and asserts that mAP is above zero as well as that the two agree. That assertion exists because the synthetic fixture cannot fail: on 64x48 noise the detector matches nothing, both evaluators score 0.0000 and a zero-against-zero comparison passes whatever the metric does. That is how a 0.024 disagreement reached a full run unnoticed.

## 9. Windows troubleshooting

**`num_workers` and multiprocessing.** Every script guards its entry point with `if __name__ == "__main__":`, which Windows needs because worker processes re-import the module. If a data-loading run hangs or prints the same log line many times, set the worker count to zero:

```powershell
python scripts/make_data_card.py --override num_workers=0
```

`num_workers: 2` in `configs/base.yaml` is the default; 0 is always safe.

**Long paths.** Windows still limits paths to 260 characters unless it is enabled. A deep project folder plus `data/processed/exdark_yolo_coco80/images/test/...` can get close. Either keep the project near the drive root (`C:\thesis\...`) or enable long paths once, in an elevated PowerShell:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
git config --system core.longpaths true
```

**Out of memory on the 6 GB card.** The baseline is inference only and fits easily at `imgsz: 640, batch: 16`. If a later stage runs out of memory, lower `baseline.batch` first, then `baseline.imgsz`, then the training batch size. Close other GPU users (browsers with hardware acceleration, other notebooks) and check with `nvidia-smi`.

**"CUDA was requested but PyTorch cannot see a GPU."** PyTorch is the CPU build or the driver is missing. Run `python scripts/check_gpu.py`, then reinstall torch from the CUDA index (step 2). Do not work around it by editing the config to `cpu`: fix the install, or pass `--device cpu` deliberately when you mean it.

**The first run downloads things.** Ultralytics fetches the pretrained weights (`yolo26s.pt`, `yolo11s.pt`, about 20 MB each) and a font on first use. Behind a proxy, set `HTTPS_PROXY` before running.

**Hugging Face rate limits.** The ExDark download is 7,363 small files. If it stalls, run `download_data.py` again: `huggingface_hub` resumes and skips what is already on disk.

## 10. Layout

```
configs/            base.yaml (machine settings), stage1.yaml (this stage),
                    stage2.yaml (training controls, extends stage1)
src/
  config.py         typed, validated config loader; unknown keys are errors
  constants.py      ExDark/COCO vocabulary, official totals
  logging_utils.py  logging, run directories
  runtime.py        device selection, seeding, environment metadata
  visualize.py      box drawing and brightness statistics
  cli.py            shared plumbing for the scripts
  datacard.py       descriptive statistics
  metrics.py        matching, COCO AP, bootstrap intervals, strata, confusion matrix
  preprocess.py     the none / gamma / clahe variants
  plots.py          every figure, one style, 300 dpi, tolerant of missing data;
                    apply_style + save_figure are the only way a figure is written
  manifest.py       SHA-256 manifest of the data
  benchmark.py      latency and throughput per model and device
  training.py       training-time measurements (classification top-1), used by Stage 2
  diagnostics.py    overfitting check and early-stopping signal for a finished history
  provenance.py     git commit and pip freeze, per run
  evaluate.py       Stage 1 baseline (protocol A)
  train.py          Stage 2 trainer: the loop, checkpoints, resume, results
  evaluate_restoration.py  Stage 2 test step: a checkpoint scored on eval15, once
  stage3.py         Stage 3: restore a split with a checkpoint, detect, score one row
  losses.py         the three objectives and their pieces (L1, SSIM, KL, perceptual, GAN)
  image_metrics.py  PSNR, SSIM and LPIPS, with the accumulator that averages them
  ema.py            the exponential moving average the reported checkpoint is built from
  models/
    blocks.py       convolution blocks, up/down sampling, spatial attention
    unet.py         the one backbone the three families share, and the parameter count
    discriminator.py  the conditional 70x70 PatchGAN of the GAN family
  data/
    download.py     LOL and ExDark download
    verify.py       integrity checks against the official numbers
    exdark_to_yolo.py  label conversion, COCO label space, visual samples
    datamodule.py   paired (LOL) and unpaired (ExDark) datasets for Stage 2
    synthetic.py    a tiny synthetic LOL tree for the dry run and the tests
    lol_split.py    the 440/45 split of the 485 pairs, and the file that records it
scripts/            one command per stage (see section 3): download, verify, convert,
                    data card, baseline, make_lol_split, train_restoration, evaluate_stage2,
                    dry_run_stage2, run_stage3, stage 3 grid, benchmark, detection grid,
                    manifest, GPU check
notebooks/colab_stage1.ipynb  the same pipeline on a free Colab T4 (section 13)
notebooks/colab_full_grid.ipynb  the whole grid in one notebook, one section per step, from a
                    pinned commit - the notebook the paper's numbers come from (section 13)
notebooks/colab_continue.ipynb  pick a Colab session back up from the runs already on the Drive
                    (section 13)
notebooks/kaggle_stage1.ipynb the same pipeline on a free Kaggle T4 x2 (section 14)
notebooks/kaggle_helpers.py   Kaggle paths, attached-data detection, GPU gate
requirements-colab.txt        the cloud pins: everything except torch, torchvision, streamlit
tests/              pytest suite
app/streamlit_app.py  the inspection GUI: dataset browser, raw-versus-restored comparison,
                      upload-and-detect, statistics
demo/               the demo set's note and record; its images are copied locally, never committed
PROMPT.md           the whole project handed over in one document (section 0 points at it)
LICENSE             MIT licence (section 17)
outputs/            run directories (git-ignored)
```

## 11. Data, licences and attribution

* **LOL** - Wei et al., *Deep Retinex Decomposition for Low-Light Enhancement* (BMVC 2018). The mirror this project downloads from (`geekyrakshit/LoL-Dataset` on Hugging Face) declares `license: unknown` on its card, so there is no stated permission to point at: no licence file, no terms page, nothing. This use is non-commercial academic research, no raw image file is redistributed here, and a paper reports numbers measured on them rather than the images themselves. The one figure rendered from LOL pixels, the pair panel in the 12 December data card, has been removed from the tree: with no stated licence there is no permission to redistribute those pixels, and the panel is regenerated from the data he already has by `scripts/make_data_card.py`. The ExDark figures described in the next entry remain, because that dataset's terms cover scholarly publication of results. A reader who needs a firmer permission than that should ask the authors; this README will not claim one the source does not state. The removed panel is still readable in the repository's public history, since it was committed; removing it from the history as well means rewriting published commits and force-pushing, which is the repository owner's decision and not something this project does on its own.
* **ExDark** - Loh and Chan, *Getting to Know Low-light Images with the Exclusively Dark Dataset* (CVIU 2019). The repository's own terms (`DATASET_TERMS.md`, linked from its README, which GitHub reports as BSD-3-Clause) permit non-commercial academic research, education, benchmarking and scholarly publication, and require the licensor's written permission for commercial use and for a project carried out by, with or under the sponsorship of a for-profit entity. Publication of results is therefore covered. No raw image or annotation file of the dataset is carried: `data/` is git-ignored. The 57 figures under `archive/stage1-2026-12-12/`, 18 MB in total, are rendered from the images - frames with their boxes drawn, the data card, the detection grid - which is the publication of results rather than redistribution of the dataset; they are the only copy of dataset pixels in the repository, and dropping `archive/` from a release would remove it without losing a number. The object annotations are the authors' `ExDark_Annno` release, fetched from the Universiti Malaya Research Data Repository (DOI `10.22452/RD/JUSQEK`, CC0), which is the only source configured - the copy the authors' `Groundtruth/README.md` links to on Google Drive was removed with the rest of the Drive paths, and the mirror's own boxes are the fallback when the archive cannot be reached; the split comes from the authors' `Groundtruth/imageclasslist.txt`, and the copy of that list inside the archive is identical to it. The images come from the `fuhao7i/ExDark` mirror on Hugging Face, with `ShantyCam/exdark` configured as the fallback; `SatwikKambham/ex-dark` also exists but carries 7,361 images, so it would fail the official count check and is not configured.
* **Detectors** - Ultralytics YOLO26, YOLO11 and the `ultralytics` package are AGPL-3.0. AGPL-3.0 restricts redistribution and network service, not the publication of measurements, so this research and its paper are covered; anyone who ships the weights or runs a hosted service on them takes on the copyleft. The repository carries no detector weights: `ultralytics` downloads them on first use.
* **Restoration arms.** The three Stage 2 families are this project's own code, under this repository's MIT licence. The two published arms are used at their published weights, which are downloaded at run time and never committed (`.gitignore` refuses `*.pth`): Zero-DCE's code and weights are CC BY-NC 4.0, non-commercial and academic only, so the arm may be measured and reported here but neither its weights nor its vendored architecture may travel in a commercial redistribution; Retinexformer's code is MIT, and its checkpoint repository declares no licence of its own. Section 6b has the per-arm table. The perceptual term of the GAN uses torchvision's ImageNet VGG16 weights (torchvision is BSD-3-Clause), and LPIPS uses the `lpips` package (Zhang et al., 2018, BSD-2-Clause) with its AlexNet backbone; both are downloaded, not carried.

## 12. Reproducibility notes

* Every run records the seed, the device the config asked for, the GPU name and VRAM, and the versions of torch, Ultralytics, NumPy, OpenCV and Pillow in `metadata.json`. The device a run actually resolved and used is in `results.json` under `settings.device`, which is the field to trust when `--device` was passed.
* Latency numbers are per machine. Compare models inside one run, never across runs on different hardware.
* mAP is computed in `src/metrics.py` from the per-image match records at confidence 0.001 and NMS IoU 0.6, which is what makes the bootstrap interval, the strata and the confusion matrix possible. The unprocessed variant is cross-checked against Ultralytics' own COCO-style evaluator in the same run, and any difference is recorded in `results.json` instead of being hidden.
* Every run writes `git.json` (commit, branch, dirty flag) and `pip-freeze.txt` (the exact installed packages) next to its results, so a table in the thesis can be traced back to the code and the environment that produced it.
* `data/manifest.json` holds a SHA-256 per downloaded image. `python scripts/make_manifest.py --verify` reports missing, changed and extra files, which is how you prove a later run used the same data.

## 13. Running on Google Colab (T4)

The project also runs on a free Colab T4, from the notebook `notebooks/colab_stage1.ipynb`. It is not a fork: every cell calls the same script the Windows setup calls, with the same configuration.

Two other notebooks run on the same T4. `notebooks/colab_full_grid.ipynb` is where the paper's
numbers come from: it walks the grid section by section - the smoke run, the data and the recipe
gate, one section per family, eval15, the detection grid, the paired statistics, the figures - and
zips the numbers with a manifest that names the commit and the device. It checks out one pinned
commit instead of the tip of the branch, so a later push cannot change what a run measured.
`notebooks/colab_continue.ipynb` picks a session back up from the checkpoints and runs already on
the Drive, for when a runtime dies mid-grid. Neither is a fork either: both call the same scripts
this section does.

**Steps, in order.**

1. Nothing, unless the clone needs a credential. The repository is public, so the clone in step 4
   needs no token and no secret. If you are running from a private fork, add a GitHub token with
   read access to it as a Colab secret named `GITHUB_TOKEN` (the key icon in the left sidebar,
   `Add new secret`): the notebook's clone cell reads it when it is set, never prints it, and
   passes it through git's environment rather than the remote URL, so it is never written into
   the checkout. With no secret set, the same cell clones anonymously.
2. In Colab: `File > Open notebook > GitHub` and pick `notebooks/colab_stage1.ipynb` from the
   repository, or upload that one file from your checkout (`File > Upload notebook`). There is
   nothing to put on the Drive: the notebook clones the repository and has no use for a zip.
3. `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`.
4. The notebook checks the GPU, mounts your Drive for the data cache and the results folder,
   clones the repository to `/content/lowlight-restoration-detection` and checks out the tip of
   the default branch (or the commit `PIN` names, when it is set), installs
   `requirements-colab.txt` and then imports every package in a fresh interpreter to prove the
   install took (a kernel still holding the old numpy fails here with the exact fix, not later
   with an unrelated ImportError). It then downloads and caches the data and runs verify,
   convert, the manifest, data card, baseline, benchmark, detection grid and the test suite.
5. The last cell copies `outputs/runs/` to the results folder you name in section 2, so the results survive the session.

**What a full run costs.** Measured on this project's own machine where a number is given, and marked as an estimate where it depends on the T4:

| Step | Time | Basis |
| --- | --- | --- |
| Install the pinned packages | 1-2 min | estimate, pip over Colab's link |
| Data: first session | 5-10 min | measured 18.3 files/s and 3.0 MB/s on the ExDark mirror (953 files, 155 MB, 52 s); Colab's link is usually faster |
| Data: later sessions | 1-3 min | restoring `lowlight-data.tar` (about 1.9 GB) from Drive |
| Verify and convert | under a minute | measured 0.4 s + 2.1 s on the converted tree |
| Data card, every image | 2-4 min | measured 79 s for 3,600 images, so about 160 s for all 7,363 |
| Baseline, both models, three variants | 2-4 min | 15,378 predictions plus 5,126 for the cross-check; estimate for a T4 at 3-5 ms per image, plus about 30 s of CPU work (the 500-resample bootstrap costs 2.8 s per variant, measured) |
| Benchmark and detection grid | 1-2 min | estimate; the CPU rows alone are about 45 s at the measured 146 ms per image |
| Test suite | 2-3 min | every test but the two `slow` ones, which `pytest.ini` deselects; measured about three minutes on one CPU core, and a Colab runtime has two |
| **First session** | **17-28 min** | sum of the above |
| **Later sessions** | **8-15 min** | the data comes from the Drive cache |

**What is different from the Windows setup, and why.**

* **OpenCV takes two steps, not one.** Three distributions provide `cv2` and they all install into the same directory, which pip does not treat as a conflict; `ultralytics` also declares `opencv-python`, so a plain install of the pins puts a second OpenCV back over the headless one. The install cell removes all three, installs the pins, and reinstalls the pinned headless wheel last. Afterwards pip reports `ultralytics`' `opencv-python` requirement as unsatisfied, which is expected: `cv2` comes from the headless wheel.
* **torch is Colab's, not the pinned one.** `requirements-colab.txt` deliberately omits torch and torchvision: Colab ships a CUDA build matched to its runtime, and installing a PyPI wheel over it is the usual way a Colab session ends up on a CPU-only torch. Everything else is pinned to the same versions as `requirements.txt`, and the notebook prints the versions it found.
* **The data lives in `/content`, not on a disk you keep.** `/content` is wiped when the session ends, so the notebook caches `data/` as one tar on your Drive and restores it next time. Turn the cache off with `USE_CACHE = False` in cell 5 if you would rather not spend 1.9 GB of Drive space.
* **No bf16.** A T4 is Turing, so `torch.cuda.is_bf16_supported()` is `False`. Nothing here needs it: the detectors run in fp16, and the notebook prints the answer rather than assuming it.
* **16 GB of VRAM instead of 6.** The T4 has room for the configured batch sizes; on the 3060 the GAN is the family to check first, because it holds a generator, a 70x70 PatchGAN and a VGG16 perceptual pass at once. Nothing is lowered by hand: the grid's own VRAM probe runs one step per family at the configured batch and patch size before training starts, and stops with the measured peak if the card cannot take it, rather than changing the approved batch for you.
* **The GUI is local.** The free runtime exposes no port, so the Streamlit app stays on your machine.
* **Cells do not depend on each other.** The helpers the notebook uses live in `notebooks/colab_helpers.py`, which each cell imports, so running cells out of order fails with a message that says what is missing instead of a NameError.

**What genuinely cannot work there.**

* The Streamlit GUI, for the port reason above.
* A full Stage 2 training run in one session: 100 epochs across three families and three seeds does not fit in a free session. The trainer does resume (`--resume outputs/runs/<run>/last.pt` continues at the next epoch), so the recipe is to run one family and one seed per session and copy `outputs/runs/` to Drive afterwards, which the notebook's last cell already does.
* Anything not copied to Drive before the session ends or disconnects, including a half-finished baseline run. The results cell exists for that reason; run it even when an earlier cell failed.

## 14. Running on Kaggle (T4 x2)

The same pipeline runs on a free Kaggle GPU from `notebooks/kaggle_stage1.ipynb`. It is not a fork either: every cell calls the same script the Windows setup calls, with the same configuration, and `notebooks/kaggle_helpers.py` holds only the Kaggle wiring.

**Steps, in order.**

1. Build the archive from your checkout, on the machine that has it: `python scripts/build_archive.py`.
   It writes `lowlight-restoration-detection.zip` beside the repository and refuses to finish
   unless every file in the tree is in it byte for byte. Then create a private dataset from that
   zip (`kaggle.com/datasets` -> `New Dataset` -> drop the zip in). Kaggle extracts zips on
   upload, so the extracted folder inside the dataset works just as well: the notebook accepts a
   directory that holds `scripts/run_baseline.py` or a `lowlight*.zip`, and refuses to guess when
   two copies are attached.
2. In Kaggle: `Notebooks` -> `New Notebook`, then `File > Import notebook` and pick `notebooks/kaggle_stage1.ipynb`.
3. Right-hand panel, `Session options`: set `Accelerator` to `GPU T4 x2` (two T4 cards of 16 GB each; the pipeline uses the first, `cuda:0`) and `Internet` to `On` (Kaggle offers that only on a phone-verified account). Kaggle retired the P100 in September 2026, so `GPU T4 x2` is the only free accelerator.
4. Top-right `Add Data` -> your dataset -> `Attach`.
5. `Run all`. The first code cell stops with the exact fix if no GPU is visible, and the results section stops if the baseline's own `results.json` does not say `cuda`, so a CPU run cannot be mistaken for a GPU result. The cell that copies the project in also stops if two copies are attached, rather than guessing which code to run.

**What a run costs.** Kaggle gives about 30 GPU hours a week (more at quiet times), 12 hours per session, and 20 GB of auto-saved output.

| Step | Time | Basis |
| --- | --- | --- |
| Install the pinned packages | 1-2 min | estimate, pip over Kaggle's link |
| Data: first session | a few minutes | about 1.9 GB from the Hugging Face mirrors; measured 3.0 MB/s on this machine, usually faster on Kaggle |
| Data: later sessions | seconds | copied from an attached prepared dataset |
| Verify, convert, manifest | under a minute | measured 0.4 s to verify and 2.1 s to convert; the manifest then hashes about 1.9 GB |
| Data card, every image | 2-4 min | measured 79 s for 3,600 images |
| Baseline, both models, three variants | the longest cell | 15,378 predictions plus 5,126 for the cross-check; estimate for a T4, never measured |
| Benchmark and detection grid | 1-2 min | estimate; the CPU rows alone are about 45 s at the measured 146 ms per image |
| Test suite | 2-3 min | every test but the two `slow` ones, which `pytest.ini` deselects; measured about three minutes on one CPU core |
| **First session** | **17-32 min** | sum of the above, about 2 percent of the weekly quota |
| **Later sessions** | **10-15 min** | with the prepared data attached |

The GPU timings are estimates: no Stage 1 run has been made on Kaggle yet, and the first real run is what turns them into measurements. Stop the session when you are done instead of closing the tab, because an idle session keeps burning GPU time.

**What is different from the Colab notebook, and why.**

* **No Drive mount.** Colab caches `data/` as a tar on your Drive; Kaggle has no Drive, so the project arrives as a dataset and the prepared data, if you cache it, is a second dataset. The notebook detects the attached data and skips the download.
* **`/kaggle/working` instead of `/content`.** It is the only directory that survives the session, and it becomes the notebook's output. Everything else, including a half-finished baseline, goes with the session.
* **The accelerator is a per-notebook setting**, not stored in the file (Colab stores the runtime type with the notebook), so it is checked twice: by the first code cell before anything runs, and by the results section against what the baseline recorded.
* **The hardware.** Two T4 cards of 16 GB each (Turing; the first is used). Kaggle retired the P100 in September 2026, so this is the only free accelerator, and a T4 is the same card a free Colab gives, so the configured batch sizes stand unchanged. That is what keeps Kaggle, Colab and the 3060 producing comparable runs. A T4 has no bf16, and nothing here needs it.
* **Internet is off by default** and needs a phone-verified account, where Colab has it on.
* **`requirements-colab.txt`, unchanged.** Same pins, same reason: the platform's torch wins.
* **OpenCV needs two steps here too.** Kaggle ships opencv-python and opencv-python-headless at one version and opencv-contrib-python at another, so the install cell clears all three and reinstalls the pinned headless wheel last. Same code as the Colab cell, from `notebooks/colab_helpers.py`.

**Caching the data, Kaggle's way.** Run the notebook once, then `File > Save Version > Save & Run All (Commit)`. When that version finishes, its output holds the prepared `data/` tree; create a dataset from that folder and attach it next time; the data cell finds it and skips the download. If Kaggle will not build a dataset from a folder that size, skip the cache: re-downloading is only a few minutes.

**What genuinely cannot work there.**

* The Streamlit GUI: Kaggle exposes no port to you.
* A full Stage 2 training run (three families, three seeds, 100 epochs) in one 12-hour session. One family and one seed at a time does fit, and the trainer resumes from `last.pt`, so save `outputs/runs/` as a dataset between sessions.
* Google Drive paths from the Colab notebook, and any step that assumes `/content` exists.
* Anything you did not save: the installed packages and the whole container disappear with the session, so a restart means running from the first cell again.

**How this notebook was checked.** It has not been executed on Kaggle; the timings above say so where they are estimates. What was checked: every code cell compiles, and the bootstrap cell was executed against a simulated `/kaggle` tree with a zip dataset, with an extracted one, with two copies attached (it must refuse), and with nothing attached (it must fail loudly) (`tests/test_notebooks.py`). `tests/test_kaggle_helpers.py` covers the attached-data detection, the copy, the GPU gate and the device read-back.

## 15. What the paper will report, and which file produces each number

One row per number the paper can carry: the quantity, the script that produces it, and the file it
lands in. The grid that produces them runs from `python run_grid.py` on the machine of section 2,
or from `notebooks/colab_full_grid.ipynb` on a cloud GPU (section 13). Every path is a run
directory under `outputs/runs/<stamp>_<kind>/`, written by the run itself. The last column is the
honest one - what exists today, what is withdrawn, and what the grid has not produced yet.

| Number | Produced by | Lands in | Today |
| --- | --- | --- | --- |
| Dataset integrity: 7,363 images, 23,710 boxes, the official 3,000 / 1,800 / 2,563 split and the 3,000 / 1,796 / 2,557 membership after the duplicate exclusions, per-class image counts, 485 / 15 LOL pairs | `scripts/verify_data.py` | `<stamp>_verify/verification.json` | measured on the real data, kept |
| Label conversion: boxes written, clipped, empty and size-corrected images | `scripts/convert_labels.py` | `data/processed/exdark_yolo/conversion_report.json` | measured, kept |
| Data card: per-class counts, brightness histogram, image sizes, lighting, LOL pair brightness | `scripts/make_data_card.py` | `<stamp>_datacard/exdark/data_card_*.csv` and `.json`, `lol/...` | measured, kept (section 16) |
| One SHA-256 and byte count per image, so any run can name the exact files behind its numbers | `scripts/make_manifest.py`, which `run_grid.py`'s data step runs | `data/manifest.json` | the 12 December archive holds no copy; the first grid run writes it, and `--verify` checks the tree against it |
| Baseline mAP@0.5 and mAP@0.5:0.95 per model and preprocessing variant, with bootstrap intervals, per-class AP, brightness and size strata, confusion matrices and the Ultralytics cross-check | `scripts/run_baseline.py` | `<stamp>_baseline/results.csv`, `results_strata.csv`, `results.json`, `summary.md` | measured at native frame size and kept as the Stage 1 record; **not** the row the paper compares against |
| The same rows re-measured at the working size of 640, which is the comparison baseline the statistics pair against | `scripts/run_stage3.py` (any Stage 3 run re-measures them; `--baseline-only` does only them) | `<stamp>_stage3/baseline_reproduction.csv`, the per-variant `baseline_reproduction_<detector>_<variant>.csv`, and the baseline entries in `per_image.json` | **does not exist yet**: no amp-off Stage 3 run |
| Latency and throughput per model per device | `scripts/benchmark_latency.py` | `<stamp>_benchmark/benchmark.csv`, `benchmark.md`, `benchmark.json` | measured, kept as a machine-specific figure |
| Restoration quality per epoch: every loss term, PSNR, SSIM, LPIPS, the dark-frame baseline, the learning rate, seconds | `scripts/train_restoration.py` | `<stamp>_stage2-<family>/history.csv` | **withdrawn**: every checkpoint measured so far was trained with amp on |
| The primary restoration number: the last epoch of the fixed budget, PSNR / SSIM / LPIPS with the EMA weights, beside best-by-validation, the guard verdict, the parameter budget and the KL series | `scripts/train_restoration.py` | `<stamp>_stage2-<family>/results.json` and `summary.md` | withdrawn (amp-on); the amp-off grid has not run |
| eval15 test numbers per family and seed, with the mean and spread across seeds | `scripts/evaluate_stage2.py` | `<stamp>_stage2-test/test_table.csv`, `test_table.md`, `test_results.json` | withdrawn (amp-on) |
| Detection on restored frames: mAP@0.5 and mAP@0.5:0.95 with intervals, per-class AP, per-image timings, the metric cross-check, the working size and the count of tiled or downscaled frames | `scripts/run_stage3.py` | `<stamp>_stage3/results.csv` and `stage3.json`; per row `<stage2-run>/stage3/<detector>__<checkpoint>/row.json` | the one measured row (0.6509 to 0.2586 mAP@0.5) is **withdrawn**: its checkpoint was amp-on |
| The per-image detections every paired test reads | `scripts/run_stage3.py` | `<stamp>_stage3/per_image.json` and each row's `chunk_*.npz` | same status as the row above |
| Per-image BRISQUE on the raw and the restored frame, and LPIPS between them | `scripts/run_stage3.py` (quality observer) | `<row dir>/quality.json` | **does not exist yet** |
| The detection table the paper prints: baseline rows, then one line per family with the spread over seeds | `scripts/run_stage3.py` | `<stamp>_stage3/stage3_table.md` and `stage3_table.csv` | does not exist yet |
| Two levels per comparison: the headline at one point per training run (mean per-seed difference, bootstrap interval, no significance test claimed at three runs) and the descriptive image-level row (Wilcoxon signed-rank p, uncorrected, labelled as not independent replicates), each with rank-biserial, Cohen's dz and a verdict | `scripts/run_stats.py` | `<stamp>_stage4/stats.csv`, `stats.json` and `stats.md` | does not exist yet |
| The dataset-level interval for the change in mAP, labelled against the per-image interval | `scripts/run_stats.py` | `<stamp>_stage4/stats.json` and its section in `stats.md` | does not exist yet |
| Image-level transfer coefficient: change in AP against change in BRISQUE, paired by image over the 2,557 frames, with LPIPS as the secondary axis and the sign check | `scripts/run_stats.py` | `<stamp>_stage4/stats.json` (`image_level`) and `stats.md` | does not exist yet |
| Family-by-seed transfer coefficient: change in mAP against change in LPIPS at one point per family per seed | `scripts/run_stats.py` | `<stamp>_stage4/stats.json` (`transfer_coefficients`) | does not exist yet, and with one seed it is a cross-family slope |
| Baseline reproduction: the re-measured baseline against the Stage 1 row, field by field | `scripts/run_stage3.py` | `<stamp>_stage3/baseline_reproduction.csv` and `.json` | does not exist yet |
| The figures: the dataset's descriptive panels - per-class counts, brightness histogram, image sizes, box density, label distribution, lighting, LOL pair brightness | `scripts/make_data_card.py`, run by `run_grid.py`'s Stage 1 step (step 2, before the baseline it describes) | `<stamp>_datacard/exdark/fig_*.png`, `<stamp>_datacard/lol/fig_*.png` | measured on the real data; the 12 December copy is in `archive/stage1-2026-12-12/` (section 16), and a grid run draws them again |
| Training curves and restored samples, per family and seed | `scripts/train_restoration.py`, inside the training step | `<stamp>_stage2-<family>/figures/fig_training_<family>_s<seed>.png` and `fig_samples_<family>_s<seed>.png` | drawn by every training run; the amp-off grid has not run |
| Per-row detection curves and confusion matrices: precision-recall, F1 against confidence, the confusion matrix raw and normalised | `scripts/run_stage3.py`, inside the Stage 3 step | `<stamp>_stage3/figures/`, and each row's `<stage2-run>/stage3/<detector>__<checkpoint>/figures/` | does not exist yet |
| The detection grid: the same scenes raw, gamma and CLAHE, the detector's boxes drawn on each | `scripts/make_detection_grid.py`, run by `run_grid.py`'s figure step after the statistics | `<stamp>_detection_grid/figures/fig_detection_grid.png` | the 12 December grid is in `archive/stage1-2026-12-12/20261212-115610_detection_grid/`; a grid run draws it again, from its own scenes |
| The Stage 3 grid: the same scenes raw and restored, boxes drawn on each, one column per trained restorer | `scripts/make_stage3_grid.py`, run by `run_grid.py`'s figure step after the statistics, with the checkpoints the Stage 3 run measured | `<stamp>_stage3-grid/figures/fig_stage3_grid.png` | does not exist yet: it needs an amp-off Stage 3 run to draw from |
| The failure grid: the frames the failure-case table ranks worst, raw and restored, boxes on each, one row per frame with what it lost in the title | `scripts/make_stage3_grid.py --failure-cases <stamp>_failure_cases/failure_cases_all.csv` | `<stamp>_stage3-grid/figures/fig_failure_grid.png` | does not exist yet: it needs an amp-off Stage 3 run and the failure-case table, which is written from that same run |
| The recipe: the optimiser, schedule, epochs, augmentation, losses and seeds each run used, one column per run, with the settings the runs disagree on named | `scripts/make_recipe_table.py` | `<stamp>_recipe/recipe.csv`, `recipe.md`, `recipe.json` | no run yet, so the table is planned until the grid trains; `--planned` writes the config file's recipe and labels it as planned |
| Baseline curves and confusion matrices at native frame size | `scripts/run_baseline.py` | `<stamp>_baseline/figures/...` | the 12 December figures are in `archive/stage1-2026-12-12/20261212-113742_baseline/`; not part of the grid |

The figure step draws the figures whose numbers come from the grid's own runs: the data card, the
detection grid and the Stage 3 grid. It does not draw the Stage 1 baseline figures or the latency
figure, because those belong to `run_baseline.py` and `benchmark_latency.py`, measurement stages of
their own: the baseline rows they describe are the native-size ones the paper does not compare
against, and the latency table is machine specific. Training curves and per-row detection figures
are not missing either - the training and Stage 3 steps write them into their own run directories.

**Nine artifacts this table does not list, because the run does not produce them.** Five are
paper tables: the capacity table (parameters and MACs), the minimum detectable effect, the
failure-case table, the compute table and the recipe table, built as
`scripts/make_capacity_table.py`, `scripts/make_mde.py`, `scripts/find_failure_cases.py`,
`scripts/make_runtime_table.py` and `scripts/make_recipe_table.py`. Four
are the tables a reader rebuilds to check a number rather than to print it:
`scripts/make_per_image_table.py` (one row per frame, arm and class), `scripts/make_frame_list.py`
(each row's frames with their sha256), `scripts/make_claim_index.py` (every printed number and the
field it came from) and `scripts/make_restoration_pixel_summary.py` (what each arm did to the
pixels). Each writes a run directory of its own; none is a step in `run_grid.py`, and
`RUN_STAGE3.md` section 4 carries the four reader tables' commands. `docs/PAPER_ARTIFACTS.md` lists
every table and figure the paper needs in the order it appears, with what produces each one, the
filename it lands as, and its status today - including the questions that are not artifacts at
all.

One distinction in that table is easy to get wrong. The baseline lines printed at the top of
`stage3_table.md` are the run's **own** re-measurement of `none` / `gamma` / `clahe` at
`stage3.working_size`, the same rows it writes to `baseline_reproduction.csv` and the same ones the
paired statistics compare against; `require_same_geometry` refuses a table that mixes sizes. The
Stage 1 rows are the native-size ones, they are not the comparison baseline, and nothing in Stage 3
reads them into the table. The two must not be quoted as the same number.

A new run's files still never enter the tree: `outputs/` is git-ignored, and a results file left
there would be a number nobody can re-derive from the code beside it. The seven Stage 1 runs of
12 December 2026 are the exception, and only as a frozen copy: `archive/stage1-2026-12-12/` holds
them, with its own README as the provenance, because the numbers and the figures they support
should travel with the code that produced them. Nothing resolves a path into that directory. It is
a record, not an input, and section 16 says where the rest are kept.

## 16. Where the measured results live

The results go in one folder in Amir's own Google Drive, and which folder that is comes from the
notebook's configuration cell (`DRIVE_RESULTS_DIR`, section 2), not from the code: no folder name
and no folder id is committed, and a session that has not been given the folder stops and names
that cell instead of guessing one. A folder found by its name or by what is inside it can belong to
another account that shared it with this one, and its baseline cache may have been measured on a
different split, which is a wrong number in a table rather than a missing file. A frozen copy of
the seven Stage 1 runs of 12 December 2026 is in this repository at
`archive/stage1-2026-12-12/` (its README is the provenance). The folder holds:

| Run | What it holds |
| --- | --- |
| `20261212-111151_download` | the download log and the mirror it used |
| `20261212-113252_verify` | `verification.json`: the totals, the split and the per-class checks |
| `20261212-113259_convert` | the conversion report and the label samples |
| `20261212-113321_datacard` | the data card CSVs, the JSON and six figures |
| `20261212-113742_baseline` | `results.csv`, `results_strata.csv`, `results.json`, `summary.md` and the figures |
| `20261212-115436_benchmark` | `benchmark.csv`, `benchmark.json`, `benchmark.md` |
| `20261212-115610_detection_grid` | `figures/fig_detection_grid.png` |

These folders, and the copy in `archive/`, are an archive of the Stage 1 runs, not an input to
anything: no script resolves a path into them, and a session gets its own numbers by running the
scripts again. What is trusted in
them is `TRUSTED.md`'s business, and it comes out like this: the dataset checks, the data card, the
manifest, the parameter counts and the measurement machinery are kept; the baseline rows are kept
as Stage 1 measurements; every Stage 2 checkpoint and every PSNR / SSIM / LPIPS or detection number
taken from one is withdrawn, because those checkpoints were trained with mixed precision on.

**The baseline in that folder is not the baseline the paper compares against.** Those rows were
measured on frames at their native size. The row a restored row is compared with is re-measured at
the working size of 640 inside Stage 3 (section 6e), because a restored row at 640 beside a
baseline at native size would differ in geometry as well as in treatment; `require_same_geometry`
refuses to compute the statistics while the two disagree. So read the 12 December baseline as the
Stage 1 record of what the frozen detector does on ExDark, and take the comparison baseline from
the Stage 3 run.

The same numbers are also kept in a Drive folder, so a session can read them without the
repository. Nothing in this file names that folder, by id or by name: an id changes whenever the
file behind it is edited and is reachable by anyone who reads this file, and a name is what a
search matches, and a search cannot tell this project's folder from another account's. The session
gets it from `DRIVE_RESULTS_DIR` in its own configuration cell, and the code reads nothing outside
it: the scripts produce their own numbers, and `archive/` is the copy this repository owns. The
copy under `archive/` is what makes the archive survive whatever happens to the Drive folder,
because git history keeps the numbers as they were measured.

`tests/test_no_drive_ids.py` refuses Drive ids anywhere in the tree for the reason section 8 gives,
and it makes no exception for this file.

## 17. License

This project is released under the MIT License; the full text is in [`LICENSE`](LICENSE). The datasets and the pretrained detectors keep their own terms, described in section 11, and are not covered by it.
