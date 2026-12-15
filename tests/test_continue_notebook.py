"""colab_continue.ipynb: every cell compiles and points at things that exist.

These are the checks that would have caught, before a session did: a cell calling a
helper with the wrong signature, a cell reading a summary key that does not exist, a
training cell that ignored the approved recipe, and a copy cell that left the evidence
behind (D14).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.config import Config, load_config
from src.data.exclusions import configured_split_sizes, count_splits, split_membership

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "colab_continue.ipynb"


def _cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_every_code_cell_compiles() -> None:
    for index, source in enumerate(_cells()):
        compile(source, f"cell{index}", "exec")


def test_every_script_and_config_a_cell_names_exists() -> None:
    for source in _cells():
        for ref in set(re.findall(r"(?:scripts|configs)/[\w.]+", source)):
            assert (ROOT / ref).exists(), f"the notebook names {ref}, which is not in the project"


def test_no_cell_reads_a_summary_shape_that_does_not_exist() -> None:
    joined = "\n".join(_cells())
    assert 'summary.get("runs"' not in joined and "summary.get('runs'" not in joined
    assert "newest_resumable(\"stage2\"" not in joined


def test_training_uses_the_approved_recipe_with_amp_off() -> None:
    training = next(s for s in _cells() if "train_restoration.py" in s)
    assert "configs/stage2_strong_stable.yaml" in training
    cfg = load_config(ROOT / "configs" / "stage2_strong_stable.yaml", [])
    assert cfg.stage2.restoration.amp is False
    assert cfg.stage2.restoration.determinism is True


def test_the_copy_cell_carries_the_baseline_evidence() -> None:
    """The baseline per-image records live outside outputs/runs, and used to be left behind."""
    helper = (ROOT / "notebooks" / "colab_helpers.py").read_text(encoding="utf-8")
    assert 'project / "outputs" / "cache"' in helper
    assert 'target / "cache"' in helper
    assert "archive_source.json" in helper


@pytest.mark.parametrize("name", ["stage2.yaml", "stage2_strong.yaml", "stage2_strong_stable.yaml"])
def test_mixed_precision_is_off_in_every_training_config(name: str) -> None:
    assert load_config(ROOT / "configs" / name, []).stage2.restoration.amp is False


def test_the_resume_helper_keeps_its_documented_signature() -> None:
    import inspect

    import sys
    sys.path.insert(0, str(ROOT / "notebooks"))
    from colab_helpers import newest_resumable

    assert list(inspect.signature(newest_resumable).parameters) == ["family", "seed", "project"]
    with pytest.raises(TypeError):
        newest_resumable("stage2", "ae", seed=0)  # the call the notebook once made


def test_the_notebook_never_calls_the_helper_with_a_stage_name() -> None:
    for source in _cells():
        assert 'newest_resumable("stage2"' not in source


def test_the_preflight_runs_before_data_and_before_training() -> None:
    cells = _cells()
    first = next(i for i, s in enumerate(cells) if "run_preflight" in s)
    train = next(i for i, s in enumerate(cells) if "train_restoration.py" in s)
    data = next(i for i, s in enumerate(cells) if "download_data.py" in s)
    assert first < data < train
    assert "expected_recipe_check" in cells[train]


def test_the_data_cell_downloads_first_and_caps_the_drive_tar() -> None:
    cell = next(s for s in _cells() if "TAR_TIMEOUT_MINUTES" in s)
    assert cell.index("download_data.py") < cell.index('"tar"')
    assert "timeout=TAR_TIMEOUT_MINUTES" in cell and "TimeoutExpired" in cell


def test_the_restoration_pass_is_fp32() -> None:
    assert load_config(ROOT / "configs" / "stage3.yaml", []).stage3.amp is False


def test_the_clone_cell_records_which_commit_it_ran() -> None:
    """The audit's case: a tree was used and nothing recorded which version of it."""
    clone = next(s for s in _cells() if "clone_or_update" in s)
    assert "CHECKOUT" in clone and "archive_source.json" in clone
    assert "REPO_URL" in clone, "the cell does not name the repository it clones"
    assert "PIN" in clone, "there is no way to run an older commit on purpose"


def test_the_register_checks_behaviour_rather_than_source_text() -> None:
    """The audit's case: a comment containing the right words satisfied every check."""
    register = next(s for s in _cells() if "EXPECTED_FINGERPRINT" in s)
    assert "run_pytest(" in register, "the fp16 SSIM test is not run"
    assert "tests/test_image_metrics.py" in register
    assert 'load_config(PROJECT / CONFIG, [])' in register
    assert "format_epoch_line(" in register
    for grep in ('in stage2', 'in metrics', 'in trainer', '"skipped %d/%d" in'):
        assert grep not in register, f"the register still greps the source: {grep}"


def test_the_training_cell_selects_a_finished_run_by_recipe() -> None:
    training = next(s for s in _cells() if "train_restoration.py" in s)
    assert "recipe_fingerprint(" in training
    assert "recipe=RECIPE" in training


def test_the_copy_cell_goes_to_the_configured_folder() -> None:
    """One implementation, called after each stage and again at the end.

    The copy used to be inline in the last cell only, so a crash in Stage 3 or Stage 4 lost the
    session's training. Every copy cell now calls ``copy_results_to_drive``, which resolves the
    folder from the one setting and refuses to guess one.
    """
    cells = _cells()
    copy_cells = [s for s in cells if "copy_results_to_drive(" in s]
    assert len(copy_cells) >= 3, f"the copy is not called after each stage: {len(copy_cells)} cell(s)"
    helper = (ROOT / "notebooks" / "colab_helpers.py").read_text(encoding="utf-8")
    assert "target = results_folder(drive, results, create=True)" in helper
    assert "def copy_results_to_drive(" in helper


def test_the_restore_reads_the_configured_folder_and_never_searches_the_drive() -> None:
    """A folder found by name or by contents can be somebody else's.

    The restore cell walked the whole mount for any folder of a familiar name - in any account
    that shared one with this one - and restored whatever baseline cache was inside. A cache
    measured on another split is a wrong number in a table, so the cell now reads the folder
    named in section 1 and nothing else, and no cell writes a Drive path of its own.
    """
    cells = _cells()
    restore = next(s for s in cells if "restore_baseline_rows(" in s)
    assert "restore_baseline_rows(RESULTS," in restore
    assert "restore_stage2_runs(RESULTS," in restore
    assert "RESULTS = results_folder()" in restore
    for source in cells:
        assert "find_results_folder" not in source, "a cell still searches for the folder"
        # The mount point itself is fine; a folder under it is a choice the code has made,
        # and the configuration cell is the only place that choice may be made.
        named = set(re.findall(r"MyDrive/[^\s\"'`)]+", source))
        assert not named, f"a cell names a folder under My Drive: {sorted(named)}"


def test_the_configuration_cell_is_the_one_place_the_folder_is_named() -> None:
    """It is filled in once, and every other cell reads it from the environment."""
    cells = _cells()
    configuration = [s for s in cells if "DRIVE_RESULTS_DIR" in s]
    assert len(configuration) == 1, f"the folder is named in {len(configuration)} cells"
    assert 'DRIVE_RESULTS_DIR = ""' in configuration[0], "the cell ships a default folder"
    assert 'os.environ["LOWLIGHT_RESULTS_DIR"]' in configuration[0]


def test_the_data_cell_counts_every_extension_and_takes_the_total_from_the_config() -> None:
    """The data cell printed ``len(list(EXDARK.rglob("*.jpg")))``, which is 6,195 of the
    7,363 frames on the mirror this project downloads.
    """
    data = next(s for s in _cells() if "data already on disk" in s)
    assert "count_images" in data
    assert "rglob('*.jpg')" not in data and 'rglob("*.jpg")' not in data
    assert "glob('*.png')" not in data and 'glob("*.png")' not in data


def test_the_baseline_check_counts_the_membership_and_not_the_download(config: Config) -> None:
    """Every baseline row must cover the frames a run measures, and no run measures 2,563.

    The check read ``data.exdark.expected.test_images``: the download's total, ten frames
    more than the test split holds once the duplicate exclusions are applied. A correct
    pass over the split therefore failed its own check, after the 21-minute recompute, on
    the recovery path. The count now comes from the membership the converter, the verifier
    and the data card read, so a new exclusion moves the check with it.
    """
    baseline = next(s for s in _cells() if "EXPECTED_FRAMES" in s)
    assignment = [line for line in baseline.splitlines() if line.startswith("EXPECTED_FRAMES")]
    assert len(assignment) == 1, f"the cell has {len(assignment)} expected-frame assignments"
    assert "expected.test_images" not in assignment[0], "the check still counts the download"
    assert "configured_split_sizes" in baseline

    # Run the notebook's own two lines against the fixture tree.
    lines = [
        line
        for line in baseline.splitlines()
        if line.startswith(("SPLIT_SIZES", "EXPECTED_FRAMES"))
    ]
    namespace: dict[str, object] = {
        "configured_split_sizes": configured_split_sizes,
        "STAGE1": config,
    }
    exec("\n".join(lines), namespace)  # noqa: S102 - the notebook's own source
    counted = namespace["EXPECTED_FRAMES"]
    assert counted == namespace["SPLIT_SIZES"]["test"]  # type: ignore[index]

    # The same number the converter and the verifier get from the membership on disk.
    membership, _ = split_membership(
        config.paths.exdark_raw / config.data.exdark.classlist_filename,
        config.data.split_map,
        config.project_root,
        config.data.exdark.exclusions_file,
    )
    assert counted == count_splits(membership)["test"]
    assert counted == configured_split_sizes(config)["test"]
    assert counted != config.data.exdark.expected.test_images


def test_the_counter_the_data_cell_uses_sees_every_extension(tmp_path) -> None:
    from PIL import Image

    from src.data.download import count_images

    directory = tmp_path / "exdark"
    directory.mkdir()
    for name in ("a.jpg", "b.JPG", "c.png"):
        Image.new("RGB", (2, 2), (1, 2, 3)).save(directory / name)
    (directory / ".DS_Store").write_bytes(b"clutter")
    assert count_images(directory) == 3


def test_a_module_from_the_previous_tree_cannot_survive_the_unpack(tmp_path: Path) -> None:
    """The Colab proof: new file on disk, old code in memory.

    The unpack replaces the project under a live kernel. Python serves the module it
    already imported, so ``src.preflight`` kept running the previous tree's code while
    its traceback pointed at the new file. This test builds that exact situation in a
    subprocess (a throwaway ``src`` package has to be imported and dropped, which would
    unload the real project's modules under the other tests) and requires the
    invalidation to make the new code win.
    """
    import hashlib
    import json
    import subprocess
    import sys

    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "src" / "__init__.py").write_text("", encoding="utf-8")
    (project / "src" / "value.py").write_text("VALUE = 'old'\n", encoding="utf-8")

    script = f'''
import importlib, json, sys
from pathlib import Path

project = Path({str(project)!r})
sys.path.insert(0, {str(ROOT / "notebooks")!r})
sys.path.insert(0, str(project))
from colab_helpers import assert_loaded_from_project, invalidate_project_modules

import src.value as first
before = first.VALUE

# the unpack: the file on disk is replaced under the kernel that already imported it
(project / "src" / "value.py").write_text("VALUE = 'new'\\n", encoding="utf-8")
importlib.invalidate_caches()
import src.value as still_old
stale = still_old.VALUE

dropped = invalidate_project_modules(project)
fresh = importlib.import_module("src.value").VALUE
loaded = assert_loaded_from_project(project, ["src.value"])
print(json.dumps({{"before": before, "stale": stale, "fresh": fresh,
                   "dropped": dropped, "file": loaded[0]["file"],
                   "sha256": loaded[0]["sha256"]}}))
'''
    finished = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=str(project)
    )
    assert finished.returncode == 0, finished.stderr
    report = json.loads(finished.stdout.strip().splitlines()[-1])

    # The harness has to show the defect before the fix may claim anything: without the
    # invalidation the cached module answers with the old value.
    assert report["before"] == "old"
    assert report["stale"] == "old", "a plain re-import must be shown to serve the old code"
    assert report["fresh"] == "new", "the invalidation did not make the new code win"
    assert "src" in report["dropped"] and "src.value" in report["dropped"]
    assert report["file"] == str((project / "src" / "value.py").resolve())
    assert report["sha256"] == hashlib.sha256(b"VALUE = 'new'\n").hexdigest()


def test_the_register_refuses_a_module_loaded_from_outside_the_tree(tmp_path: Path) -> None:
    """The proof has to be able to fail, or it is a printed assertion."""
    import sys

    sys.path.insert(0, str(ROOT / "notebooks"))
    from colab_helpers import assert_loaded_from_project

    with pytest.raises(RuntimeError, match="still running the previous tree"):
        assert_loaded_from_project(tmp_path, ["json"])


def test_the_unpack_cell_invalidates_and_the_install_cell_proves_the_loaded_code() -> None:
    """Where the two steps live matters: the proof needs the dependencies installed."""
    cells = _cells()
    unpack = next(s for s in cells if "archive_source.json" in s)
    install = next(s for s in cells if "requirements-colab.txt" in s)
    assert "invalidate_project_modules" in unpack
    assert "assert_loaded_from_project" in install
    for module in ("src.preflight", "src.stage3", "src.external", "src.data.download"):
        assert module in install, f"the proof does not cover {module}"
    assert cells.index(unpack) < cells.index(install)


def test_the_notebook_deletes_a_row_measured_on_another_membership() -> None:
    """A restored row from another split must be named and deleted, not carried into a table."""
    cell = next(s for s in _cells() if "discard_rows_not_covering" in s)
    assert "discard_rows_not_covering(CACHE_ROOT, EXPECTED_FRAMES)" in cell
    assert "recomputed in section 9, not reused" in cell


def test_the_baseline_cache_copy_mirrors_and_does_not_merge(tmp_path: Path) -> None:
    """A merged copy keeps the old split's last chunk, and the next session recomputes for ever.

    2,563 frames at 512 per chunk ends at 2,563; 2,557 ends at 2,557, so the old last chunk
    is a file the split no longer reaches. ``dirs_exist_ok`` left it on the Drive, and every
    later session restored a row covering 2,560 frames, deleted it and ran the baseline again.
    """
    import sys

    sys.path.insert(0, str(ROOT / "notebooks"))
    from colab_helpers import mirror_cache_tree

    source = tmp_path / "cache"
    target = tmp_path / "drive" / "cache"
    row = "yolo26s-none"
    (source / "stage3-baseline" / row).mkdir(parents=True)
    (source / "stage3-baseline" / row / "chunk_02048_02557.npz").write_bytes(b"new")
    (target / "stage3-baseline" / row).mkdir(parents=True)
    (target / "stage3-baseline" / row / "chunk_02048_02557.npz").write_bytes(b"old copy")
    (target / "stage3-baseline" / row / "chunk_02560_02563.npz").write_bytes(b"old")
    (target / "stage3-baseline" / row / "fingerprint.json").write_text("{}", encoding="utf-8")

    said: list[str] = []
    assert mirror_cache_tree(source, target, said.append) == 1
    copied = target / "stage3-baseline" / row
    assert sorted(path.name for path in copied.iterdir()) == [
        "chunk_02048_02557.npz",
        "fingerprint.json",
    ]
    assert (copied / "chunk_02048_02557.npz").read_bytes() == b"new"
    assert any("removed 1 chunk file" in line for line in said)


def test_the_copy_cell_mirrors_the_cache_instead_of_merging_it() -> None:
    helper = (ROOT / "notebooks" / "colab_helpers.py").read_text(encoding="utf-8")
    assert "def mirror_cache_tree(" in helper
    assert 'mirror_cache_tree(cache_source, target / "cache")' in helper
    cell = next(s for s in _cells() if "mirror_cache_tree" in s)
    assert 'mirror_cache_tree(CACHE_ROOT, target / "stage3-baseline")' in cell
