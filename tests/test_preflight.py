from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from src.preflight import (PreflightError, data_check, disk_check, drive_mounted_check,
                           expected_recipe_check, gpu_check, imports_check, run_preflight,
                           time_check, writable_check)

ROOT = Path(__file__).resolve().parents[1]


def test_the_intended_recipe_passes_and_the_default_config_fails() -> None:
    assert expected_recipe_check(ROOT, "configs/stage2_strong_stable.yaml")[0]
    ok, detail, fix = expected_recipe_check(ROOT, "configs/stage2.yaml")
    assert not ok and "stage2_strong_stable.yaml" in fix


def test_an_unmounted_drive_fails(tmp_path: Path) -> None:
    assert not drive_mounted_check(tmp_path / "nope")[0]
    assert drive_mounted_check(tmp_path)[0]


def test_writable_is_proved_by_a_write_and_leaves_nothing(tmp_path: Path) -> None:
    assert writable_check(tmp_path)[0] and list(tmp_path.iterdir()) == []
    assert not writable_check(tmp_path / "missing")[0]
    assert not writable_check(tmp_path / "f.txt".replace("f.txt", "missing"))[0]


def _deny_new_files(directory: Path) -> str | None:
    """Stop this account creating files in ``directory`` the way Windows can.

    A directory's read-only attribute does not refuse new files on Windows, so the
    denial is an ACL entry: deny this account write-data and append-data, which is
    the right to create files inside the directory. Returns the account denied, or
    None when the platform would not take the entry.
    """
    account = os.environ.get("USERNAME", "")
    if not account:
        return None
    done = subprocess.run(
        ["icacls", str(directory), "/deny", f"{account}:(WD,AD)"],
        capture_output=True,
        text=True,
    )
    return account if done.returncode == 0 else None


def _allow_new_files(directory: Path, account: str) -> None:
    """Undo :func:`_deny_new_files`, so the temporary directory can be removed."""
    subprocess.run(
        ["icacls", str(directory), "/remove:d", account], capture_output=True, text=True
    )


def test_a_read_only_directory_fails(tmp_path: Path) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores permissions")
    if os.name != "nt":
        tmp_path.chmod(0o500)
        try:
            assert not writable_check(tmp_path)[0]
        finally:
            tmp_path.chmod(0o700)
        return
    # Windows has no os.geteuid and no mode bits that refuse a new file, so the
    # read-only directory is expressed as the ACL entry that does.
    account = _deny_new_files(tmp_path)
    if account is None:
        pytest.skip("icacls would not set a deny entry for this account")
    try:
        writable, detail, _ = writable_check(tmp_path)
    finally:
        _allow_new_files(tmp_path, account)
    assert not writable, f"a directory that refuses new files was reported writable: {detail}"


def test_disk_and_time_budgets(tmp_path: Path) -> None:
    assert not disk_check(tmp_path, minimum_gb=10**9)[0]
    assert time_check(43, uptime_minutes=720 - 10)[0] is False
    assert time_check(43, uptime_minutes=30)[0] is True


def test_no_gpu_fails_when_one_is_expected() -> None:
    import torch
    if not torch.cuda.is_available():
        assert not gpu_check(True)[0] and gpu_check(False)[0]


def test_the_checkout_imports() -> None:
    assert imports_check(ROOT)[0]


def test_the_runner_stops_on_the_first_fail_and_says_what_to_do() -> None:
    lines: list[str] = []
    ran: list[str] = []
    def ok(): ran.append("a"); return True, "fine", ""
    def bad(): ran.append("b"); return False, "broken", "do X"
    def never(): ran.append("c"); return True, "", ""
    with pytest.raises(PreflightError, match="do X"):
        run_preflight([("a", ok), ("b", bad), ("c", never)], lines.append)
    assert ran == ["a", "b"] and lines[0].startswith("PASS") and lines[1].startswith("FAIL")


def test_the_recipe_gate_compares_the_whole_recipe_not_three_keys(tmp_path: Path) -> None:
    """The audit's reproduction: a config that passes three keys but is another recipe.

    patch_size, lr0, epochs, contrast and the SSIM weight all passed the old gate,
    because it compared amp, determinism, dropout and the file's name.
    """
    import shutil

    from src.config import load_config, recipe_fingerprint
    from src.preflight import APPROVED_RECIPE_FINGERPRINT

    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    shutil.copytree(ROOT / "src", project / "src")
    for name in ("base.yaml", "stage1.yaml", "stage2.yaml", "lol_split_440_45.json"):
        shutil.copy(ROOT / "configs" / name, project / "configs" / name)
    original = (ROOT / "configs" / "stage2_strong_stable.yaml").read_text(encoding="utf-8")
    (project / "configs" / "stage2_strong_stable.yaml").write_text(original, encoding="utf-8")
    assert expected_recipe_check(project, "configs/stage2_strong_stable.yaml")[0]
    assert recipe_fingerprint(
        load_config(project / "configs" / "stage2_strong_stable.yaml", [])
    ) == APPROVED_RECIPE_FINGERPRINT

    # One value, none of the three the old gate looked at.
    changed = original.replace("      contrast: 0.1", "      contrast: 0.5")
    assert changed != original, "the contrast line was not found to change"
    (project / "configs" / "stage2_strong_stable.yaml").write_text(changed, encoding="utf-8")
    ok, detail, fix = expected_recipe_check(project, "configs/stage2_strong_stable.yaml")
    assert not ok, "a changed learning rate passed the recipe gate"
    assert "not the approved" in detail and "APPROVED_RECIPE_FINGERPRINT" in fix


def _data_tree(
    root: Path,
    *,
    exdark_names: list[str],
    lol_pairs: int = 485,
    eval_pairs: int = 15,
    lol_suffix: str = ".png",
) -> Path:
    """A data tree of real image files, with the counts the config expects."""
    import io
    import json
    import shutil

    from PIL import Image

    from src.config import RestorationDataConfig
    from src.data.lol_split import build_split

    project = root / "project"
    (project / "configs").mkdir(parents=True)
    for name in ("base.yaml", "stage1.yaml", "stage2.yaml"):
        shutil.copy(ROOT / "configs" / name, project / "configs" / name)
    # The tree below holds none of the real duplicate frames, so the committed exclusion
    # list does not describe it. The gate's own split check is what this fixture tests.
    stage1 = (project / "configs" / "stage1.yaml").read_text(encoding="utf-8")
    (project / "configs" / "stage1.yaml").write_text(
        stage1.replace(
            "exclusions_file: configs/exdark_excluded_images.json", 'exclusions_file: ""'
        ),
        encoding="utf-8",
    )

    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (10, 20, 30)).save(buffer, format="PNG")
    png_bytes = buffer.getvalue()

    lol = project / "data" / "raw" / "lol" / "lol_dataset"
    stems = [f"{index + 1:03d}" for index in range(lol_pairs)]
    for split, names in (("our485", stems), ("eval15", stems[:eval_pairs])):
        for side in ("low", "high"):
            directory = lol / split / side
            directory.mkdir(parents=True)
            for stem in names:
                (directory / f"{stem}{lol_suffix}").write_bytes(png_bytes)
    # The committed split describes the real 440/45 pairs, so the fixture writes its own
    # from its own stems: the check compares an assignment, not a union of names.
    split = build_split(stems, val_count=45, seed=RestorationDataConfig().split_seed)
    (project / "configs" / "lol_split_440_45.json").write_text(
        json.dumps(
            {
                "train": list(split.train),
                "val": list(split.val),
                "seed": split.seed,
                "fingerprint": split.fingerprint(),
                "counts": split.counts,
            }
        ),
        encoding="utf-8",
    )

    # The real layout: images under JPEGImages/<class>/, the authors' annotations beside it.
    # The fixture builds it because a flat tree is exactly what let a root-scoped count look
    # right in the tests while counting the annotation folder's own pictures in the field.
    exdark = project / "data" / "raw" / "exdark"
    images = exdark / "JPEGImages" / "Dog"
    images.mkdir(parents=True)
    for name in exdark_names:
        (images / name).write_bytes(png_bytes)
    annotations = exdark / "annotations" / "Dog"
    annotations.mkdir(parents=True)
    (annotations / "2015_00001.txt").write_text("Dog 0.5 0.5 0.4 0.4" + chr(10), encoding="utf-8")
    # The archive's own picture of its annotation scheme, at the top of the annotations
    # folder. It is a .png, so a suffix count over the root counts it as a dataset frame.
    (exdark / "annotations" / "annotations.png").write_bytes(png_bytes)
    return project


def test_a_correct_tree_with_uppercase_extensions_passes_the_data_gate(tmp_path: Path) -> None:
    """The audit's case: 1,168 ExDark names are not lowercase .jpg, and the gate rejected them."""
    names = [f"2015_{index:05d}.JPG" for index in range(7000)] + [
        f"2015_{index:05d}.jpg" for index in range(7000, 7363)
    ]
    project = _data_tree(tmp_path, exdark_names=names)
    ok, detail, _fix = data_check(project)
    assert ok, detail
    assert "7363 ExDark images" in detail


def test_a_short_tree_still_fails_the_data_gate(tmp_path: Path) -> None:
    """The gate has to stay strict: a genuinely short tree is still a failure."""
    names = [f"2015_{index:05d}.JPG" for index in range(6195)]
    project = _data_tree(tmp_path, exdark_names=names)
    ok, detail, _fix = data_check(project)
    assert not ok
    assert "ExDark images 6195" in detail and "expected 7363" in detail


def test_the_split_check_reads_the_image_list_the_trainer_reads(tmp_path: Path) -> None:
    """The low side was listed with a ``.png`` filter: one spelling of one extension.

    ``_list_images`` is what the trainer splits, and it takes every extension in
    ``IMAGE_EXTENSIONS`` case-insensitively. A second listing here keyed on ``.png``
    would pass a tree of PNGs and fail a correct tree of JPGs, or the reverse, without
    either gate saying why.
    """
    names = [f"2015_{index:05d}.JPG" for index in range(7000)] + [
        f"2015_{index:05d}.jpg" for index in range(7000, 7363)
    ]
    project = _data_tree(tmp_path, exdark_names=names, lol_suffix=".JPG")
    ok, detail, _fix = data_check(project)
    assert ok, detail
    assert "split matches" in detail


def test_a_config_without_an_expected_pair_count_fails_instead_of_assuming_one(
    tmp_path: Path,
) -> None:
    """``expected_pairs.get("our485", 485)`` checked 485 pairs nobody had configured."""
    names = [f"2015_{index:05d}.JPG" for index in range(7000)] + [
        f"2015_{index:05d}.jpg" for index in range(7000, 7363)
    ]
    project = _data_tree(tmp_path, exdark_names=names)
    config = project / "configs" / "stage1.yaml"
    original = config.read_text(encoding="utf-8")
    changed = original.replace("      our485: 485\n", "")
    assert changed != original, "the expected_pairs.our485 line was not found to remove"
    config.write_text(changed, encoding="utf-8")

    ok, detail, _fix = data_check(project)
    assert not ok
    assert "expected_pairs.our485" in detail and "will not assume" in detail


# ---------------------------------------------------------------------------
# the working size comes from the distribution, not from taste
# ---------------------------------------------------------------------------


def test_the_recommended_size_is_the_modal_long_side_rounded_to_the_stride() -> None:
    from src.preflight import recommended_working_size

    exdark_like = {(640, 480): 2400, (1024, 768): 94, (4320, 3240): 69}
    assert recommended_working_size(exdark_like) == 640

    odd = {(700, 500): 10, (300, 200): 4}
    assert recommended_working_size(odd) == 704  # rounded up to a multiple of 32

    # The lower clamp is 640, not 320: the detector letterboxes to a square imgsz with
    # scaleup on, so anything below that is upscaled straight back by the detector.
    tiny = {(320, 240): 50}
    assert recommended_working_size(tiny) == 640

    huge = {(5000, 4000): 3}
    assert recommended_working_size(huge) == 2048  # clamped, see the arithmetic test

    assert recommended_working_size({}) == 0


def test_no_frame_can_be_above_the_restore_budget_at_the_recommended_size() -> None:
    """The clamp is arithmetic: long side <= 2048 means area <= 2048^2 = max_restore_pixels."""
    from src.config import Stage3Config
    from src.preflight import recommended_working_size

    budget = Stage3Config().max_restore_pixels
    assert 2048 * 2048 == budget
    for histogram in ({(4320, 3240): 1}, {(9000, 200): 1}, {(2048, 2048): 1}):
        size = recommended_working_size(histogram)
        assert size <= 2048
        assert size * size <= budget


def test_the_histogram_counts_each_dimension_from_the_header(tmp_path) -> None:
    import numpy as np
    import cv2
    from src.preflight import dimension_histogram

    root = tmp_path / "exdark"
    (root / "low").mkdir(parents=True)
    cv2.imwrite(str(root / "low" / "a.jpg"), np.zeros((480, 640, 3), dtype=np.uint8))
    cv2.imwrite(str(root / "low" / "b.JPG"), np.zeros((480, 640, 3), dtype=np.uint8))
    cv2.imwrite(str(root / "low" / "c.png"), np.zeros((768, 1024, 3), dtype=np.uint8))
    (root / "notes.txt").write_text("not an image")
    assert dimension_histogram(root) == {(640, 480): 2, (1024, 768): 1}
    assert dimension_histogram(tmp_path / "missing") == {}


def test_instance_areas_are_counted_the_way_the_published_numbers_are(tmp_path) -> None:
    """COCO's thresholds at the working size, and our own bins kept separate from them."""
    import numpy as np
    import cv2
    from src.preflight import instance_area_counts

    root = tmp_path / "split"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    # A 1280x960 frame downscaled to a 640 long side halves every length, so a box that is
    # 64x64 in the original is 32x32 = 1024 px there, which is exactly COCO's small boundary.
    cv2.imwrite(str(root / "images" / "a.jpg"), np.zeros((960, 1280, 3), dtype=np.uint8))
    (root / "labels" / "a.txt").write_text(
        "0 0.5 0.5 0.05 0.0666667\n"  # 64x64 in the original -> 1024 px at 640, medium
        "0 0.5 0.5 0.5 0.5\n"        # 640x480 in the original -> 320x240 at 640, large
        "0 0.5 0.5 0.01 0.0133333\n"  # 12.8x12.8 -> 41 px at 640, small
    )
    counts = instance_area_counts(root / "images", root / "labels", 640)
    assert counts["frames"] == 1
    assert counts["total"] == 3
    assert counts["coco"] == {"small": 1, "medium": 1, "large": 1}
    # The project's bins use different thresholds, so they partition the same objects
    # differently; that is the point of printing both with their thresholds named.
    assert sum(counts["strata"].values()) == 3
    assert counts["working_size"] == 640

    native = instance_area_counts(root / "images", root / "labels", 0)
    assert native["total"] == 3
    assert native["coco"]["large"] == 1

    missing = instance_area_counts(tmp_path / "nope", tmp_path / "nope", 640)
    assert missing["total"] == 0


def test_the_annotation_folders_own_picture_is_not_a_dataset_frame(tmp_path: Path) -> None:
    """A root-scoped count adds the archive's ``annotations.png`` to the dataset total.

    The count, the extension breakdown, the decode check and the dimension histogram all
    have to look at the images subtree. Counting the root made the gate's number 7,364 for
    a correct tree, and the failure message then pointed at the download rather than at the
    gate.
    """
    names = [f"2015_{index:05d}.JPG" for index in range(7363)]
    project = _data_tree(tmp_path, exdark_names=names)
    ok, detail, _fix = data_check(project)
    assert ok, detail
    assert "7363 ExDark images" in detail
    from src.preflight import dimension_histogram, exdark_images_root

    root = project / "data" / "raw" / "exdark"
    assert exdark_images_root(root) == root / "JPEGImages"
    assert sum(dimension_histogram(exdark_images_root(root)).values()) == 7363


def test_the_official_annotation_archive_is_pinned_by_md5_and_size() -> None:
    """The authors' archive is checked against the checksum the deposit publishes.

    The downloader compares the md5 and the size before it unpacks anything; this pins the
    *values*, so a config edit that swapped in an unpinned URL would fail the suite instead
    of a download in a session.

    There used to be a second copy here, a Google Drive file linked from the authors'
    repository README. It was removed with the rest of the Drive paths (2026-12-14): a
    Drive file is addressed by an id that changes when the file is edited, so a download
    that depends on one breaks without saying so. What is left must be the DOI deposit.
    """
    from src.config import load_config

    cfg = load_config(ROOT / "configs" / "stage1.yaml", [])
    archives = list(cfg.data.exdark.official_archives)
    assert len(archives) == 1, "exactly one archive is configured: the DOI deposit"
    published = {"60b99899df57ded305841ea69cdef45b": 4222610}  # Universiti Malaya, tar.gz
    for archive in archives:
        assert archive.md5 in published, f"{archive.filename} is not pinned to a published md5"
        assert archive.size == published[archive.md5]
        assert archive.url.startswith("https://")
        assert "drive.google.com" not in archive.url and "driveusercontent" not in archive.url


def test_a_label_with_no_image_is_not_counted_as_a_missing_label(tmp_path) -> None:
    """The two faults are different and the gate reports them under their own names.

    A label whose image never extracted was counted in ``missing_labels``, which is the
    counter for the opposite case: an image with no label. A tree that lost its images
    therefore read as a tree that lost its labels, and the count that was meant to send a
    reader to the extractor sent them to the annotations.
    """
    import numpy as np
    import cv2
    from src.preflight import instance_area_counts

    root = tmp_path / "split"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    cv2.imwrite(str(root / "images" / "a.jpg"), np.zeros((96, 128, 3), dtype=np.uint8))
    (root / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    # A label with no image beside it: the image is what is missing.
    (root / "labels" / "b.txt").write_text("0 0.5 0.5 0.2 0.2\n")

    counts = instance_area_counts(root / "images", root / "labels", 640)
    assert counts["frames"] == 1
    assert counts["missing_images"] == 1
    assert counts["missing_labels"] == 0, (
        "a missing image was reported as a missing label; the counter names the wrong fault"
    )


def test_a_failing_data_gate_reports_the_size_histogram_once(tmp_path: Path) -> None:
    """The detail string printed the histogram twice: once as a problem, once again after it.

    ``detail`` is built by joining ``problems``, and the histogram was appended to that list
    inside the problems branch and then appended a second time outside it, so every failing
    tree repeated the same sentence. A reader had to work out whether the two lines were two
    measurements or one.
    """
    from PIL import Image

    names = [f"2015_{index:05d}.JPG" for index in range(3)]
    project = _data_tree(tmp_path, exdark_names=names)
    # Real JPEG bytes, so the size histogram measures something: the fixture writes PNG bytes
    # under a .JPG name, and the header read that feeds the histogram wants a real JPEG.
    for name in names:
        Image.new("RGB", (96, 64), (10, 20, 30)).save(
            project / "data" / "raw" / "exdark" / "JPEGImages" / "Dog" / name, format="JPEG"
        )
    ok, detail, _fix = data_check(project)
    assert not ok, "three images passed a gate that expects 7363"
    marker = "frame(s) measured"
    assert detail.count(marker) == 1, f"the histogram appears {detail.count(marker)} times: {detail}"
