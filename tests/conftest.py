"""Fixtures for the Stage 1 test suite.

Everything is synthetic and tiny: a miniature ExDark root with the same layout as
the Hugging Face mirror, a miniature LOL tree, and a configuration loaded from
the real ``configs/stage1.yaml`` with ``paths.data_root`` pointed at a temporary
directory. That way the tests exercise the same code paths a real run uses
without downloading 2 GB of images.
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pytest
from PIL import Image

from src.config import Config, load_config
from src.constants import EXDARK_CLASSES

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "stage1.yaml"

def load_script(name: str):
    """Import a script by path, the way the grid invokes it.

    ``scripts/`` is not a package and never will be: the grid runs each script as a file,
    so a test that wants one of them imported has to load it the same way. It lived in
    three test modules at once, which is three places for the same four lines to drift.

    Args:
        name: The script's stem, e.g. ``make_recipe_table``.

    Returns:
        The imported module.
    """
    import importlib.util

    path = REPO_ROOT / "scripts" / f"{name}.py"
    assert path.is_file(), f"scripts/{name}.py is missing"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: One entry per image: file name, official split column, ExDark class number
#: (1..12), and the absolute COCO boxes of the image.
ImagePlan = tuple[str, int, int, list[tuple[float, float, float, float]]]


def write_image(path: Path, width: int = 64, height: int = 48, brightness: int = 40, seed: int = 0) -> None:
    """Write a deterministic, dark, noisy image."""
    rng = np.random.default_rng(seed)
    array = rng.integers(
        max(brightness - 12, 0), min(brightness + 12, 255), size=(height, width, 3), dtype=np.uint8
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def build_exdark_root(root: Path, plan: Sequence[ImagePlan]) -> Path:
    """Create an ExDark-shaped directory tree from ``plan``.

    Returns:
        The raw root, which holds ``JPEGImages/IMGS``, the two COCO files and
        ``imageclasslist.txt``.
    """
    images_dir = root / "JPEGImages" / "IMGS"
    images_dir.mkdir(parents=True, exist_ok=True)

    train_images: list[dict] = []
    test_images: list[dict] = []
    train_annotations: list[dict] = []
    test_annotations: list[dict] = []
    classlist_rows: list[str] = []

    for index, (file_name, split_value, class_number, boxes) in enumerate(plan):
        write_image(images_dir / file_name, seed=index, brightness=30 + index)
        record = {"file_name": file_name, "id": index, "width": 64, "height": 48}
        target_images, target_annotations = (
            (train_images, train_annotations) if split_value == 1 else (test_images, test_annotations)
        )
        target_images.append(record)
        for box_index, (x, y, w, h) in enumerate(boxes):
            target_annotations.append(
                {
                    "id": index * 10 + box_index,
                    "image_id": index,
                    "category_id": class_number - 1,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
        classlist_rows.append(f"{file_name} {class_number} 2 2 {split_value}")

    # The mirror capitalises every class name; the converter must match
    # case-insensitively, so the fixtures use the mirror's capitalisation.
    categories = [
        {"id": number - 1, "name": name.capitalize(), "supercategory": "mark"}
        for number, name in enumerate(EXDARK_CLASSES, start=1)
    ]
    (root / "JPEGImages" / "train.json").write_text(
        json.dumps({"categories": categories, "images": train_images, "annotations": train_annotations}),
        encoding="utf-8",
    )
    (root / "JPEGImages" / "test.json").write_text(
        json.dumps({"categories": categories, "images": test_images, "annotations": test_annotations}),
        encoding="utf-8",
    )
    (root / "imageclasslist.txt").write_text(
        "Name | Class | Light | In/Out | Train/Val/Test\n" + "\n".join(classlist_rows) + "\n",
        encoding="utf-8",
    )
    return root


#: Class names in the authors' own capitalisation, indexed by the class number
#: that ``imageclasslist.txt`` uses (Bicycle = 1 .. Table = 12).
EXDARK_CLASS_FOLDERS: tuple[str, ...] = (
    "Bicycle",
    "Boat",
    "Bottle",
    "Bus",
    "Car",
    "Cat",
    "Chair",
    "Cup",
    "Dog",
    "Motorbike",
    "People",
    "Table",
)


def build_official_annotations(
    raw_root: Path,
    plan: Sequence[ImagePlan],
    *,
    skip: Sequence[str] = (),
    annotation_extension: Mapping[str, str] | None = None,
) -> Path:
    """Write the authors' ``ExDark_Annno`` tree for ``plan``.

    Args:
        raw_root: The raw ExDark root; the tree is written below it.
        plan: The same plan the images were built from.
        skip: Image file names whose annotation file is deliberately left out, so
            a test can check that the loss is loud.
        annotation_extension: File name -> extension to use instead of the
            image's own, which is how the archive's one extension-case mismatch
            (``2015_00391.jpg.txt`` for ``2015_00391.JPG``) is reproduced.

    Returns:
        The ``ExDark_Annno`` folder.
    """
    root = raw_root / "ExDark_Annno"
    overrides = dict(annotation_extension or {})
    for file_name, _split, class_number, boxes in plan:
        if file_name in skip:
            continue
        folder = root / EXDARK_CLASS_FOLDERS[class_number - 1]
        folder.mkdir(parents=True, exist_ok=True)
        stem, extension = os.path.splitext(file_name)
        name = f"{stem}{overrides.get(file_name, extension)}.txt"
        lines = ["% bbGt version=3"]
        for x, y, w, h in boxes:
            lines.append(
                f"{EXDARK_CLASS_FOLDERS[class_number - 1]} "
                f"{x:g} {y:g} {w:g} {h:g} 0 0 0 0 0 0 0"
            )
        (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    # The archive also ships the split list next to the class folders.
    classlist = raw_root / "imageclasslist.txt"
    if classlist.is_file():
        (root / classlist.name).write_text(classlist.read_text(encoding="utf-8"), encoding="utf-8")
    return root


def build_lol_root(root: Path, plan: Sequence[tuple[str, str]]) -> Path:
    """Create a LOL-shaped tree from ``(split, stem)`` pairs."""
    for split, stem in plan:
        write_image(root / split / "low" / f"{stem}.png", brightness=15)
        write_image(root / split / "high" / f"{stem}.png", brightness=120)
    (root / "our485" / "low" / ".DS_Store").write_text("junk", encoding="utf-8")
    (root / "our485" / "high" / ".DS_Store").write_text("junk", encoding="utf-8")
    return root


DEFAULT_EXDARK_PLAN: tuple[ImagePlan, ...] = (
    ("2015_00001.png", 1, 1, [(10.0, 5.0, 20.0, 10.0)]),
    ("2015_00002.JPG", 1, 2, [(0.0, 0.0, 32.0, 24.0)]),
    ("2015_00003.jpg", 1, 3, [(5.0, 5.0, 10.0, 10.0), (20.0, 10.0, 15.0, 12.0)]),
    ("2015_00004.png", 2, 4, [(8.0, 8.0, 16.0, 16.0)]),
    ("2015_00005.jpg", 2, 5, []),
    ("2015_00006.jpg", 3, 6, [(2.0, 2.0, 60.0, 44.0)]),
    ("2015_00007.jpg", 3, 7, [(1.0, 1.0, 10.0, 10.0)]),
)

#: Every one of the twelve classes appears in the test split, which is what the
#: baseline evaluation requires (a class with no ground truth cannot be scored).
SMOKE_PLAN: tuple[ImagePlan, ...] = (
    ("2015_10001.jpg", 1, 1, [(10.0, 5.0, 20.0, 10.0)]),
    ("2015_10002.jpg", 1, 2, [(4.0, 4.0, 30.0, 20.0)]),
    ("2015_10003.jpg", 2, 3, [(8.0, 8.0, 16.0, 16.0)]),
    ("2015_10004.jpg", 2, 4, [(12.0, 10.0, 24.0, 18.0)]),
    ("2015_10005.jpg", 3, 1, [(6.0, 6.0, 22.0, 14.0)]),
    ("2015_10006.jpg", 3, 2, [(3.0, 3.0, 26.0, 20.0)]),
    ("2015_10007.jpg", 3, 3, [(10.0, 12.0, 18.0, 16.0)]),
    ("2015_10008.jpg", 3, 4, [(14.0, 8.0, 28.0, 22.0)]),
    ("2015_10009.jpg", 3, 5, [(9.0, 9.0, 20.0, 18.0)]),
    ("2015_10010.jpg", 3, 6, [(5.0, 5.0, 30.0, 24.0)]),
    ("2015_10011.jpg", 3, 7, [(11.0, 7.0, 21.0, 19.0)]),
    ("2015_10012.jpg", 3, 8, [(7.0, 11.0, 23.0, 17.0)]),
    ("2015_10013.jpg", 3, 9, [(13.0, 13.0, 25.0, 21.0)]),
    ("2015_10014.jpg", 3, 10, [(2.0, 2.0, 27.0, 23.0)]),
    ("2015_10015.jpg", 3, 11, [(15.0, 9.0, 29.0, 25.0)]),
    ("2015_10016.jpg", 3, 12, [(4.0, 14.0, 31.0, 15.0)]),
)


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """A temporary data root shaped like the real one."""
    return tmp_path / "data"


@pytest.fixture
def exdark_root(data_root: Path) -> Path:
    """A miniature ExDark raw root with three splits and mixed extensions."""
    return build_exdark_root(data_root / "raw" / "exdark", DEFAULT_EXDARK_PLAN)


@pytest.fixture
def lol_root(data_root: Path) -> Path:
    """A miniature LOL tree with non-sequential file names."""
    return build_lol_root(
        data_root / "raw" / "lol" / "lol_dataset",
        [
            ("our485", "1"),
            ("our485", "22"),
            ("our485", "493"),
            ("eval15", "748"),
            ("eval15", "79"),
        ],
    )


@pytest.fixture
def config(data_root: Path, exdark_root: Path, lol_root: Path) -> Config:
    """The real Stage 1 config with the data root pointed at the fixtures."""
    return load_config(
        CONFIG_PATH,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "conversion.sample_count=2",
            'data.exdark.exclusions_file=""',
            "data.lol.expected_pairs={our485: 3, eval15: 2}",
        ],
    )


@pytest.fixture
def official_config(config: Config) -> Config:
    """The fixture config with the authors' annotation tree added beside the mirror's.

    Both sources are present, which is the state a real run is in after
    ``scripts/download_data.py``: the converter must prefer the authors' files.
    """
    build_official_annotations(config.paths.exdark_raw, DEFAULT_EXDARK_PLAN)
    return config


@pytest.fixture
def smoke_config(tmp_path: Path) -> Config:
    """A config whose ExDark root holds all twelve classes in the test split."""
    root = tmp_path / "smoke_data"
    build_exdark_root(root / "raw" / "exdark", SMOKE_PLAN)
    build_lol_root(root / "raw" / "lol" / "lol_dataset", [("our485", "1"), ("eval15", "2")])
    return load_config(
        CONFIG_PATH,
        [
            f"paths.data_root={root}",
            "device=cpu",
            "num_workers=0",
            "conversion.sample_count=1",
            'data.exdark.exclusions_file=""',
            "data.lol.expected_pairs={our485: 1, eval15: 1}",
            "evaluation.bootstrap_iterations=25",
        ],
    )


#: One real ExDark test-split image per class, the one whose box for that class is
#: the largest fraction of the frame, so a frozen detector has something to find.
#:
#: A synthetic fixture cannot exercise the cross-check at all: on noise the detector
#: matches nothing, both sides score zero, and zero against zero passes whatever the
#: metric does. That is how a 0.024 disagreement reached a real run unnoticed, so the
#: cross-check test uses real images with real annotations. They are fetched one file
#: at a time from the same mirror ``scripts/download_data.py`` uses, which costs a few
#: hundred kilobytes instead of the whole 1.8 GB archive.
REAL_CROSSCHECK_IMAGES: tuple[str, ...] = (
    "2015_00559.jpg",  # bicycle
    "2015_01312.png",  # boat
    "2015_01813.JPEG",  # bottle
    "2015_02299.jpg",  # bus
    "2015_02905.jpg",  # car
    "2015_03676.jpg",  # cat
    "2015_04264.jpg",  # chair
    "2015_04879.jpg",  # cup
    "2015_05514.JPEG",  # dog
    "2015_06149.JPEG",  # motorbike
    "2015_04834.jpg",  # people
    "2015_07274.JPEG",  # table
)

#: The official class list, which carries the train/val/test column. The same URL
#: the configuration points at.
CLASSLIST_URL = (
    "https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/"
    "master/Groundtruth/imageclasslist.txt"
)


def _mirror_file(filename: str) -> Path:
    """One file from the ExDark mirror, or a skip when it cannot be fetched."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        pytest.skip(f"huggingface_hub is not installed: {exc}")
    try:
        return Path(hf_hub_download(repo_id="fuhao7i/ExDark", filename=filename, repo_type="dataset"))
    except Exception as exc:  # noqa: BLE001 - offline machines skip instead of failing
        pytest.skip(f"the ExDark mirror is not reachable: {exc}")


def _classlist_lines() -> dict[str, tuple[str, str]]:
    """The class list's raw row per image name, with its split column."""
    try:
        with urllib.request.urlopen(CLASSLIST_URL, timeout=30) as response:  # noqa: S310 - fixed https URL
            text = response.read().decode("utf-8")
    except Exception as exc:  # noqa: BLE001 - offline machines skip instead of failing
        pytest.skip(f"the ExDark class list is not reachable: {exc}")
    rows: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 5 and fields[4].isdigit():
            rows[fields[0]] = (line.strip(), fields[4])
    return rows


def build_real_exdark_root(root: Path, names: Sequence[str]) -> Path:
    """A raw ExDark root holding real images and their real boxes.

    Args:
        root: Directory to build, shaped like the downloaded mirror.
        names: Image file names to include. Every one must be in the official test
            split, which is asserted rather than assumed.

    Returns:
        The raw root, holding ``JPEGImages/IMGS``, the two COCO files and
        ``imageclasslist.txt``, all narrowed to ``names``.
    """
    images_dir = root / "JPEGImages" / "IMGS"
    images_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(names)

    lines = _classlist_lines()
    missing = sorted(name for name in names if name not in lines)
    if missing:
        pytest.skip(f"the class list does not mention {missing}; the mirror has changed")
    off_split = sorted(name for name in names if lines[name][1] != "3")
    assert not off_split, f"these images are not in the official test split: {off_split}"

    for name in names:
        shutil.copyfile(_mirror_file(f"JPEGImages/IMGS/{name}"), images_dir / name)

    for split_file in ("test.json", "train.json"):
        document = json.loads(_mirror_file(f"JPEGImages/{split_file}").read_text(encoding="utf-8"))
        keep = [image for image in document["images"] if image["file_name"] in wanted]
        ids = {image["id"] for image in keep}
        annotations = [entry for entry in document["annotations"] if entry["image_id"] in ids]
        (root / "JPEGImages" / split_file).write_text(
            json.dumps(
                {"categories": document["categories"], "images": keep, "annotations": annotations}
            ),
            encoding="utf-8",
        )

    (root / "imageclasslist.txt").write_text(
        "Name | Class | Light | In/Out | Train/Val/Test\n"
        + "\n".join(lines[name][0] for name in names)
        + "\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def real_exdark_config(tmp_path: Path) -> Config:
    """A config over twelve real ExDark test images, one per class.

    Real pixels and real boxes, so the cross-check has something to compare. The
    fixture needs the network, so every test using it is marked ``slow`` and skips
    with a reason when the mirror cannot be reached.
    """
    root = tmp_path / "real_data"
    build_real_exdark_root(root / "raw" / "exdark", REAL_CROSSCHECK_IMAGES)
    build_lol_root(root / "raw" / "lol" / "lol_dataset", [("our485", "1"), ("eval15", "2")])
    return load_config(
        CONFIG_PATH,
        [
            f"paths.data_root={root}",
            "device=cpu",
            "num_workers=0",
            "conversion.sample_count=1",
            'data.exdark.exclusions_file=""',
            "data.lol.expected_pairs={our485: 1, eval15: 1}",
            "evaluation.bootstrap_iterations=25",
            "evaluation.strata_bootstrap_iterations=10",
        ],
    )


def build_official_archive(
    tmp_path: Path,
    plan: Sequence[ImagePlan],
    name: str = "ExDark_Annno.tar.gz",
) -> Path:
    """Pack the authors' annotation tree into an archive the downloader can verify.

    ``download_official_annotations`` checks an archive's size and md5 against the
    configured spec and refuses anything else, so a test has to hand it a real
    archive and describe it truthfully. Both values are read off the returned file
    by the caller.

    Args:
        tmp_path: Directory to build in.
        plan: The same plan the images were built from.
        name: Archive file name; the suffix picks the format, ``.tar.gz`` or ``.zip``.

    Returns:
        The archive.
    """
    import tarfile

    staging = tmp_path / "archive_staging"
    build_official_annotations(staging, plan)
    archive = tmp_path / name
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(staging / "ExDark_Annno", arcname="ExDark_Annno")
    return archive
