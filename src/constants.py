"""Fixed vocabulary shared by the data pipeline, the evaluation and the GUI.

Everything in this module is a fact about the datasets or about COCO, not a
tunable setting: tunables live in ``configs/*.yaml``. Keeping the vocabulary in
one place means the label converter, the baseline evaluation, the tests and the
Streamlit app can never disagree about what class id 7 means.
"""

from __future__ import annotations

#: The restoration families compared in the thesis. One definition, because four modules
#: spelled it out separately: the model builder, the trainer, the grid and the capacity table.
#: A family added to only some of them trains in the grid and then silently misses a row in the
#: capacity table, or is refused by the model builder with "unknown family" - neither of which
#: says that a copy of the list was forgotten.
FAMILIES: tuple[str, ...] = ("ae", "vae", "gan")

#: ExDark class order used for every YOLO label file in this project.
#: The order matches the official ``imageclasslist.txt`` numbering
#: (Bicycle=1 .. Table=12) with the last three names spelled the COCO way.
EXDARK_CLASSES: tuple[str, ...] = (
    "bicycle",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cup",
    "dog",
    "motorbike",
    "people",
    "table",
)

#: ExDark -> COCO class name, for scoring a COCO-pretrained detector on ExDark.
EXDARK_TO_COCO: dict[str, str] = {
    "bicycle": "bicycle",
    "boat": "boat",
    "bottle": "bottle",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cup": "cup",
    "dog": "dog",
    "motorbike": "motorcycle",
    "people": "person",
    "table": "dining table",
}

#: The 80 COCO class names in Ultralytics index order. Verified against
#: ``YOLO("yolo26s.pt").names`` and ``YOLO("yolo11s.pt").names`` by
#: ``src.constants.check_coco_names`` (called at evaluation start-up).
COCO80_NAMES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

#: ExDark class -> COCO class index, resolved through :data:`COCO80_NAMES` so the
#: numbers are never typed by hand.
EXDARK_TO_COCO_ID: dict[str, int] = {
    name: COCO80_NAMES.index(coco_name) for name, coco_name in EXDARK_TO_COCO.items()
}

#: Official ExDark split sizes (paper and ``Dataset/README.md``).
OFFICIAL_SPLIT_IMAGES: dict[str, int] = {"train": 3000, "val": 1800, "test": 2563}

#: ExDark's own lighting types, in the order of the third column of
#: ``imageclasslist.txt`` (1-based), as listed in the authors' Groundtruth README:
#: Low(1), Ambient(2), Object(3), Single(4), Weak(5), Strong(6), Screen(7),
#: Window(8), Shadow(9), Twilight(10).
LIGHTING_TYPES: tuple[str, ...] = (
    "Low",
    "Ambient",
    "Object",
    "Single",
    "Weak",
    "Strong",
    "Screen",
    "Window",
    "Shadow",
    "Twilight",
)

#: Official number of annotated images and boxes in ExDark, counted from the
#: authors' own release (``ExDark_Annno``: 7,363 files, 23,710 boxes). The
#: Hugging Face mirror carries 7 fewer, all of them on the image below.
OFFICIAL_TOTAL_IMAGES: int = 7363
OFFICIAL_TOTAL_BOXES: int = 23710

#: Boxes in the ``fuhao7i/ExDark`` mirror's COCO files, and the image whose seven
#: boxes it drops. The mirror's annotation file for this image is named
#: ``2015_00391.jpg.txt`` while the image is ``2015_00391.JPG``, and the only
#: image in the whole dataset whose annotation and image extensions differ in
#: case is that one, so its labels depend on matching the two by stem.
MIRROR_TOTAL_BOXES: int = 23703
MIRROR_SHORT_IMAGE: str = "2015_00391"
MIRROR_SHORT_BOXES: int = 7

#: Official number of images per class (``Dataset/README.md``).
OFFICIAL_CLASS_IMAGE_COUNTS: dict[str, int] = {
    "bicycle": 652,
    "boat": 679,
    "bottle": 547,
    "bus": 527,
    "car": 638,
    "cat": 735,
    "chair": 648,
    "cup": 519,
    "dog": 801,
    "motorbike": 503,
    "people": 609,
    "table": 505,
}

#: File extensions treated as images when scanning a dataset directory.
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

#: Files that operating systems drop into folders and that are never data.
IGNORED_FILENAMES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})


def check_coco_names(model_names: dict[int, str] | list[str]) -> None:
    """Fail loudly when a detector's class vocabulary is not COCO-80.

    A silent mismatch here would score predictions against the wrong class
    names and quietly produce a plausible, wrong mAP.
    """
    if isinstance(model_names, dict):
        names = [model_names[i] for i in sorted(model_names)]
    else:
        names = list(model_names)
    if tuple(names) != COCO80_NAMES:
        raise ValueError(
            "The loaded detector does not use the 80 COCO class names this "
            "project maps ExDark onto, so its predictions cannot be scored. "
            f"Expected {len(COCO80_NAMES)} COCO names, got {len(names)}."
        )
