"""Descriptive statistics for the two datasets (the Stage 1 data card).

The data card answers questions a supervisor asks before any model is trained:
how many images and boxes per class, how dark are the images, how large are
they, and how do the two datasets differ. Everything is written as CSV plus
figures so the numbers can go straight into a thesis table and the figures into
an appendix.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: figures are files, never windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.constants import IMAGE_EXTENSIONS, LIGHTING_TYPES  # noqa: E402
from src.imaging import open_image  # noqa: E402
from src.logging_utils import read_json_or_none, write_frame_csv, write_json  # noqa: E402
from src.data.exdark_to_yolo import (  # noqa: E402
    conversion_report,
    label_anomalies,
    load_lighting,
)
from src.data.exclusions import split_membership  # noqa: E402
from src.plots import (  # noqa: E402
    apply_style,
    plot_box_density,
    plot_label_distribution,
    plot_lighting_distribution,
    save_figure,
)
from src.visualize import luminance_stats, read_yolo_label  # noqa: E402

__all__ = ["DataCardResult", "build_exdark_data_card", "build_lol_data_card"]

#: Split names written by the label converter, in reporting order.
SPLIT_ORDER = ("train", "val", "test")


@dataclass(frozen=True)
class DataCardResult:
    """Paths written by a data card build."""

    csv_paths: dict[str, Path]
    figure_paths: list[Path]
    summary: dict[str, Any]


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"image directory not found: {directory}")
    files = [
        path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(f"no images found in {directory}")
    return files


def _subsample(files: Sequence[Path], sample_size: int, seed: int) -> list[Path]:
    """Return every file, or a seeded random subset of ``sample_size``."""
    if sample_size <= 0 or sample_size >= len(files):
        return list(files)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(files), size=sample_size, replace=False))
    return [files[int(index)] for index in indices]


def _describe_split(
    files: Sequence[Path],
    labels_dir: Path,
    class_names: Sequence[str],
    split: str,
    sample_size: int,
    seed: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect per-image statistics and per-class counts for one split."""
    selected = _subsample(files, sample_size, seed)
    if len(selected) < len(files):
        logger.info(
            "%s: measuring %d of %d images for the brightness statistics "
            "(data_card.sample_size=%d); class counts use every label file",
            split,
            len(selected),
            len(files),
            sample_size,
        )

    # Per-class counts use every label file, not the sampled subset.
    class_images = np.zeros(len(class_names), dtype=np.int64)
    class_boxes = np.zeros(len(class_names), dtype=np.int64)
    for image_path in files:
        boxes = read_yolo_label(labels_dir / f"{image_path.stem}.txt")
        for class_id, *_ in boxes:
            class_boxes[class_id] += 1
        for class_id in {box[0] for box in boxes}:
            class_images[class_id] += 1

    rows: list[dict[str, Any]] = []
    for image_path in tqdm(selected, desc=f"data card [{split}]", unit="img", leave=False):
        boxes = read_yolo_label(labels_dir / f"{image_path.stem}.txt")
        with open_image(image_path) as image:
            width, height = image.size
            stats = luminance_stats(image)
        rows.append(
            {
                "split": split,
                "file": image_path.name,
                "width": width,
                "height": height,
                "megapixels": round(width * height / 1e6, 3),
                "mean_luma": round(stats["mean"], 4),
                "median_luma": round(stats["median"], 4),
                "p05_luma": round(stats["p05"], 4),
                "p95_luma": round(stats["p95"], 4),
                "dark_fraction": round(stats["dark_fraction"], 4),
                "n_boxes": len(boxes),
            }
        )

    per_class = pd.DataFrame(
        {
            "split": split,
            "class_id": list(range(len(class_names))),
            "class_name": list(class_names),
            "images": class_images,
            "boxes": class_boxes,
        }
    )
    return pd.DataFrame(rows), per_class


def _plot_brightness(histogram: pd.DataFrame, out_path: Path) -> Path:
    apply_style()
    figure, axes = plt.subplots(figsize=(7, 4))
    for split in SPLIT_ORDER:
        subset = histogram[histogram["split"] == split]
        if subset.empty:
            continue
        axes.plot(subset["bin_center"], subset["count"], label=split)
    axes.set_xlabel("Mean luminance (0 = black, 1 = white)")
    axes.set_ylabel("Images")
    axes.set_title("ExDark brightness distribution")
    axes.set_xlim(0, 1)
    axes.legend()
    figure.tight_layout()
    return save_figure(figure, out_path)


def _plot_class_counts(per_class: pd.DataFrame, out_path: Path) -> Path:
    apply_style()
    names = list(dict.fromkeys(per_class["class_name"]))
    splits = [split for split in SPLIT_ORDER if split in set(per_class["split"])]
    figure, axes = plt.subplots(figsize=(8, 4))
    width = 0.8 / max(len(splits), 1)
    positions = np.arange(len(names))
    for offset, split in enumerate(splits):
        subset = per_class[per_class["split"] == split].set_index("class_name").reindex(names)
        axes.bar(positions + offset * width, subset["boxes"].fillna(0), width=width, label=split)
    axes.set_xticks(positions + width * (len(splits) - 1) / 2)
    axes.set_xticklabels(names, rotation=45, ha="right")
    axes.set_ylabel("Annotated boxes")
    axes.set_title("ExDark boxes per class and split")
    axes.legend()
    figure.tight_layout()
    return save_figure(figure, out_path)


def _plot_image_sizes(images: pd.DataFrame, out_path: Path) -> Path:
    apply_style()
    figure, axes = plt.subplots(figsize=(6, 4))
    axes.scatter(images["width"], images["height"], s=8, alpha=0.5)
    axes.set_xlabel("Width (px)")
    axes.set_ylabel("Height (px)")
    axes.set_title("ExDark image sizes")
    figure.tight_layout()
    return save_figure(figure, out_path)


def _box_centres(yolo_root: Path, logger: logging.Logger) -> np.ndarray | None:
    """Normalised centres of every annotated box, for the density heatmap.

    Args:
        yolo_root: Converted dataset root.
        logger: Logger.

    Returns:
        An ``(N, 2)`` array of ``(cx, cy)`` in 0..1, or ``None`` when there are no
        label files.
    """
    centres: list[tuple[float, float]] = []
    for label_path in sorted((yolo_root / "labels").glob("*/*.txt")):
        for _, cx, cy, _, _ in read_yolo_label(label_path):
            centres.append((cx, cy))
    if not centres:
        logger.warning("no boxes found under %s; box density figure skipped", yolo_root)
        return None
    return np.asarray(centres, dtype=np.float64)


def conversion_summary(
    yolo_root: Path, per_class: pd.DataFrame, class_names: Sequence[str]
) -> dict[str, Any]:
    """The conversion's own counts beside the card's, so a lost or relabelled box shows.

    The per-class table the card writes is counted from the converted tree, so it agrees
    with itself whatever the conversion did. ``conversion_report.json`` holds the counts the
    converter took from the authors' annotations, and the two are compared here: a
    difference means a box was dropped, clipped away or written under another class, which
    no other number in the card would reveal.

    Args:
        yolo_root: Converted dataset root, where the conversion report sits.
        per_class: The card's per-class frame, with ``class_name`` and ``boxes``.
        class_names: Class names in id order.

    Returns:
        ``{"report": bool, "boxes_total", "clipped_boxes", "dropped_boxes",
        "per_class_matches", "per_class_differences"}``; ``report`` is false when the tree
        carries no conversion report, and the comparison is then not claimed.
    """
    report = conversion_report(yolo_root)
    if not report:
        return {"report": False}
    per_split = report.get("boxes_per_class") or {}
    source = {
        name: int(sum(int(split.get(name) or 0) for split in per_split.values()))
        for name in class_names
    }
    card = {
        name: int(per_class.loc[per_class["class_name"] == name, "boxes"].sum())
        for name in class_names
    }
    differences = {
        name: {"card": card[name], "conversion": source[name]}
        for name in class_names
        if card[name] != source[name]
    }
    return {
        "report": True,
        "boxes_total": report.get("boxes_total"),
        "clipped_boxes": report.get("clipped_boxes"),
        "dropped_boxes": report.get("dropped_boxes"),
        "per_class_matches": not differences,
        "per_class_differences": differences,
    }


def build_exdark_data_card(
    yolo_root: Path,
    out_dir: Path,
    *,
    class_names: Sequence[str],
    sample_size: int = 0,
    brightness_bins: int = 40,
    seed: int = 0,
    logger: logging.Logger,
    limit_per_split: int = 0,
    membership: Mapping[str, set[str]] | None = None,
) -> DataCardResult:
    """Build the ExDark data card.

    Args:
        yolo_root: Converted dataset root (holds ``images/<split>`` and
            ``labels/<split>``).
        out_dir: Directory for the CSVs and figures.
        class_names: Class names indexed by class id.
        sample_size: Images sampled per split for the brightness and size
            statistics; ``0`` measures every image.
        brightness_bins: Number of histogram bins over the 0..1 luminance range.
        seed: Seed for the subsample.
        logger: Logger for progress and warnings.
        limit_per_split: Hard cap on images per split, for smoke tests. ``0``
            means no cap.
        membership: ``{split: stems}`` the official split and the committed exclusions
            name, from :func:`src.data.exclusions.split_membership`. Frames outside it are
            counted and left out rather than measured: the card is the artifact the counts
            are quoted from, and a tree that still holds a frame its split dropped would
            otherwise contribute to the numbers every other reader refuses to score. ``None``
            means the membership could not be derived (no raw split list on this machine) and
            the card says so instead of claiming it checked.

    Returns:
        The written paths and a summary dictionary.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    image_frames: list[pd.DataFrame] = []
    class_frames: list[pd.DataFrame] = []
    anomalies: dict[str, dict[str, Any]] = {}
    non_members: dict[str, int] = {}
    for split in SPLIT_ORDER:
        images_dir = yolo_root / "images" / split
        labels_dir = yolo_root / "labels" / split
        if not images_dir.is_dir():
            logger.warning("split %r missing in %s; skipped in the data card", split, yolo_root)
            continue
        files = _list_images(images_dir)
        if membership is not None and split in membership:
            members = membership[split]
            kept = [path for path in files if path.stem in members]
            non_members[split] = len(files) - len(kept)
            if non_members[split]:
                logger.warning(
                    "%s: %d frame(s) in the converted tree are not members of the split and "
                    "are left out of the card (%s)",
                    split,
                    non_members[split],
                    [path.name for path in files if path.stem not in members][:3],
                )
            files = kept
        if limit_per_split > 0:
            files = files[:limit_per_split]
            logger.info(
                "%s: data card limited to %d image(s); the label-anomaly count still covers "
                "every label file in the tree, including the frames this card did not measure",
                split,
                len(files),
            )
        frame, per_class = _describe_split(
            files, labels_dir, class_names, split, sample_size, seed, logger
        )
        image_frames.append(frame)
        class_frames.append(per_class)
        # Annotations a run will not use as written: an out-of-range class id is dropped from
        # the ground truth and a repeated box is counted twice. Carried in the card so the
        # number sits beside the counts it distorts.
        counted = label_anomalies(labels_dir, range(len(class_names)))
        # The count is of the label files on disk, not of the frames this card measured: it is
        # read whether or not --limit cut the sample, and it includes a frame the membership
        # left out, so it says so beside the number rather than leaving a reader to attribute
        # it to the frames the card counted.
        counted["covers"] = (
            "every label file in the tree, including frames this card did not measure"
        )
        anomalies[str(split)] = counted

    if not image_frames:
        raise FileNotFoundError(f"no split directories found under {yolo_root}")

    images = pd.concat(image_frames, ignore_index=True)
    per_class = pd.concat(class_frames, ignore_index=True)

    # Brightness histogram over the measured images, per split.
    edges = np.linspace(0.0, 1.0, brightness_bins + 1)
    histogram_rows: list[dict[str, Any]] = []
    for split, subset in images.groupby("split"):
        counts, _ = np.histogram(subset["mean_luma"].to_numpy(), bins=edges)
        for index, count in enumerate(counts):
            histogram_rows.append(
                {
                    "split": split,
                    "bin_left": round(float(edges[index]), 4),
                    "bin_right": round(float(edges[index + 1]), 4),
                    "bin_center": round(float((edges[index] + edges[index + 1]) / 2), 4),
                    "count": int(count),
                }
            )
    histogram = pd.DataFrame(histogram_rows)

    csv_paths = {
        "images": out_dir / "data_card_images.csv",
        "per_class": out_dir / "data_card_per_class.csv",
        "brightness_histogram": out_dir / "data_card_brightness_histogram.csv",
    }
    write_frame_csv(images, csv_paths["images"])
    write_frame_csv(per_class, csv_paths["per_class"])
    write_frame_csv(histogram, csv_paths["brightness_histogram"])

    figure_paths = [
        _plot_brightness(histogram, out_dir / "fig_brightness_histogram.png"),
        _plot_class_counts(per_class, out_dir / "fig_class_counts.png"),
        _plot_image_sizes(images, out_dir / "fig_image_sizes.png"),
    ]

    # Publication versions of the two figures a reader looks at first: how many
    # images each class has in each split, and where the boxes sit in the frame.
    label_counts: dict[str, list[int]] = {}
    for split in sorted(per_class["split"].unique()):
        subset = per_class[per_class["split"] == split]
        counts_by_name = dict(zip(subset["class_name"], subset["images"]))
        label_counts[str(split)] = [int(counts_by_name.get(name, 0)) for name in class_names]
    distribution = plot_label_distribution(
        label_counts,
        class_names,
        out_dir / "fig_label_distribution.png",
        title="ExDark: annotated images per class and split",
    )
    if distribution is not None:
        figure_paths.append(distribution)
    centres = _box_centres(yolo_root, logger)
    density = plot_box_density(centres, out_dir / "fig_box_density.png")
    if density is not None:
        figure_paths.append(density)

    summary = {
        "dataset": "exdark",
        "measured_images": int(len(images)),
        # The conversion's own record, kept beside the counts it produced. The per-class table
        # above is counted from the converted tree, so it agrees with itself by construction;
        # these numbers come from the authors' annotations at conversion time, and a difference
        # between the two is the only thing that would show a box lost or relabelled on the way.
        "conversion": conversion_summary(yolo_root, per_class, class_names),
        # Which frames were measured, and which the split does not name. The second count is
        # zero on a tree built by today's converter; it is here so a stale one cannot pass as
        # a clean card.
        "membership": {
            "checked": membership is not None,
            "non_member_frames": non_members,
        },
        "per_split": {
            split: {
                "measured_images": int((images["split"] == split).sum()),
                "boxes": int(per_class.loc[per_class["split"] == split, "boxes"].sum()),
                "mean_luma": round(float(images.loc[images["split"] == split, "mean_luma"].mean()), 4),
                "median_luma": round(
                    float(images.loc[images["split"] == split, "mean_luma"].median()), 4
                ),
                "dark_fraction": round(
                    float(images.loc[images["split"] == split, "dark_fraction"].mean()), 4
                ),
            }
            for split in sorted(images["split"].unique())
        },
        "image_size": {
            "min_width": int(images["width"].min()),
            "max_width": int(images["width"].max()),
            "min_height": int(images["height"].min()),
            "max_height": int(images["height"].max()),
            "median_megapixels": round(float(images["megapixels"].median()), 3),
        },
        "boxes_per_class": {
            name: int(per_class.loc[per_class["class_name"] == name, "boxes"].sum())
            for name in class_names
        },
        "label_anomalies": anomalies,
        "csv": {key: str(path) for key, path in csv_paths.items()},
        "figures": [str(path) for path in figure_paths],
    }
    write_json(out_dir / "data_card_summary.json", summary)
    logger.info("data card written to %s", out_dir)
    return DataCardResult(csv_paths=csv_paths, figure_paths=figure_paths, summary=summary)


def write_lighting_distribution(
    classlist_path: Path,
    out_dir: Path,
    split_map: dict[int, str],
    logger: logging.Logger,
    *,
    project_root: Path,
    exclusions_file: str = "",
) -> dict[str, Any] | None:
    """Count images per lighting condition per split, from the authors' labels.

    ExDark labels every image with one of ten lighting conditions. Those labels
    are the dataset's own statement about what makes an image hard, so they are
    reported next to the derived mean luminance rather than left in a file.

    The counts are of the membership a training run sees: the frames the exclusion
    list takes out of a split are not counted in it, or the card would describe a
    split the runs do not use.

    Args:
        classlist_path: ``imageclasslist.txt`` from the dataset repository.
        out_dir: Directory for the CSV, the figure and the summary entry.
        split_map: Split column value -> split name.
        logger: Logger.
        project_root: Project root the exclusion list is resolved against.
        exclusions_file: Committed exclusion list, relative to the project root.

    Returns:
        The summary dictionary, or ``None`` when the class list is absent.
    """
    if not classlist_path.is_file():
        logger.warning("no %s; skipping the lighting distribution", classlist_path)
        return None
    splits, excluded = split_membership(
        classlist_path, split_map, project_root, exclusions_file
    )
    if excluded:
        logger.info(
            "lighting distribution: %d duplicate frame(s) are not counted in their split",
            len(excluded),
        )
    lighting = load_lighting(classlist_path)
    counts: dict[str, dict[str, int]] = {split: {} for split in SPLIT_ORDER}
    for file_name, split in splits.items():
        condition = lighting.get(file_name)
        if condition is None:
            continue
        counts.setdefault(split, {})
        counts[split][condition] = counts[split].get(condition, 0) + 1

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"split": split, "lighting": name, "images": count}
        for split, per_split in counts.items()
        for name, count in per_split.items()
    ]
    csv_path = out_dir / "data_card_lighting.csv"
    write_frame_csv(pd.DataFrame(rows).sort_values(["split", "lighting"]), csv_path)
    figure_path = plot_lighting_distribution(
        counts, out_dir / "fig_lighting_distribution.png", order=list(LIGHTING_TYPES)
    )
    summary = {
        "source": str(classlist_path),
        "per_split": counts,
        "csv": str(csv_path),
        "figure": str(figure_path) if figure_path else None,
    }
    write_json(out_dir / "data_card_lighting.json", summary)
    logger.info(
        "lighting labels: %d images across %d conditions",
        len(splits),
        sum(1 for name in LIGHTING_TYPES if any(name in per_split for per_split in counts.values())),
    )
    return summary


def build_lol_data_card(
    lol_root: Path,
    out_dir: Path,
    *,
    sample_size: int = 0,
    seed: int = 0,
    logger: logging.Logger,
) -> DataCardResult:
    """Build the LOL data card: brightness of the dark frame, of the bright
    frame, and the PSNR between the two.

    PSNR here is descriptive only: it says how far the dark frame is from its
    reference, which is exactly the gap a restoration network has to close.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for split in ("our485", "eval15"):
        low_dir = lol_root / split / "low"
        high_dir = lol_root / split / "high"
        if not low_dir.is_dir() or not high_dir.is_dir():
            logger.warning("LOL split %r missing under %s; skipped", split, lol_root)
            continue
        files = _subsample(_list_images(low_dir), sample_size, seed)
        for low_path in tqdm(files, desc=f"data card [LOL {split}]", unit="img", leave=False):
            high_path = high_dir / low_path.name
            if not high_path.is_file():
                logger.warning("LOL pair missing a bright frame: %s", low_path.name)
                continue
            with open_image(low_path) as low_image, open_image(high_path) as high_image:
                low_stats = luminance_stats(low_image)
                high_stats = luminance_stats(high_image)
                low_array = np.asarray(low_image.convert("RGB"), dtype=np.float64) / 255.0
                high_array = np.asarray(high_image.convert("RGB"), dtype=np.float64) / 255.0
                mse = float(np.mean((low_array - high_array) ** 2))
                psnr = float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))
                width, height = low_image.size
            rows.append(
                {
                    "split": split,
                    "file": low_path.name,
                    "width": width,
                    "height": height,
                    "low_mean_luma": round(low_stats["mean"], 4),
                    "high_mean_luma": round(high_stats["mean"], 4),
                    "low_dark_fraction": round(low_stats["dark_fraction"], 4),
                    "high_dark_fraction": round(high_stats["dark_fraction"], 4),
                    "psnr_low_vs_high": round(psnr, 3),
                }
            )

    if not rows:
        raise FileNotFoundError(f"no LOL pairs found under {lol_root}")

    frame = pd.DataFrame(rows)
    csv_paths = {"images": out_dir / "data_card_lol_pairs.csv"}
    write_frame_csv(frame, csv_paths["images"])

    apply_style()
    figure, axes = plt.subplots(figsize=(6, 4))
    axes.scatter(frame["low_mean_luma"], frame["high_mean_luma"], s=10, alpha=0.6)
    axes.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="grey")
    axes.set_xlabel("Dark frame mean luminance")
    axes.set_ylabel("Bright frame mean luminance")
    axes.set_title("LOL pairs: how dark is the dark frame")
    figure.tight_layout()
    figure_path = out_dir / "fig_lol_brightness_pairs.png"
    save_figure(figure, figure_path)

    summary = {
        "dataset": "lol",
        "pairs": int(len(frame)),
        "per_split": {
            split: {
                "pairs": int((frame["split"] == split).sum()),
                "low_mean_luma": round(float(frame.loc[frame["split"] == split, "low_mean_luma"].mean()), 4),
                "high_mean_luma": round(
                    float(frame.loc[frame["split"] == split, "high_mean_luma"].mean()), 4
                ),
                "median_psnr_low_vs_high": round(
                    float(frame.loc[frame["split"] == split, "psnr_low_vs_high"].median()), 3
                ),
            }
            for split in sorted(frame["split"].unique())
        },
        "csv": {key: str(path) for key, path in csv_paths.items()},
        "figures": [str(figure_path)],
    }
    write_json(out_dir / "data_card_lol_summary.json", summary)
    logger.info("LOL data card written to %s", out_dir)
    return DataCardResult(csv_paths=csv_paths, figure_paths=[figure_path], summary=summary)
