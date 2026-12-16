"""Publication-quality figures, produced by every run.

One style, 300 dpi, no interactive backend, and every function tolerates missing
inputs. That last part matters: the training curves have nothing to draw until
Stage 2 exists, and a plotting module that crashes on an empty history would
break the first training run instead of the plot.

Every function returns the path it wrote (or ``None`` when there was nothing to
draw), so a caller can record exactly which figures exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

__all__ = [
    "apply_style",
    "plot_lighting_distribution",
    "save_figure",
    "plot_confidence_curves",
    "plot_confusion_matrices",
    "plot_map_by_brightness",
    "plot_map_by_variant",
    "plot_restoration_samples",
    "plot_restoration_training_history",
    "plot_detector_training_history",
]

#: One style for every figure in the thesis: readable at column width, no
#: chartjunk, colour-blind-safe defaults.
STYLE: dict[str, Any] = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 3.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
}

#: Cycled for multi-series figures; distinguishable in greyscale too.
COLOURS: tuple[str, ...] = ("#1f4e79", "#c55a11", "#2e7d32", "#6a1b9a", "#b71c1c", "#00695c")


def apply_style() -> None:
    """Apply :data:`STYLE` to matplotlib. Safe to call repeatedly."""
    plt.rcParams.update(STYLE)


def save_figure(figure: plt.Figure, path: Path) -> Path:
    """Write a figure at 300 dpi and close it, creating the directory.

    The one way a figure leaves this repository: the same dpi, the same tight
    bounding box, the same closing of the matplotlib handle. Modules that build
    their own axes call :func:`apply_style` first and hand the figure here, so a
    figure cannot end up at a different resolution from the rest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=STYLE["savefig.dpi"], bbox_inches="tight")
    plt.close(figure)
    return path


def plot_confidence_curves(
    curves: Mapping[str, Mapping[str, Sequence[float]]] | None,
    out_dir: Path,
    stem: str = "fig_curves",
) -> dict[str, Path]:
    """Precision, recall and F1 against confidence, one line per class.

    Args:
        curves: ``{class_name: {"confidence": ..., "precision": ..., "recall": ...,
            "f1": ...}}``. Missing or empty input draws nothing.
        out_dir: Directory for the three PNGs.
        stem: File-name prefix.

    Returns:
        ``{"precision_recall": path, "f1": path, "precision_recall_vs_conf": path}``
        for the figures that were written.
    """
    written: dict[str, Path] = {}
    if not curves:
        return written
    apply_style()

    figure, axes = plt.subplots(figsize=(3.6, 3.2))
    for position, (name, series) in enumerate(curves.items()):
        if not len(series.get("recall", [])):
            continue
        axes.plot(
            series["recall"],
            series["precision"],
            label=name,
            color=COLOURS[position % len(COLOURS)],
        )
    axes.set_xlabel("recall")
    axes.set_ylabel("precision")
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1.02)
    axes.set_title("Precision-recall, IoU 0.5")
    axes.legend(loc="lower left", ncol=2)
    written["precision_recall"] = save_figure(figure, out_dir / f"{stem}_precision_recall.png")

    figure, axes = plt.subplots(figsize=(3.6, 2.9))
    for position, (name, series) in enumerate(curves.items()):
        if not len(series.get("f1", [])):
            continue
        axes.plot(
            series["confidence"],
            series["f1"],
            label=name,
            color=COLOURS[position % len(COLOURS)],
        )
    axes.set_xlabel("confidence")
    axes.set_ylabel("F1")
    axes.set_ylim(0, 1.02)
    axes.set_title("F1 against confidence")
    written["f1"] = save_figure(figure, out_dir / f"{stem}_f1_confidence.png")

    figure, axes_list = plt.subplots(1, 2, figsize=(6.6, 2.9), sharex=True)
    for position, (name, series) in enumerate(curves.items()):
        if not len(series.get("confidence", [])):
            continue
        colour = COLOURS[position % len(COLOURS)]
        axes_list[0].plot(series["confidence"], series["precision"], label=name, color=colour)
        axes_list[1].plot(series["confidence"], series["recall"], label=name, color=colour)
    axes_list[0].set_ylabel("precision")
    axes_list[1].set_ylabel("recall")
    for axes in axes_list:
        axes.set_xlabel("confidence")
        axes.set_ylim(0, 1.02)
    axes_list[0].set_title("Precision against confidence")
    axes_list[1].set_title("Recall against confidence")
    figure.tight_layout()
    written["precision_recall_vs_conf"] = save_figure(figure, out_dir / f"{stem}_precision_recall_confidence.png")
    return written


def plot_confusion_matrices(
    matrix: np.ndarray | None,
    class_names: Sequence[str],
    out_dir: Path,
    stem: str = "fig_confusion",
) -> dict[str, Path]:
    """Confusion matrix, raw counts and row-normalised.

    Args:
        matrix: ``(n + 1, n + 1)`` counts from :func:`src.metrics.confusion_matrix`,
            the last row and column being "background".
        class_names: The ``n`` class names.
        out_dir: Directory for the PNGs.
        stem: File-name prefix.

    Returns:
        ``{"raw": path, "normalised": path}`` for the figures written.
    """
    written: dict[str, Path] = {}
    if matrix is None or not len(matrix):
        return written
    apply_style()
    labels = list(class_names) + ["background"]
    raw = np.asarray(matrix, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalised = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-12)

    for name, values, title, fmt in (
        ("raw", raw, "Confusion matrix (counts)", "{:.0f}"),
        ("normalised", normalised, "Confusion matrix (row-normalised)", "{:.2f}"),
    ):
        figure, axes = plt.subplots(figsize=(6.4, 5.4))
        image = axes.imshow(values, cmap="Blues", vmin=0, vmax=max(values.max(), 1e-9))
        axes.set_xticks(range(len(labels)))
        axes.set_yticks(range(len(labels)))
        axes.set_xticklabels(labels, rotation=45, ha="right")
        axes.set_yticklabels(labels)
        axes.set_xlabel("predicted")
        axes.set_ylabel("ground truth")
        axes.set_title(title)
        axes.grid(False)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                if values[row, column] <= 0:
                    continue
                axes.text(
                    column,
                    row,
                    fmt.format(values[row, column]),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if values[row, column] > values.max() * 0.6 else "black",
                )
        figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
        figure.tight_layout()
        written[name] = save_figure(figure, out_dir / f"{stem}_{name}.png")
    return written


def plot_map_by_brightness(
    rows: Sequence[Mapping[str, Any]] | None,
    out_path: Path,
    metric: str = "map50",
    x_label: str = "mean luminance bin",
    title: str = "mAP by brightness, per preprocessing",
) -> Path | None:
    """mAP per brightness bin, grouped by preprocessing variant, with intervals.

    Args:
        rows: One entry per ``(variant, bin)`` with ``variant``, ``label``,
            ``metric`` and optional ``low`` / ``high``.
        out_path: Where to write the PNG.
        metric: Key holding the value to plot.

    Returns:
        The path written, or ``None`` when there is nothing to draw.
    """
    if not rows:
        return None
    apply_style()
    variants = list(dict.fromkeys(str(row["variant"]) for row in rows))
    labels = list(dict.fromkeys(str(row["label"]) for row in rows))
    width = 0.8 / max(len(variants), 1)
    positions = np.arange(len(labels))

    figure, axes = plt.subplots(figsize=(6.4, 3.2))
    missing_interval = False
    for offset, variant in enumerate(variants):
        values, errors = [], []
        for label in labels:
            found = next(
                (row for row in rows if str(row["variant"]) == variant and str(row["label"]) == label),
                None,
            )
            value = float(found[metric]) if found and found.get(metric) is not None else np.nan
            values.append(value)
            low = found.get("low") if found else None
            high = found.get("high") if found else None
            finite = (
                low is not None
                and high is not None
                and np.isfinite(float(low))
                and np.isfinite(float(high))
                and np.isfinite(value)
            )
            if not finite:
                # A missing or non-finite interval is recorded as zero width and the
                # bar is hatched below, so it cannot pass for a precise estimate.
                errors.append([0.0, 0.0])
                if np.isfinite(value):
                    missing_interval = True
            else:
                errors.append([max(value - float(low), 0.0), max(float(high) - value, 0.0)])
        bars = axes.bar(
            positions + offset * width,
            values,
            width=width,
            label=variant,
            yerr=np.asarray(errors).T,
            capsize=2,
            color=COLOURS[offset % len(COLOURS)],
        )
        # A bar drawn without an interval is hatched, so it cannot be mistaken for a
        # bin whose uncertainty was simply small.
        for bar, error in zip(bars, errors):
            if error == [0.0, 0.0]:
                bar.set_hatch("//")
    axes.set_xticks(positions + width * (len(variants) - 1) / 2)
    axes.set_xticklabels(labels)
    axes.set_ylim(0, 1.02)
    axes.set_xlabel(x_label)
    axes.set_ylabel("mAP@0.5")
    axes.set_title(title)
    axes.legend(title="preprocessing")
    if missing_interval:
        # In the axis label rather than a floating note: it cannot be cropped and it
        # sits where a reader looks for what the bars mean.
        axes.set_xlabel(
            f"{x_label}\n(hatched: no interval, the bin was empty in every resample)",
            fontsize=8,
        )
    figure.tight_layout()
    return save_figure(figure, out_path)


def plot_map_by_variant(
    results: Sequence[Mapping[str, Any]] | None,
    out_path: Path,
    metric: str = "map50",
) -> Path | None:
    """mAP per model and preprocessing variant, with the bootstrap interval.

    Args:
        results: One entry per ``(model, variant)`` with ``model``, ``variant``,
            ``metric``, ``low`` and ``high``.
        out_path: Where to write the PNG.
        metric: Key holding the value to plot.

    Returns:
        The path written, or ``None`` when there is nothing to draw.
    """
    if not results:
        return None
    apply_style()
    models = list(dict.fromkeys(str(item["model"]) for item in results))
    variants = list(dict.fromkeys(str(item["variant"]) for item in results))
    width = 0.8 / max(len(variants), 1)
    positions = np.arange(len(models))

    figure, axes = plt.subplots(figsize=(max(4.2, 1.9 * len(models)), 3.2))
    for offset, variant in enumerate(variants):
        values, errors = [], []
        for model in models:
            found = next(
                (item for item in results if str(item["model"]) == model and str(item["variant"]) == variant),
                None,
            )
            value = float(found[metric]) if found else np.nan
            values.append(value)
            if found and found.get("low") is not None and found.get("high") is not None:
                errors.append([max(value - float(found["low"]), 0.0), max(float(found["high"]) - value, 0.0)])
            else:
                errors.append([0.0, 0.0])
        axes.bar(
            positions + offset * width,
            values,
            width=width,
            label=variant,
            yerr=np.asarray(errors).T,
            capsize=2,
            color=COLOURS[offset % len(COLOURS)],
        )
    axes.set_xticks(positions + width * (len(variants) - 1) / 2)
    axes.set_xticklabels(models)
    axes.set_ylim(0, 1.02)
    axes.set_ylabel("mAP@0.5")
    axes.set_title("Effect of preprocessing on the frozen detector")
    axes.legend(title="preprocessing")
    figure.tight_layout()
    return save_figure(figure, out_path)


def plot_lighting_distribution(
    counts: Mapping[str, Mapping[str, int]] | None,
    out_path: Path,
    order: Sequence[str] | None = None,
) -> Path | None:
    """ExDark's own lighting labels: images per condition per split.

    Args:
        counts: ``{split: {lighting name: images}}``.
        out_path: Where to write the PNG.
        order: Lighting names in the authors' order; the keys of ``counts`` are
            used when omitted.

    Returns:
        The path written, or ``None`` when there is nothing to draw.
    """
    if not counts:
        return None
    splits = list(counts)
    names = list(order or sorted({name for per_split in counts.values() for name in per_split}))
    if not names:
        return None
    apply_style()
    figure, axes = plt.subplots(figsize=(7.2, 3.4))
    width = 0.8 / max(len(splits), 1)
    positions = np.arange(len(names))
    for offset, split in enumerate(splits):
        values = [counts[split].get(name, 0) for name in names]
        axes.bar(positions + offset * width, values, width=width, label=split,
                 color=COLOURS[offset % len(COLOURS)])
    axes.set_xticks(positions + width * (len(splits) - 1) / 2)
    axes.set_xticklabels(names, rotation=30, ha="right")
    axes.set_ylabel("Images")
    axes.set_title("ExDark images per lighting condition and split")
    axes.legend()
    figure.tight_layout()
    return save_figure(figure, out_path)


def plot_pipeline_diagram(
    out_path: Path, stage2_planned: bool = True, view: str = "stage1"
) -> Path:
    """The pipeline as it actually is: preprocessing, then a frozen detector.

    Stage 1 has no learned restoration, and the diagram has to say so rather than
    borrowing the single-stage picture a plain detector paper would use. The
    learned restoration stage of Stage 2 is drawn dashed and labelled as planned,
    with an arrow showing that it replaces the preprocessing branch rather than
    sitting on top of it.

    ``view="thesis"`` draws the other pipeline figure instead: the whole project
    on one page, from the two datasets to the three things the result says, with
    the question each stage answers under it. That is the figure a reader needs
    before they read any of the code, and it is a different figure from this one,
    not a bigger version of it: this one is the Stage 1 run's own record of what
    it measured. One function, because two pipeline drawings in one module drift
    apart and the reader is then told two different stories.

    Args:
        out_path: Where to write the PNG.
        stage2_planned: Draw the planned Stage 2 restoration box (``stage1`` view).
        view: ``"stage1"`` for the evaluated Stage 1 pipeline, ``"thesis"`` for
            the whole-project overview.

    Returns:
        The path written.

    Raises:
        ValueError: If ``view`` is neither of the two names above.
    """
    if view == "thesis":
        return _plot_thesis_overview(out_path)
    if view != "stage1":
        raise ValueError(f"unknown pipeline view {view!r}: expected 'stage1' or 'thesis'")

    apply_style()
    figure, axes = plt.subplots(figsize=(7.2, 3.0))
    axes.set_xlim(0, 10)
    axes.set_ylim(0, 5)
    axes.axis("off")

    def box(x, y, width, height, text, colour, dashed=False, fontsize=7.5):
        patch = plt.Rectangle(
            (x, y),
            width,
            height,
            facecolor=colour,
            edgecolor="#1f1f1f",
            linewidth=0.9,
            linestyle="--" if dashed else "-",
            alpha=0.95,
        )
        axes.add_patch(patch)
        axes.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fontsize)

    def arrow(x_start, y_start, x_end, y_end, dashed=False, colour="#1f1f1f"):
        axes.annotate(
            "",
            xy=(x_end, y_end),
            xytext=(x_start, y_start),
            arrowprops=dict(
                arrowstyle="-|>", linewidth=0.9, color=colour, linestyle="--" if dashed else "-"
            ),
        )

    box(0.15, 2.2, 1.6, 1.1, "ExDark test\nimage", "#dbe5f1")
    box(2.3, 1.5, 2.0, 2.5, "Preprocessing\nvariant\n\nnone\ngamma\nclahe", "#e8f0e0")
    box(4.9, 2.2, 1.9, 1.1, "Frozen detector\nYOLO26s / YOLO11s\n(COCO weights)", "#fbe4d5")
    box(7.4, 1.5, 2.4, 2.5, "Evaluation\n\nmAP@0.5 and\nmAP@0.5:0.95\nwith interval\nper class, per bin", "#e6e0f0")

    arrow(1.75, 2.75, 2.3, 2.75)
    arrow(4.3, 2.75, 4.9, 2.75)
    arrow(6.8, 2.75, 7.4, 2.75)

    if stage2_planned:
        # The label is long: the box is sized to it rather than the label squeezed
        # into a box that clips its last word.
        box(
            1.15,
            4.15,
            6.3,
            0.7,
            "Stage 2 (planned): learned restoration - autoencoder / VAE / GAN",
            "#f2f2f2",
            dashed=True,
            fontsize=7.2,
        )
        arrow(4.55, 4.15, 4.55, 3.05, dashed=True, colour="#6a6a6a")
        axes.text(4.62, 3.6, "replaces the preprocessing branch", fontsize=6.5, color="#4a4a4a")

    axes.text(
        0.15,
        0.35,
        "No training in Stage 1: every number is a frozen COCO detector scored on raw ExDark.",
        fontsize=7,
    )
    axes.set_title("Restoration before detection: the evaluated pipeline", fontsize=9.5)
    figure.tight_layout()
    return save_figure(figure, out_path)


def _overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    tolerance: float = 0.008,
) -> bool:
    """Whether two boxes in inches share more than a hairline."""
    overlap_x = min(first[2], second[2]) - max(first[0], second[0])
    overlap_y = min(first[3], second[3]) - max(first[1], second[1])
    return overlap_x > tolerance and overlap_y > tolerance


def _layout_problems(
    figure: plt.Figure,
    axes: plt.Axes,
    containers: Sequence[tuple[plt.text.Text, tuple[float, float, float, float]]],
) -> list[str]:
    """Every label that collides with another or runs outside its own box.

    A figure whose labels overlap is a figure nobody can read, and the mistake is
    invisible to the code that drew it: the text was placed at a number, not at a
    place. So the extents are measured on the drawn canvas and the figure is
    refused rather than written. Boxes are ``(x, y, width, height)`` in inches,
    the same coordinates the drawing uses.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    to_data = axes.transData.inverted()

    drawn: list[tuple[str, tuple[float, float, float, float]]] = []
    for artist in axes.texts:
        body = artist.get_text().strip()
        if not body:
            continue
        box = artist.get_window_extent(renderer=renderer)
        corners = [to_data.transform((box.x0, box.y0)), to_data.transform((box.x1, box.y1))]
        drawn.append(
            (
                body,
                (
                    min(point[0] for point in corners),
                    min(point[1] for point in corners),
                    max(point[0] for point in corners),
                    max(point[1] for point in corners),
                ),
            )
        )

    problems: list[str] = []
    page_width, page_height = figure.get_size_inches()
    for body, (x0, y0, x1, y1) in drawn:
        if x0 < -0.02 or y0 < -0.02 or x1 > page_width + 0.02 or y1 > page_height + 0.02:
            problems.append(f"label runs off the page: {body!r}")
    for index, (body, box) in enumerate(drawn):
        for other_body, other_box in drawn[index + 1 :]:
            if _overlap(box, other_box):
                problems.append(f"two labels collide: {body!r} and {other_body!r}")

    for artist, (x, y, width, height) in containers:
        box = _extent_in_inches(artist, to_data, renderer)
        if box is None:
            continue
        if (
            box[0] < x - 0.01
            or box[1] < y - 0.01
            or box[2] > x + width + 0.01
            or box[3] > y + height + 0.01
        ):
            problems.append(f"label does not fit its box: {artist.get_text()!r}")
    return problems


def _extent_in_inches(
    artist: plt.text.Text, to_data: Any, renderer: Any
) -> tuple[float, float, float, float] | None:
    """One text's drawn extent in the axes' own units, or ``None`` when empty."""
    if not artist.get_text().strip():
        return None
    box = artist.get_window_extent(renderer=renderer)
    corners = [to_data.transform((box.x0, box.y0)), to_data.transform((box.x1, box.y1))]
    return (
        min(point[0] for point in corners),
        min(point[1] for point in corners),
        max(point[0] for point in corners),
        max(point[1] for point in corners),
    )


def _plot_thesis_overview(out_path: Path) -> Path:
    """The whole project on one page: two datasets, four stages, one answer.

    The reader this is drawn for has not opened the code, so the figure has to
    answer three questions without a legend or a caption: what is being compared,
    in what order, and what comes out at the end. Two lanes carry the two datasets
    into the stage that uses each, the lanes meet at the stage that measures the
    detector on restored images, and every stage has the question it answers on one
    line underneath it. The two detection protocols sit side by side inside that
    stage in two colours, because telling them apart is the point of the design.

    Coordinates are inches on a page-width figure, so a font size here is the size
    printed. Nothing is placed by eye alone: :func:`_layout_problems` measures every
    label and refuses to write a figure whose labels overlap or overrun a box.
    """
    apply_style()
    page_width, page_height = 7.2, 5.0
    ink = "#1f1f1f"
    navy = "#1f4e79"
    rust = "#c55a11"
    violet = "#5b4b8a"
    bar_height = 0.24

    figure = plt.figure(figsize=(page_width, page_height))
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_xlim(0.0, page_width)
    axes.set_ylim(0.0, page_height)
    axes.axis("off")

    #: Labels that must also stay inside the box they were drawn in.
    containers: list[tuple[plt.text.Text, tuple[float, float, float, float]]] = []

    def panel(x, y, width, height, face, edge=ink, linewidth=0.9):
        axes.add_patch(
            plt.Rectangle(
                (x, y), width, height, facecolor=face, edgecolor=edge, linewidth=linewidth
            )
        )

    def write(
        x,
        y,
        body,
        fontsize=8.5,
        weight="normal",
        colour=ink,
        style="normal",
        ha="left",
        box=None,
    ):
        artist = axes.text(
            x,
            y,
            body,
            fontsize=fontsize,
            fontweight=weight,
            color=colour,
            fontstyle=style,
            ha=ha,
            va="center",
        )
        if box is not None:
            containers.append((artist, box))
        return artist

    def card(x, y, width, height, title, lines, face="#ffffff", step=0.15):
        """A titled card: a dark bar naming the stage, then the body lines."""
        box = (x, y, width, height)
        panel(x, y, width, height, face)
        panel(x, y + height - bar_height, width, bar_height, navy)
        write(x + 0.08, y + height - bar_height / 2, title, weight="bold", colour="#ffffff", box=box)
        top = y + height - bar_height - 0.13
        for index, line in enumerate(lines):
            write(
                x + 0.08,
                top - index * step,
                line,
                weight="bold" if index == 0 else "normal",
                box=box,
            )

    def lane(x, y, width, height, label, lines, face, edge, style="normal"):
        """One labelled box inside a card: a bold heading, then short lines."""
        box = (x, y, width, height)
        panel(x, y, width, height, face, edge=edge, linewidth=1.0)
        write(x + 0.07, y + height - 0.13, label, fontsize=8, weight="bold", colour=edge, box=box)
        for index, line in enumerate(lines):
            write(x + 0.07, y + height - 0.29 - index * 0.145, line, fontsize=8, style=style, box=box)

    def arrow(x_start, y_start, x_end, y_end):
        axes.annotate(
            "",
            xy=(x_end, y_end),
            xytext=(x_start, y_start),
            arrowprops=dict(
                arrowstyle="-|>",
                linewidth=1.0,
                color=ink,
                shrinkA=0.0,
                shrinkB=0.0,
                mutation_scale=9.0,
            ),
        )

    columns = ((0.10, 1.26), (1.60, 1.70), (3.48, 1.62), (5.28, 1.72))
    left_edge = columns[0][0]
    right_edge = columns[-1][0] + columns[-1][1]
    problem_span = (left_edge, 4.12, right_edge - left_edge, 0.52)
    card_top, short_height = 4.00, 1.12
    row_one = card_top - short_height
    row_two = row_one - 0.40 - short_height
    tall_height = card_top - row_two
    question_gap = 0.14

    write(
        left_edge,
        4.75,
        "Restoration before detection: what the code measures, stage by stage",
        fontsize=11,
        weight="bold",
    )

    panel(*problem_span, face="#f2f2f2")
    write(
        left_edge + 0.12,
        4.46,
        "The problem: in low light the detector misses objects it should find.",
        fontsize=9,
        weight="bold",
        box=problem_span,
    )
    write(
        left_edge + 0.12,
        4.26,
        "The question: does restoring the image first make detection better?",
        style="italic",
        box=problem_span,
    )

    # The two datasets, one lane each, so which data belongs to which stage is
    # visible before a single arrow is followed.
    card(
        columns[0][0],
        row_one,
        columns[0][1],
        short_height,
        "ExDark",
        ["Detection data", "7,363 dark photos", "23,710 boxes", "12 object classes"],
        face="#dbe5f1",
    )
    card(
        columns[0][0],
        row_two,
        columns[0][1],
        short_height,
        "LOL",
        ["Restoration data", "500 dark + bright", "pairs, no boxes", "485 train, 15 test"],
        face="#e8f0e0",
    )

    card(
        columns[1][0],
        row_one,
        columns[1][1],
        short_height,
        "STAGE 1",
        [
            "The reference",
            "Frozen COCO detectors:",
            "YOLO26s and YOLO11s,",
            "no training, on raw",
            "ExDark: the bar to beat.",
        ],
    )
    card(
        columns[1][0],
        row_two,
        columns[1][1],
        short_height,
        "STAGE 2",
        [
            "Restore the image",
            "Three families on",
            "LOL pairs: AE, VAE",
            "and GAN, same",
            "data, same budget.",
        ],
    )

    card(
        columns[2][0],
        row_two,
        columns[2][1],
        tall_height,
        "STAGE 3",
        ["Detect again", "The same test frames,", "now restored."],
        face="#fbf6f2",
    )
    lane_x = columns[2][0] + 0.08
    lane_width = columns[2][1] - 0.16
    lane(
        lane_x,
        row_two + 0.86,
        lane_width,
        0.68,
        "PROTOCOL A",
        ["frozen detector,", "no training:", "the restorer alone"],
        face="#dbe5f1",
        edge=navy,
    )
    lane(
        lane_x,
        row_two + 0.10,
        lane_width,
        0.68,
        "PROTOCOL B",
        ["detector trained", "on that arm:", "the whole pipeline"],
        face="#fbe4d5",
        edge=rust,
    )

    card(
        columns[3][0],
        row_two,
        columns[3][1],
        tall_height,
        "STAGE 4",
        ["Is it real?", "Four checks per arm."],
        face="#f2eff7",
    )
    checks = (
        ("Bootstrap intervals", "how wide the gap is"),
        ("Paired tests", "is the gap real?"),
        ("Effect sizes", "how big the gap is"),
        ("Transfer coefficient", "does quality predict mAP"),
    )
    check_x = columns[3][0] + 0.08
    check_width = columns[3][1] - 0.16
    for index, (label, gloss) in enumerate(checks):
        lane(
            check_x,
            row_two + 0.10 + (3 - index) * 0.46,
            check_width,
            0.40,
            label,
            [gloss],
            face="#ffffff",
            edge=violet,
            style="italic",
        )

    answer_span = (left_edge, 0.22, right_edge - left_edge, 0.80)
    panel(*answer_span, face=navy, edge=navy)
    write(
        left_edge + 0.14,
        0.62,
        "THE ANSWER",
        fontsize=9.5,
        weight="bold",
        colour="#ffffff",
        box=answer_span,
    )

    answers = (
        ("Does it help?", "yes or no, with interval"),
        ("How big is the gain?", "mAP difference per arm"),
        ("Which family wins?", "AE vs VAE vs GAN"),
    )
    answer_width = 1.76
    for index, (question, detail) in enumerate(answers):
        x = left_edge + 1.34 + index * (answer_width + 0.10)
        box = (x, 0.29, answer_width, 0.66)
        panel(*box, face="#ffffff", edge="#ffffff")
        write(x + 0.10, 0.72, question, fontsize=8.5, weight="bold", box=box)
        write(x + 0.10, 0.47, detail, fontsize=8, box=box)

    # The question each stage answers, on one line under the stage itself.
    write(
        columns[1][0] + columns[1][1] / 2,
        row_one - question_gap,
        "How weak is the baseline?",
        style="italic",
        ha="center",
    )
    write(
        columns[1][0] + columns[1][1] / 2,
        row_two - question_gap,
        "Can each family restore?",
        style="italic",
        ha="center",
    )
    write(
        columns[2][0] + columns[2][1] / 2,
        row_two - question_gap,
        "Does restored input detect better?",
        style="italic",
        ha="center",
    )
    write(
        columns[3][0] + columns[3][1] / 2,
        row_two - question_gap,
        "Is the difference real?",
        style="italic",
        ha="center",
    )

    row_one_middle = row_one + short_height / 2
    row_two_middle = row_two + short_height / 2
    tall_middle = row_two + tall_height / 2
    arrow(columns[0][0] + columns[0][1], row_one_middle, columns[1][0], row_one_middle)
    arrow(columns[0][0] + columns[0][1], row_two_middle, columns[1][0], row_two_middle)
    arrow(columns[1][0] + columns[1][1], row_one_middle, columns[2][0], row_one_middle)
    arrow(columns[1][0] + columns[1][1], row_two_middle, columns[2][0], row_two_middle)
    arrow(columns[2][0] + columns[2][1], tall_middle, columns[3][0], tall_middle)
    # Down into the answer band, in the gap between the last two questions so the
    # arrow never crosses a label.
    arrow(5.375, row_two, 5.375, answer_span[1] + answer_span[3])

    problems = _layout_problems(figure, axes, containers)
    if problems:
        plt.close(figure)
        raise RuntimeError("the thesis overview figure does not fit: " + "; ".join(problems))
    return save_figure(figure, out_path)


def plot_label_distribution(
    counts: Mapping[str, Mapping[str, Sequence[int]]] | None,
    class_names: Sequence[str],
    out_path: Path,
    title: str = "Annotated images per class and split",
) -> Path | None:
    """Grouped bars: one group per class, one bar per split.

    Args:
        counts: ``{split: {class_name: [count, ...]}}`` or
            ``{split: {"boxes": [...], "images": [...]}}`` with one value per class.
        class_names: Class names in label order.
        out_path: Where to write the PNG.
        title: Figure title.

    Returns:
        The path written, or ``None`` when there is nothing to draw.
    """
    if not counts or not class_names:
        return None
    apply_style()
    splits = list(counts)
    positions = np.arange(len(class_names))
    width = 0.8 / max(len(splits), 1)

    figure, axes = plt.subplots(figsize=(7.2, 3.2))
    for offset, split in enumerate(splits):
        values = counts[split]
        series = values["images"] if isinstance(values, dict) and "images" in values else values
        heights = [float(series[index]) if index < len(series) else 0.0 for index in range(len(class_names))]
        axes.bar(
            positions + offset * width,
            heights,
            width=width,
            label=str(split),
            color=COLOURS[offset % len(COLOURS)],
        )
    axes.set_xticks(positions + width * (len(splits) - 1) / 2)
    axes.set_xticklabels(list(class_names), rotation=40, ha="right")
    axes.set_ylabel("images")
    axes.set_title(title)
    axes.legend(title="split")
    figure.tight_layout()
    return save_figure(figure, out_path)


def plot_box_density(
    centres: np.ndarray | None,
    out_path: Path,
    bins: int = 24,
    title: str = "Where the annotated objects sit",
) -> Path | None:
    """Heatmap of box centres over the normalised image plane.

    Args:
        centres: ``(N, 2)`` array of normalised ``(x, y)`` box centres.
        out_path: Where to write the PNG.
        bins: Histogram resolution.
        title: Figure title.

    Returns:
        The path written, or ``None`` when there are no boxes.
    """
    if centres is None or len(centres) == 0:
        return None
    apply_style()
    values = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    histogram, x_edges, y_edges = np.histogram2d(
        values[:, 0], values[:, 1], bins=bins, range=[[0.0, 1.0], [0.0, 1.0]]
    )
    figure, axes = plt.subplots(figsize=(3.4, 3.0))
    image = axes.imshow(
        histogram.T,
        origin="upper",
        extent=[0.0, 1.0, 1.0, 0.0],
        cmap="magma",
        aspect="auto",
    )
    axes.set_xlabel("x / image width")
    axes.set_ylabel("y / image height")
    axes.set_title(title)
    axes.grid(False)
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="boxes")
    figure.tight_layout()
    return save_figure(figure, out_path)


def label_anchor(
    box: Sequence[float],
    width: int,
    height: int,
    text: str = "",
    font_size: float = 5.0,
) -> tuple[float, float, str, str]:
    """Where to put a box label so it stays inside the image.

    A label drawn above a box that sits against the top edge is clipped by the
    frame, which is exactly the case that matters on ExDark, where objects often
    fill the picture. The label therefore moves inside the box when there is no
    room above it, and slides left when it would run past the right edge.

    Args:
        box: ``(x1, y1, x2, y2)`` in pixels.
        width: Image width in pixels.
        height: Image height in pixels.
        text: The label, used to estimate its width.
        font_size: Font size in points, the same as the drawn label.

    Returns:
        ``(x, y, horizontal_alignment, vertical_alignment)`` in pixel coordinates.
    """
    x1, y1, x2, y2 = (float(value) for value in box)
    estimated_width = max(len(text), 1) * font_size * 0.62
    pad_x = max(width * 0.02, 6.0)
    pad_y = max(height * 0.02, 3.0)
    line_height = font_size * 1.6

    x = min(max(x1, 0.0), max(width - estimated_width, 0.0))
    if y1 - pad_y - line_height >= 0.0:
        return (x, y1 - pad_y, "left", "bottom")
    # No room above: put it just inside the top of the box.
    inside_y = min(max(y1 + pad_y, line_height), height)
    inside_x = min(max(x1 + pad_x, pad_x), max(width - estimated_width, pad_x))
    return (inside_x, inside_y, "left", "top")


def plot_detection_grid(
    scenes: Sequence[Mapping[str, Any]] | None,
    out_path: Path,
    panel_titles: Sequence[str] | None = None,
) -> Path | None:
    """The same scenes before and after preprocessing, both with boxes drawn.

    This is the figure a reader looks at to judge whether restoration helps, so it
    is built to be legible at column width: one row per scene, one column per
    panel, a thin box outline and a small label per detection.

    Args:
        scenes: One entry per scene: ``{"title": str, "panels": [{"image": array,
            "boxes": (N, 4) xyxy in pixels, "labels": [str, ...]}]}``. ``image`` is
            an RGB array.
        out_path: Where to write the PNG.
        panel_titles: Optional column titles such as ``("raw", "gamma(0.6)")``.

    Returns:
        The path written, or ``None`` when there are no scenes.
    """
    if not scenes:
        return None
    apply_style()
    rows = len(scenes)
    columns = max(len(scene["panels"]) for scene in scenes)
    figure, axes_grid = plt.subplots(
        rows, columns, figsize=(3.0 * columns, 2.3 * rows + 0.4), squeeze=False
    )
    for row, scene in enumerate(scenes):
        for column in range(columns):
            axes = axes_grid[row][column]
            panels = scene["panels"]
            if column >= len(panels):
                axes.axis("off")
                continue
            panel = panels[column]
            axes.imshow(panel["image"])
            axes.set_xticks([])
            axes.set_yticks([])
            axes.grid(False)
            height, width = np.asarray(panel["image"]).shape[:2]
            for index, box in enumerate(np.asarray(panel.get("boxes", [])).reshape(-1, 4)):
                axes.add_patch(
                    plt.Rectangle(
                        (box[0], box[1]),
                        box[2] - box[0],
                        box[3] - box[1],
                        fill=False,
                        edgecolor="#00e5ff",
                        linewidth=1.0,
                    )
                )
                labels = panel.get("labels") or []
                if index < len(labels):
                    text = str(labels[index])
                    x, y, horizontal, vertical = label_anchor(box, width, height, text)
                    axes.text(
                        x,
                        y,
                        text,
                        fontsize=5,
                        color="#00e5ff",
                        ha=horizontal,
                        va=vertical,
                    )
            if row == 0 and panel_titles and column < len(panel_titles):
                axes.set_title(panel_titles[column], fontsize=8)
            if column == 0:
                axes.set_ylabel(str(scene.get("title", "")), fontsize=6.5)
    figure.tight_layout()
    return save_figure(figure, out_path)


def plot_latency_benchmark(
    rows: Sequence[Mapping[str, Any]] | None,
    out_path: Path,
) -> Path | None:
    """Latency and throughput per model and device, as two small panels.

    Args:
        rows: Benchmark rows with ``model``, ``device``, ``status``, ``ms_mean``
            and ``fps``.
        out_path: Where to write the PNG.

    Returns:
        The path written, or ``None`` when there is nothing measured.
    """
    usable = [row for row in (rows or []) if row.get("status") == "ok"]
    if not usable:
        return None
    apply_style()
    models = list(dict.fromkeys(str(row["model"]) for row in usable))
    devices = list(dict.fromkeys(str(row["device"]) for row in usable))
    width = 0.8 / max(len(devices), 1)
    positions = np.arange(len(models))

    figure, (latency_axes, fps_axes) = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for offset, device in enumerate(devices):
        values, fps = [], []
        for model in models:
            found = next(
                (row for row in usable if str(row["model"]) == model and str(row["device"]) == device),
                None,
            )
            values.append(float(found["ms_mean"]) if found else np.nan)
            fps.append(float(found["fps"]) if found else np.nan)
        colour = COLOURS[offset % len(COLOURS)]
        bars = latency_axes.bar(positions + offset * width, values, width=width, label=device, color=colour)
        fps_axes.bar(positions + offset * width, fps, width=width, label=device, color=colour)
        for bar, value in zip(bars, values):
            if value == value:
                latency_axes.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    f"{value:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                )
    for axes, label in ((latency_axes, "ms per image (batch 1)"), (fps_axes, "images per second")):
        axes.set_xticks(positions + width * (len(devices) - 1) / 2)
        axes.set_xticklabels(models)
        axes.set_ylabel(label)
        # Headroom above the tallest bar, so the value labels never collide with the
        # legend, whatever the numbers are.
        top = float(np.nanmax(axes.get_ylim()))
        axes.set_ylim(0, top * 1.12 if top > 0 else 1.0)
    latency_axes.set_title("Latency")
    fps_axes.set_title("Throughput")
    # One legend for both panels, above them: inside the axes it sits on the bars.
    handles, labels = latency_axes.get_legend_handles_labels()
    if handles:
        figure.legend(
            handles,
            labels,
            title="device",
            loc="upper center",
            ncol=len(devices),
            fontsize=7,
            title_fontsize=7,
            frameon=False,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.9))
    else:
        figure.tight_layout()
    return save_figure(figure, out_path)


#: Loss terms the restoration trainer records next to the total, with the label
#: used in the legend. A family only draws the terms it has.
RESTORATION_TERMS: tuple[tuple[str, str], ...] = (
    ("train_l1", "L1"),
    ("train_ssim", "1 - SSIM"),
    ("train_kl", "KL"),
    ("train_perceptual", "perceptual"),
    ("train_adversarial", "adversarial"),
)


def plot_restoration_training_history(
    history: Mapping[str, Sequence[float]] | None,
    out_path: Path,
) -> Path | None:
    """Training loss and validation PSNR/SSIM/LPIPS against one epoch axis.

    Four panels, one quantity each, because the numbers do not share a scale: a
    loss near 0.1, a PSNR in tens of dB, an SSIM in 0..1 and an LPIPS distance in
    0..1 would flatten each other on a single axis. Every axis says which split
    it comes from.

    The validation PSNR panel also draws the dark frame's own PSNR against the
    reference, which is the number a restorer has to beat: a curve that never
    crosses it has learned nothing worth reporting.

    Args:
        history: ``{"epoch": [...], "train_loss": [...], "val_psnr": [...],
            "val_ssim": [...], "val_lpips": [...]}``, optionally with the
            per-term losses listed in :data:`RESTORATION_TERMS` and with
            ``val_psnr_input`` for the unprocessed baseline. A list of epoch
            dictionaries is accepted too.
        out_path: Where to write the PNG.

    Returns:
        The path written, or ``None`` when there was no history to plot.
    """
    if isinstance(history, list):
        history = _rows_to_columns(history)
    if not history or not history.get("epoch"):
        return None

    epochs = list(history["epoch"])
    present = [key for key, _ in RESTORATION_TERMS if key in history and len(history[key]) == len(epochs)]
    has_lpips = "val_lpips" in history and any(
        value == value for value in history["val_lpips"]
    )
    panels_needed = 3 + (1 if has_lpips else 0)

    apply_style()
    figure, axes = plt.subplots(1, panels_needed, figsize=(3.4 * panels_needed, 3.0), squeeze=False)
    axes = axes[0]

    loss_axes = axes[0]
    if "train_loss" in history:
        loss_axes.plot(epochs, list(history["train_loss"]), color=COLOURS[0], label="total")
    for position, key in enumerate(present):
        label = dict(RESTORATION_TERMS)[key]
        loss_axes.plot(
            epochs,
            [float(value) for value in history[key]],
            color=COLOURS[(position + 1) % len(COLOURS)],
            linewidth=0.9,
            label=label,
        )
    loss_axes.set_xlabel("epoch")
    loss_axes.set_ylabel("loss on the training split")
    loss_axes.set_title("Training loss")
    if "train_loss" in history or present:
        loss_axes.legend(loc="upper right")

    psnr_axes = axes[1]
    psnr_axes.plot(
        epochs, list(history["val_psnr"]), marker="o", color=COLOURS[0], label="restored (reported weights)"
    )
    if "val_psnr_raw" in history:
        psnr_axes.plot(
            epochs,
            list(history["val_psnr_raw"]),
            linewidth=0.9,
            color=COLOURS[2],
            label="restored (weights before averaging)",
        )
    if "val_psnr_input" in history:
        psnr_axes.plot(
            epochs,
            list(history["val_psnr_input"]),
            linestyle="--",
            color=COLOURS[4],
            label="dark frame, no restoration",
        )
    psnr_axes.set_xlabel("epoch")
    psnr_axes.set_ylabel("PSNR on the validation split (dB)")
    psnr_axes.set_title("PSNR, higher is better")
    psnr_axes.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.9)

    ssim_axes = axes[2]
    if "val_ssim" in history:
        ssim_axes.plot(
            epochs, list(history["val_ssim"]), marker="o", color=COLOURS[0], label="restored (reported weights)"
        )
        if "val_ssim_raw" in history:
            ssim_axes.plot(
                epochs,
                list(history["val_ssim_raw"]),
                linewidth=0.9,
                color=COLOURS[2],
                label="restored (weights before averaging)",
            )
        if "val_ssim_input" in history:
            ssim_axes.plot(
                epochs,
                list(history["val_ssim_input"]),
                linestyle="--",
                color=COLOURS[4],
                label="dark frame, no restoration",
            )
        ssim_axes.set_ylim(0, 1.02)
        ssim_axes.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.9)
    ssim_axes.set_xlabel("epoch")
    ssim_axes.set_ylabel("SSIM on the validation split")
    ssim_axes.set_title("SSIM, higher is better")

    if has_lpips:
        lpips_axes = axes[3]
        values = [float(value) if value == value else np.nan for value in history["val_lpips"]]
        lpips_axes.plot(epochs, values, marker="o", color=COLOURS[3], label="restored")
        if "val_lpips_input" in history:
            lpips_axes.plot(
                epochs,
                [float(value) if value == value else np.nan for value in history["val_lpips_input"]],
                linestyle="--",
                color=COLOURS[4],
                label="dark frame, no restoration",
            )
            lpips_axes.legend(loc="upper right", fontsize=7, frameon=True, framealpha=0.9)
        lpips_axes.set_xlabel("epoch")
        lpips_axes.set_ylabel("LPIPS on the validation split")
        lpips_axes.set_title("LPIPS, lower is better")

    figure.tight_layout()
    return save_figure(figure, out_path)


def _rows_to_columns(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    """Turn a list of per-epoch dictionaries into one list per key."""
    columns: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.items():
            columns.setdefault(key, []).append(value)
    return columns


def plot_detector_training_history(
    history: Mapping[str, Sequence[float]],
    out_path: Path,
    *,
    title: str | None = None,
    metric_keys: Mapping[str, str] | None = None,
) -> Path | None:
    """Train-versus-validation curves for one trained detector, from its own history.

    Why this exists beside the trainer's own ``results.png``: that figure lays the ten
    per-epoch series out in the order the trainer writes them, which puts
    ``metrics/precision(B)`` and ``metrics/recall(B)`` - validation numbers - in the same row
    as the training losses. Read quickly, that row looks like four training curves. This
    figure draws the comparison the thesis actually asks about, and it names the asymmetry
    instead of leaving it to the caption:

    * every loss term the trainer reported gets one panel with the training and the
      validation series on the same axes, so the gap between them is a distance on one scale;
    * the total the overfitting guard reads gets a panel of its own;
    * precision, recall, mAP@0.5 and mAP@0.5:0.95 get validation-only panels, titled as such,
      because the trainer never scores the training split. There is no training counterpart
      to draw, and drawing one would mean inventing it. Detection has no accuracy metric
      either, so no accuracy panel exists at all.

    Args:
        history: One list per key, as ``src.stage6.history_columns`` returns it, holding the
            trainer's own column names (``train/box_loss``, ``val/box_loss``, ...) plus the
            derived ``train_loss``/``val_loss`` sums and the copied metrics.
        out_path: Where to write the PNG.
        title: Figure suptitle; the arm and detector by default.
        metric_keys: Metric name -> history key. Defaults to the four this project reports.

    Returns:
        The path written, or ``None`` when the history holds no epoch.
    """
    epochs = list(history.get("epoch") or [])
    if not epochs:
        return None
    metrics = dict(metric_keys or {
        "precision": "precision",
        "recall": "recall",
        "mAP@0.5": "map50",
        "mAP@0.5:0.95": "map50_95",
    })
    stems: list[str] = []
    for key in history:
        if key.startswith("train/") and key.endswith("_loss"):
            stem = key[len("train/") : -len("_loss")]
            if stem not in stems:
                stems.append(stem)

    panels: list[tuple[str, list[tuple[str, Sequence[float]]]]] = []
    for stem in stems:
        series: list[tuple[str, Sequence[float]]] = [(f"train {stem}", list(history.get(f"train/{stem}_loss") or []))]
        validation = history.get(f"val/{stem}_loss")
        if validation is not None and len(validation):
            series.append(("validation", list(validation)))
        label = f"{stem} loss" if validation is not None else f"{stem} loss (train only)"
        panels.append((label, series))
    if history.get("train_loss") and history.get("val_loss"):
        panels.append(
            (
                "total loss (sum of the terms)",
                [("train", list(history["train_loss"])), ("validation", list(history["val_loss"]))],
            )
        )
    for label, key in metrics.items():
        values = history.get(key)
        if values is None or not len(values):
            continue
        panels.append((f"{label} (validation only)", [("validation", list(values))]))

    if not panels:
        return None
    columns = min(len(panels), 4)
    rows = int(np.ceil(len(panels) / columns))
    apply_style()
    figure, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 2.4 * rows), squeeze=False)
    for position, (label, series) in enumerate(panels):
        axis = axes[position // columns][position % columns]
        for offset, (name, values) in enumerate(series):
            axis.plot(
                epochs[: len(values)],
                values,
                label=name,
                color=COLOURS[offset % len(COLOURS)],
                # A run short enough to be one or two epochs has no line to draw, and a
                # curve nobody can see is worse than a dot.
                marker="o" if len(values) < 3 else None,
            )
        axis.set_title(label)
        axis.set_xlabel("epoch")
        if len(series) > 1:
            axis.legend()
    for position in range(len(panels), rows * columns):
        axes[position // columns][position % columns].axis("off")
    figure.suptitle(
        (title or "detector training history")
        + "\nlosses: training versus validation; precision, recall and mAP: validation only",
        fontsize=10,
    )
    figure.tight_layout()
    return save_figure(figure, out_path)


def plot_restoration_samples(
    samples: Sequence[Mapping[str, Any]] | None,
    out_path: Path,
    title: str | None = None,
) -> Path | None:
    """A grid of low-light / restored / reference frames, one row per sample.

    This is the figure that shows whether a number is telling the truth: a model
    can win on PSNR by producing a smooth grey frame, and the grid is where that
    is visible.

    Args:
        samples: One mapping per row, with ``low``, ``restored`` and ``high``
            tensors of shape ``(3, H, W)`` in ``[0, 1]``, and an optional
            ``label``. Tensors may be on any device; they are moved to the CPU.
        out_path: Where to write the PNG.
        title: Optional figure title.

    Returns:
        The path written, or ``None`` when there was nothing to draw.
    """
    rows = [row for row in (samples or []) if "restored" in row and "low" in row]
    if not rows:
        return None

    apply_style()
    figure, axes = plt.subplots(
        len(rows), 3, figsize=(6.6, 2.1 * len(rows)), squeeze=False
    )
    columns = (("low", "low-light input"), ("restored", "restored"), ("high", "reference"))
    for row_index, row in enumerate(rows):
        for column_index, (key, label) in enumerate(columns):
            axis = axes[row_index][column_index]
            tensor = row.get(key)
            if tensor is None:
                axis.text(0.5, 0.5, "no reference", ha="center", va="center", fontsize=7)
                axis.set_xticks([])
                axis.set_yticks([])
                continue
            image = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(label)
            if column_index == 0 and row.get("label"):
                axis.set_ylabel(str(row["label"]), fontsize=7)
    if title:
        figure.suptitle(title, fontsize=9)
    figure.tight_layout()
    return save_figure(figure, out_path)
