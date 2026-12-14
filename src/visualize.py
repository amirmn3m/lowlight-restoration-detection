"""Image inspection and drawing helpers.

Used by three places that must agree with each other: the visual samples written
during label conversion, the data card, and the Streamlit app. Keeping the
drawing code here means the boxes a student checks by eye are drawn exactly the
way the app draws them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = [
    "PALETTE",
    "draw_yolo_boxes",
    "luminance_stats",
    "read_yolo_label",
    "yolo_to_pixels",
]

#: One colour per ExDark class, chosen to stay distinguishable on dark images.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 82, 82),
    (255, 152, 0),
    (255, 235, 59),
    (139, 195, 74),
    (0, 200, 83),
    (0, 188, 212),
    (33, 150, 243),
    (92, 107, 192),
    (156, 39, 176),
    (233, 30, 99),
    (121, 85, 72),
    (189, 189, 189),
)


def luminance_stats(image: Image.Image) -> dict[str, float]:
    """Describe the brightness of an image.

    The luminance is the ITU-R 601 luma of the RGB image (PIL mode ``L``),
    scaled to 0..1. ``dark_fraction`` is the share of pixels below 0.10, which
    is a blunt but honest measure of how much of the frame carries almost no
    signal.

    Args:
        image: Any PIL image.

    Returns:
        A dictionary with ``mean``, ``median``, ``p05``, ``p95`` and
        ``dark_fraction``.
    """
    luma = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    flat = luma.reshape(-1)
    return {
        "mean": float(flat.mean()),
        "median": float(np.median(flat)),
        "p05": float(np.percentile(flat, 5)),
        "p95": float(np.percentile(flat, 95)),
        "dark_fraction": float((flat < 0.10).mean()),
    }


def read_yolo_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read a YOLO label file.

    Args:
        path: Label file, one ``class cx cy w h`` per line, normalised.

    Returns:
        A list of ``(class_id, cx, cy, w, h)`` tuples. An empty file is valid and
        returns an empty list (the image has no annotated object).
    """
    boxes: list[tuple[int, float, float, float, float]] = []
    if not path.is_file():
        return boxes
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 fields, got {len(parts)}")
        class_id = int(parts[0])
        cx, cy, w, h = (float(value) for value in parts[1:])
        boxes.append((class_id, cx, cy, w, h))
    return boxes


def yolo_to_pixels(
    boxes: Iterable[tuple[int, float, float, float, float]],
    width: int,
    height: int,
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Convert normalised YOLO boxes to pixel ``(x1, y1, x2, y2)`` corners."""
    result: list[tuple[int, tuple[float, float, float, float]]] = []
    for class_id, cx, cy, w, h in boxes:
        x1 = (cx - w / 2.0) * width
        y1 = (cy - h / 2.0) * height
        x2 = (cx + w / 2.0) * width
        y2 = (cy + h / 2.0) * height
        result.append((class_id, (x1, y1, x2, y2)))
    return result


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10.1
        return ImageFont.load_default()


def draw_yolo_boxes(
    image: Image.Image,
    boxes: Sequence[tuple[int, tuple[float, float, float, float]]],
    class_names: Sequence[str],
    *,
    line_width: int | None = None,
    font_size: int = 16,
    draw_labels: bool = True,
) -> Image.Image:
    """Return a copy of ``image`` with boxes and class names drawn on it.

    Args:
        image: Source image.
        boxes: ``(class_id, (x1, y1, x2, y2))`` in pixels.
        class_names: Class names indexed by class id.
        line_width: Box outline width; scaled to the image size by default.
        font_size: Label font size in points.
        draw_labels: Set to ``False`` for a bare box overlay.

    Returns:
        A new RGB image.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width = line_width or max(2, round(min(canvas.size) / 200))
    font = _load_font(font_size)

    for class_id, (x1, y1, x2, y2) in boxes:
        colour = PALETTE[class_id % len(PALETTE)]
        draw.rectangle((x1, y1, x2, y2), outline=colour, width=width)
        if not draw_labels:
            continue
        name = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
        text_box = draw.textbbox((0, 0), name, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        # Keep the label inside the image, above the box when there is room.
        label_y = y1 - text_height - 6
        if label_y < 0:
            label_y = y1 + 2
        label_x = min(max(x1, 0), max(canvas.size[0] - text_width - 6, 0))
        draw.rectangle(
            (label_x, label_y, label_x + text_width + 6, label_y + text_height + 6),
            fill=colour,
        )
        draw.text((label_x + 3, label_y + 2), name, fill=(0, 0, 0), font=font)

    return canvas
