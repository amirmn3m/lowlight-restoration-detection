#!/usr/bin/env python
"""Draw the same scenes before and after preprocessing, both with boxes.

This is the figure that shows what restoration does to a detector's view of a
scene: one row per scene, one column per preprocessing variant, the detector's own
boxes drawn on each panel.

Examples:
    python scripts/make_detection_grid.py
    python scripts/make_detection_grid.py --override figures.detection_grid_scenes=6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.constants import EXDARK_TO_COCO_ID, check_coco_names  # noqa: E402
from src.evaluate import _load_model, _read_image  # noqa: E402
from src.plots import plot_detection_grid  # noqa: E402
from src.preprocess import apply_preprocessing, describe, validate_specs  # noqa: E402
from src.runtime import resolve_device  # noqa: E402

COCO_INDEX = {value: name for name, value in EXDARK_TO_COCO_ID.items()}


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--scenes", type=int, default=None, help="number of scenes to draw")
    return parser.parse_args()


def main() -> int:
    """Build the detection grid and return a process exit code."""
    args = parse_args()
    cfg = read_config(args)
    context = start_run(cfg, "detection_grid")
    logger = context.logger
    validate_specs(cfg.evaluation.preprocessing)
    # Same rule as every other stage: cuda by default, a clear error without a
    # GPU, and --device cpu as the explicit override.
    device = str(resolve_device(cfg.device, logger))

    images_root = cfg.paths.exdark_coco / "images" / cfg.baseline.split
    pool = sorted(path for path in images_root.iterdir() if path.is_file())
    if not pool:
        logger.error("no images in %s; run scripts/convert_labels.py first", images_root)
        finish_run(context, {"ok": False}, ok=False)
        return 2
    scenes_wanted = max(int(args.scenes or cfg.figures.detection_grid_scenes), 1)
    rng = np.random.default_rng(int(cfg.figures.detection_grid_seed))
    chosen = [pool[index] for index in rng.choice(len(pool), size=min(scenes_wanted, len(pool)), replace=False)]

    spec = cfg.baseline.models[0]
    model = _load_model(spec.weights)
    check_coco_names(model.names)
    variants = [cfg.evaluation.preprocessing[0]] + [
        variant for variant in cfg.evaluation.preprocessing[1:]
    ]

    scenes = []
    for image_path in chosen:
        raw = _read_image(image_path)
        panels = []
        for variant in variants:
            prepared = apply_preprocessing(raw, variant)
            prediction = model.predict(
                source=[prepared],
                imgsz=cfg.baseline.imgsz,
                conf=float(cfg.figures.detection_grid_confidence),
                iou=cfg.baseline.iou,
                device=device,
                verbose=False,
            )[0]
            boxes = prediction.boxes.xyxy.detach().cpu().numpy() if prediction.boxes is not None else np.zeros((0, 4))
            classes = (
                prediction.boxes.cls.detach().cpu().numpy().astype(int)
                if prediction.boxes is not None
                else np.zeros(0, dtype=int)
            )
            keep = np.asarray([cls in COCO_INDEX for cls in classes], dtype=bool)
            panels.append(
                {
                    "image": prepared[:, :, ::-1],
                    "boxes": boxes[keep],
                    "labels": [COCO_INDEX[cls] for cls in classes[keep]],
                }
            )
        scenes.append({"title": image_path.stem, "panels": panels})
        logger.info("scene %s drawn with %d panels", image_path.stem, len(panels))

    figure = plot_detection_grid(
        scenes,
        context.run_dir / "figures" / "fig_detection_grid.png",
        panel_titles=[describe(variant) for variant in variants],
    )
    if figure is None:
        logger.error("the grid could not be drawn")
        finish_run(context, {"ok": False}, ok=False)
        return 2
    finish_run(
        context,
        {"scenes": len(scenes), "panels": len(variants), "device": device, "figure": str(figure)},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
