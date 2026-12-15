#!/usr/bin/env python
"""The figure the paper needs: the same scene raw, restored, and with boxes.

One row per scene, one column per frame the detector saw. The first two columns are
the baseline's: the raw frame, then the raw frame with the detector's boxes on it.
Every column after that is one trained restorer: the same scene restored, with the
boxes the same detector drew on the restored frame. Reading across a row is reading
the paper's claim: does the box appear, does the class come out right, does a
missed object get found.

The scenes are the same deterministic sample the Stage 1 grid draws
(``figures.detection_grid_*``), so this figure sits beside that one.

Examples
--------
    python scripts/make_stage3_grid.py --checkpoints outputs/runs/20261212-214356_stage2-ae
    python scripts/make_stage3_grid.py --scenes 3 --checkpoint best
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
from src.runtime import resolve_device, seed_everything  # noqa: E402
from src.stage3 import (  # noqa: E402
    RestorerTransform,
    discover_restoration_runs,
    load_restoration,
    row_label,
)

COCO_INDEX = {value: name for name, value in EXDARK_TO_COCO_ID.items()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage3.yaml"))
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help="Stage 2 run directories to draw (default: every finished run under outputs/runs)",
    )
    parser.add_argument(
        "--checkpoint",
        choices=("last", "best"),
        default=None,
        help="which checkpoint of each run to draw (default: stage3.checkpoint)",
    )
    parser.add_argument("--scenes", type=int, default=None, help="number of scenes to draw")
    parser.add_argument("--device", default=None, help="cuda, cuda:0 or cpu")
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help=(
            "read a Stage 2 checkpoint with weights_only=False. Only for this project's own "
            "checkpoints written before the RNG state was stored in plain form (before "
            "2026-12-15): a checkpoint is a pickle, so this runs whatever the file contains"
        ),
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="boxes below this confidence are not drawn (default: figures.detection_grid_confidence)",
    )
    return parser.parse_args(argv)


def _predictions(model, frame, cfg, device: str, confidence: float) -> dict:
    """The detector's ExDark-space boxes on one frame, ready for the grid."""
    prediction = model.predict(
        source=[frame],
        imgsz=cfg.baseline.imgsz,
        conf=confidence,
        iou=cfg.baseline.iou,
        device=device,
        max_det=int(getattr(cfg.baseline, "max_det", 1000)),
        verbose=False,
    )[0]
    boxes = prediction.boxes
    if boxes is None or len(boxes) == 0:
        return {"boxes": np.zeros((0, 4)), "labels": []}
    coordinates = boxes.xyxy.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    scores = boxes.conf.detach().cpu().numpy()
    keep = np.asarray([cls in COCO_INDEX for cls in classes], dtype=bool)
    return {
        "boxes": coordinates[keep],
        "labels": [
            f"{COCO_INDEX[cls]} {score:.2f}"
            for cls, score in zip(classes[keep], scores[keep])
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """Draw the grid and return a process exit code."""
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "stage3-grid")
    logger = context.logger
    device = str(resolve_device(args.device or cfg.device, logger))
    seed_everything(cfg.seed)
    which = args.checkpoint or cfg.stage3.checkpoint
    confidence = float(args.confidence or cfg.figures.detection_grid_confidence)

    images_root = cfg.paths.exdark_coco / "images" / cfg.baseline.split
    if not images_root.is_dir():
        logger.error(
            "no images in %s; run scripts/convert_labels.py first", images_root
        )
        finish_run(context, {"error": "no images"}, ok=False)
        return 2
    pool = sorted(path for path in images_root.iterdir() if path.is_file())
    scenes_wanted = max(int(args.scenes or cfg.figures.detection_grid_scenes), 1)
    rng = np.random.default_rng(int(cfg.figures.detection_grid_seed))
    chosen = [
        pool[index]
        for index in rng.choice(len(pool), size=min(scenes_wanted, len(pool)), replace=False)
    ]

    runs = args.checkpoints or discover_restoration_runs(cfg.outputs.runs_root)
    if not runs:
        logger.error(
            "no Stage 2 run directories found under %s; the grid needs at least one "
            "trained checkpoint to restore with",
            cfg.outputs.runs_root,
        )
        finish_run(context, {"error": "no checkpoints"}, ok=False)
        return 2
    # One column per family and seed, not one per run directory: a run that was
    # resumed leaves two directories describing the same seed, and the most trained
    # checkpoint is the one that stands for it.
    by_seed: dict[tuple[str, int], tuple[object, object]] = {}
    for run_dir in runs:
        try:
            model, info = load_restoration(
                run_dir, which, device, logger, trusted=args.trust_checkpoint
            )
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("skipping %s: %s", run_dir, exc)
            continue
        key = (info.family, info.seed)
        previous = by_seed.get(key)
        if previous is not None and previous[0].epoch >= info.epoch:
            logger.info(
                "skipping %s: %s seed %d already drawn from an epoch-%d checkpoint",
                run_dir,
                info.family,
                info.seed,
                previous[0].epoch,
            )
            continue
        by_seed[key] = (info, model)
    restorers = [by_seed[key] for key in sorted(by_seed)]
    if not restorers:
        logger.error("none of the requested runs had a %s checkpoint", which)
        finish_run(context, {"error": "no checkpoints"}, ok=False)
        return 2

    # The grid draws one detector's boxes; that is the primary one, the same detector
    # the headline row is measured with, and its name goes into the run's metadata so
    # the figure is never ambiguous about which model drew the boxes.
    spec = cfg.baseline.models[0]
    logger.info("drawing the boxes with %s, the primary detector", spec.name)
    detector = _load_model(spec.weights)
    check_coco_names(detector.names)

    scenes = []
    for image_path in chosen:
        raw = _read_image(image_path)
        raw_rgb = raw[:, :, ::-1]
        panels = [
            {"image": raw_rgb, "boxes": np.zeros((0, 4)), "labels": []},
            {"image": raw_rgb, **_predictions(detector, raw, cfg, device, confidence)},
        ]
        for info, model in restorers:
            restored = RestorerTransform(
                model,
                device,
                amp=bool(cfg.stage3.amp),
                max_pixels=int(cfg.stage3.max_restore_pixels),
            )(raw)
            panels.append(
                {
                    "image": restored[:, :, ::-1],
                    **_predictions(detector, restored, cfg, device, confidence),
                }
            )
        scenes.append({"title": image_path.stem, "panels": panels})
        logger.info(
            "scene %s: %s",
            image_path.stem,
            ", ".join(f"{len(panel['labels'])} boxes" for panel in panels),
        )

    titles = ["raw", "raw + detections"] + [
        f"{row_label(info.family, info.seed)} + detections" for info, _ in restorers
    ]
    figure = plot_detection_grid(
        scenes, context.run_dir / "figures" / "fig_stage3_grid.png", panel_titles=titles
    )
    if figure is None:
        logger.error("the grid could not be drawn")
        finish_run(context, {"error": "no figure"}, ok=False)
        return 2
    finish_run(
        context,
        {
            "scenes": len(scenes),
            "panels": len(titles),
            "detector": spec.name,
            "restorers": [info.label for info, _ in restorers],
            "device": device,
            "figure": str(figure),
        },
    )
    logger.info("grid written to %s", figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
