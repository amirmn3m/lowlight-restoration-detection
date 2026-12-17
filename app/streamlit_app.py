"""Streamlit dataset browser and statistics dashboard.

Three pages:

* **Dataset browser** - one image at a time with its boxes drawn on top and its
  brightness measured, for ExDark or for a LOL pair (dark and bright side by
  side). This is how label quality and image darkness get checked by eye.
* **Compare arms** - one ExDark frame, restored by the newest AE, VAE and GAN
  checkpoint, with the detector's boxes drawn on the raw frame and on each
  restored frame, side by side in one row. Inspection only: it runs the models
  on a single saved frame and writes nothing.
* **Upload a picture** - the same comparison for any picture from the laptop,
  including one that is not ExDark, for a live demo.
* **Stats** - the data card written by ``scripts/make_data_card.py`` and the
  baseline results of the latest run, as tables and charts.

Run it from the project root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.config import Config, ConfigError, load_config  # noqa: E402
from src.constants import (  # noqa: E402
    EXDARK_CLASSES,
    EXDARK_TO_COCO_ID,
    FAMILIES,
    IMAGE_EXTENSIONS,
    IGNORED_FILENAMES,
)
from src.evaluate import _load_model, unify_frame  # noqa: E402
from src.image_metrics import psnr as image_psnr  # noqa: E402
from src.metrics import ImageRecord, match_predictions  # noqa: E402
from src.stage3 import (  # noqa: E402
    RestorerTransform,
    load_per_image_index,
    load_restoration,
    newest_stage3_run,
    per_image_row_label,
    read_cached_records,
    recorded_cache,
)
from src.visualize import (  # noqa: E402
    PALETTE,
    _load_font,
    draw_yolo_boxes,
    luminance_stats,
    read_yolo_label,
    yolo_to_pixels,
)

st.set_page_config(page_title="Low-light datasets", page_icon=None, layout="wide")


@st.cache_data(show_spinner=False)
def load_configuration(config_path: str, data_root: str) -> Config:
    """Load the project configuration once per session."""
    overrides = [f"paths.data_root={data_root}"] if data_root else []
    return load_config(config_path, overrides)


def list_images(directory: Path) -> list[Path]:
    """Image files in ``directory``, sorted, ignoring OS clutter."""
    if not directory.is_dir():
        return []
    return [
        path
        for path in sorted(directory.iterdir())
        if path.is_file()
        and path.name not in IGNORED_FILENAMES
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def brightness_block(image: Image.Image, caption: str) -> None:
    """Show the brightness numbers and a luminance histogram for one image."""
    stats = luminance_stats(image)
    columns = st.columns(4)
    columns[0].metric("Mean luminance", f"{stats['mean']:.3f}")
    columns[1].metric("Median", f"{stats['median']:.3f}")
    columns[2].metric("5th percentile", f"{stats['p05']:.3f}")
    columns[3].metric("Pixels below 0.10", f"{stats['dark_fraction'] * 100:.1f}%")

    luma = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    counts, edges = np.histogram(luma, bins=40, range=(0.0, 1.0))
    histogram = pd.DataFrame(
        {"luminance": (edges[:-1] + edges[1:]) / 2, "pixels": counts}
    ).set_index("luminance")
    st.caption(caption)
    st.bar_chart(histogram, height=220)


def page_browser(cfg: Config) -> None:
    """One image with its boxes, or one LOL pair."""
    st.header("Dataset browser")
    dataset = st.radio("Dataset", ("ExDark (converted labels)", "LOL (pairs)"), horizontal=True)

    if dataset.startswith("ExDark"):
        split = st.selectbox("Split", ("test", "train", "val"), index=0)
        images_dir = cfg.paths.exdark_yolo / "images" / split
        labels_dir = cfg.paths.exdark_yolo / "labels" / split
        files = list_images(images_dir)
        if not files:
            st.error(
                f"No images in {images_dir}. Run:\n\n"
                "```\npython scripts/download_data.py\npython scripts/convert_labels.py\n```"
            )
            return

        query = st.text_input("Filter by file name", value="")
        matches = [path for path in files if query.lower() in path.name.lower()]
        if not matches:
            st.warning(f"No file name contains {query!r}.")
            return
        st.caption(f"{len(matches)} of {len(files)} images")
        chosen_name = st.selectbox("Image", [path.name for path in matches])
        chosen = next(path for path in matches if path.name == chosen_name)

        boxes = read_yolo_label(labels_dir / f"{chosen.stem}.txt")
        with Image.open(chosen) as image:
            picture = image.convert("RGB")
            if st.checkbox("Draw boxes", value=True):
                picture = draw_yolo_boxes(
                    picture,
                    yolo_to_pixels(boxes, image.width, image.height),
                    cfg.data.classes,
                )
            st.image(picture, caption=f"{chosen.name} - {image.width}x{image.height}", width="stretch")
            brightness_block(image, "Luminance distribution of the raw image")

        if boxes:
            counts = pd.Series([cfg.data.classes[box[0]] for box in boxes]).value_counts()
            st.write("Objects in this image")
            st.dataframe(counts.rename_axis("class").reset_index(name="count"), hide_index=True, width="stretch")
        else:
            st.info("This image has no annotated object; it is a background image.")
        return

    split = st.selectbox("Split", ("our485", "eval15"), index=0)
    low_dir = cfg.paths.lol_root / split / "low"
    high_dir = cfg.paths.lol_root / split / "high"
    files = list_images(low_dir)
    if not files:
        st.error(
            f"No LOL images in {low_dir}. Run:\n\n```\npython scripts/download_data.py --dataset lol\n```"
        )
        return

    query = st.text_input("Filter by file name", value="")
    matches = [path for path in files if query.lower() in path.name.lower()] or files
    chosen_name = st.selectbox("Pair", [path.name for path in matches])
    low_path = next(path for path in matches if path.name == chosen_name)
    high_path = high_dir / low_path.name

    left, right = st.columns(2)
    with Image.open(low_path) as low_image, Image.open(high_path) as high_image:
        left.image(low_image, caption=f"dark frame - {low_path.name}", width="stretch")
        right.image(high_image, caption="bright reference", width="stretch")

        low = np.asarray(low_image.convert("RGB"), dtype=np.float32) / 255.0
        high = np.asarray(high_image.convert("RGB"), dtype=np.float32) / 255.0
        # The project's own PSNR, not a second copy of the formula: the app and the thesis
        # tables have to be one number, and a local mean-of-squares is the copy that drifts.
        psnr = float(image_psnr(as_batch(low), as_batch(high))[0])

        left_brightness = luminance_stats(low_image)
        right_brightness = luminance_stats(high_image)
        st.metric("PSNR between the dark frame and its reference", f"{psnr:.2f} dB")
        table = pd.DataFrame(
            {
                "dark frame": [left_brightness["mean"], left_brightness["dark_fraction"]],
                "bright reference": [right_brightness["mean"], right_brightness["dark_fraction"]],
            },
            index=["mean luminance", "pixels below 0.10 (fraction)"],
        )
        st.dataframe(table.style.format("{:.3f}"), width="stretch")


def is_baseline_results(run_dir: Path) -> bool:
    """Whether a run directory holds a Stage 1 baseline table.

    Stage 3 writes its detection rows as ``results.csv`` too, with ``ap50`` columns, so
    the file name alone would offer a detection table to a picker that charts ``map50``
    and stop the page on a KeyError.
    """
    try:
        columns = pd.read_csv(run_dir / "results.csv", nrows=0).columns
    except (OSError, pd.errors.ParserError):
        return False
    return {"map50", "map50_95"} <= set(columns)


def as_batch(frame: np.ndarray) -> torch.Tensor:
    """One HWC frame as the ``(1, C, H, W)`` tensor ``src.image_metrics`` takes."""
    return torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1)))[None]


def find_runs(cfg: Config, marker: str) -> list[Path]:
    """Run directories that contain ``marker``, newest first."""
    runs_root = cfg.outputs.runs_root
    if not runs_root.is_dir():
        return []
    return sorted(
        (path for path in runs_root.iterdir() if (path / marker).is_file()),
        reverse=True,
    )


def page_stats(cfg: Config) -> None:
    """Data card tables and figures, plus the latest baseline results."""
    st.header("Statistics")

    card_runs = find_runs(cfg, "exdark/data_card_per_class.csv")
    if not card_runs:
        st.info(
            "No data card found yet. Generate one with:\n\n"
            "```\npython scripts/make_data_card.py\n```"
        )
    else:
        run = st.selectbox("Data card run", [path.name for path in card_runs])
        run_dir = next(path for path in card_runs if path.name == run)
        card_dir = run_dir / "exdark"

        per_class = pd.read_csv(card_dir / "data_card_per_class.csv")
        st.subheader("Boxes and images per class")
        pivot = per_class.pivot_table(index="class_name", columns="split", values="boxes", fill_value=0)
        st.dataframe(pivot, width="stretch")
        st.bar_chart(pivot, height=300)
        st.caption("The images behind those boxes, so a box count has its denominator")
        st.dataframe(
            per_class.pivot_table(index="class_name", columns="split", values="images", fill_value=0),
            width="stretch",
        )

        histogram = pd.read_csv(card_dir / "data_card_brightness_histogram.csv")
        st.subheader("Brightness distribution")
        wide = histogram.pivot_table(index="bin_center", columns="split", values="count", fill_value=0)
        st.bar_chart(wide, height=300)

        images = pd.read_csv(card_dir / "data_card_images.csv")
        st.subheader("Image sizes")
        st.scatter_chart(images, x="width", y="height", height=300)

        figures = sorted(card_dir.glob("fig_*.png"))
        if figures:
            st.subheader("Figures")
            for figure in figures:
                st.image(str(figure), caption=figure.name, width="stretch")

    baseline_runs = [run for run in find_runs(cfg, "results.csv") if is_baseline_results(run)]
    st.subheader("Baseline results")
    if not baseline_runs:
        st.info("No baseline results yet. Run:\n\n```\npython scripts/run_baseline.py\n```")
        return
    run = st.selectbox("Baseline run", [path.name for path in baseline_runs])
    run_dir = next(path for path in baseline_runs if path.name == run)
    results = pd.read_csv(run_dir / "results.csv")
    st.dataframe(results, hide_index=True, width="stretch")
    overall = results[results["class"] == "ALL"]
    if not overall.empty:
        st.bar_chart(overall.set_index("model")[["map50", "map50_95"]], height=300)



# --------------------------------------------------------------------------- #
# Compare arms: one frame through the detector, raw and restored
# --------------------------------------------------------------------------- #

#: The panels the comparison page draws, left to right. ``raw`` is the control the three
#: trained families are measured against, and it is first for that reason.
COMPARE_ARMS: tuple[str, ...] = ("raw",) + FAMILIES

#: ExDark class name -> the index ``draw_yolo_boxes`` labels with. The detector predicts
#: COCO ids, so a box is named through the same mapping the scoring code uses.
_NAME_TO_INDEX = {name: index for index, name in enumerate(EXDARK_CLASSES)}
_COCO_TO_NAME = {coco: name for name, coco in EXDARK_TO_COCO_ID.items()}



#: Text and line sizes for the projector. The app is shown to a room, so a box label has to
#: be readable from the back of it; the figures the runs write keep their own smaller sizes.
PROJECTOR_FONT = 26
PROJECTOR_LINE = 6


def draw_detections(
    image: Image.Image,
    boxes: Sequence[tuple[str, float, tuple[float, float, float, float]]],
    *,
    font_size: int = PROJECTOR_FONT,
    line_width: int = PROJECTOR_LINE,
) -> Image.Image:
    """Draw boxes with ``class confidence`` in a filled chip, sized for a projector.

    ``src.visualize.draw_yolo_boxes`` is what the run figures use and it labels a box with
    its class alone; a demo also needs the score, and it needs both legible from across a
    room. This is the app's own drawing so the figures the runs write are untouched.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _load_font(font_size)
    for index, (name, confidence, (x1, y1, x2, y2)) in enumerate(boxes):
        colour = PALETTE[index % len(PALETTE)]
        draw.rectangle((x1, y1, x2, y2), outline=colour, width=line_width)
        text = f"{name} {confidence:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        width, height = right - left, bottom - top
        # Keep the chip inside the frame: a box at the right edge otherwise draws its label
        # off the picture, which is exactly where a demo looks.
        label_x = max(min(x1, canvas.width - width - 14), 0)
        label_y = max(y1 - height - 6, 0)
        draw.rectangle((label_x, label_y, label_x + width + 8, label_y + height + 6), fill=colour)
        draw.text((label_x + 4, label_y + 3 - top), text, fill=(0, 0, 0), font=font)
    return canvas


def boxes_as_pairs(
    boxes: Sequence[tuple[str, float, tuple[float, float, float, float]]],
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """``(class id, box)`` pairs for :func:`draw_yolo_boxes`, which the browser page uses."""
    return [(_NAME_TO_INDEX[name], coordinates) for name, _score, coordinates in boxes]


def stage2_runs_by_family(cfg: Config) -> dict[str, Path]:
    """The newest Stage 2 run per restoration family, with a family left out when it has none.

    A Stage 2 run directory is named ``<stamp>_stage2-<family>`` and holds ``last.pt`` once it
    has finished an epoch, which is the checkpoint the paper's rows use. Newest first, so a
    family retrained after a fix is not shadowed by the run it replaced.
    """
    found: dict[str, Path] = {}
    for run in find_runs(cfg, "last.pt"):
        for family in FAMILIES:
            if family not in found and run.name.endswith(f"_stage2-{family}"):
                found[family] = run
    return found


def comparison_device() -> str:
    """Where the page runs the restorers and the detector: the GPU when the machine has one."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner=False)
def comparison_detector(weights: str) -> Any:
    """Load the detector once per session, through the pipeline's own loader.

    ``src.evaluate._load_model`` is the loader every measurement path uses: it resolves a
    pinned name to a file whose size and sha256 are the published ones and sets the safe-load
    flag. A second loader here would be a second set of weights behind the same name.
    """
    return _load_model(weights)


@st.cache_resource(show_spinner=False)
def comparison_restorer(run_dir: str, device: str) -> torch.nn.Module:
    """Rebuild one family's restorer from its own run directory, once per session."""
    model, _info = load_restoration(Path(run_dir), which="last", device=device)
    return model


def predicted_boxes(
    detector: Any,
    frame: np.ndarray,
    settings: tuple[int, float, float, int, float],
    device: str,
) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    """Detections on one prepared frame, named in ExDark's vocabulary.

    Only the twelve ExDark classes are kept: those are the classes the study scores, and a
    COCO class outside that set is a detection the protocol ignores rather than a result.
    ``score_floor`` is the confidence a box needs to be drawn and compared: the detector runs
    at the protocol's own floor (0.001, what mAP integrates) and a demo draws above it, or the
    picture is a wall of 0.00 boxes.
    """
    imgsz, conf, iou, max_det, score_floor = settings
    found = detector.predict(
        source=frame,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
        verbose=False,
    )
    boxes: list[tuple[str, float, tuple[float, float, float, float]]] = []
    if not found or found[0].boxes is None:
        return boxes
    raw = found[0].boxes
    for coordinates, class_id, confidence in zip(
        raw.xyxy.tolist(), raw.cls.tolist(), raw.conf.tolist()
    ):
        name = _COCO_TO_NAME.get(int(class_id))
        if name is None or float(confidence) < score_floor:
            continue
        boxes.append((name, float(confidence), tuple(float(value) for value in coordinates)))
    return boxes


@st.cache_data(show_spinner="Restoring the frame and running the detector on every arm ...")
def comparison_panels(
    image_path: str,
    arms: tuple[tuple[str, str], ...],
    weights: str,
    settings: tuple[int, float, float, int, int, float],
    device: str,
) -> list[dict[str, Any]]:
    """One row of panels: the raw frame and each restored frame, with boxes drawn.

    The frame is downscaled once, to the same working size every measured row uses, and every
    arm sees that same geometry: the only thing that changes between panels is the restorer.
    """
    with Image.open(image_path) as opened:
        frame = np.asarray(opened.convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    return arm_panels(frame, arms, weights, settings, device)


def arm_panels(
    frame: np.ndarray,
    arms: tuple[tuple[str, str], ...],
    weights: str,
    settings: tuple[int, float, float, int, int, float],
    device: str,
) -> list[dict[str, Any]]:
    """One panel per arm: the frame as that arm leaves it, with the detector's boxes drawn."""
    detector_settings = settings[:4] + (settings[5],)
    working_size = settings[4]
    frame, _factor = unify_frame(frame, working_size)

    detector = comparison_detector(weights)
    panels: list[dict[str, Any]] = []
    for arm, run_dir in arms:
        seconds = 0.0
        if arm == "raw":
            prepared = frame
        else:
            transform = RestorerTransform(comparison_restorer(run_dir, device), device, amp=False)
            started = time.perf_counter()
            prepared = transform(frame)
            seconds = time.perf_counter() - started
        boxes = predicted_boxes(detector, prepared, detector_settings, device)
        picture = Image.fromarray(prepared[:, :, ::-1])
        drawn = draw_detections(picture, boxes)
        panels.append(
            {
                "arm": arm,
                "picture": drawn,
                "boxes": boxes,
                "count": len(boxes),
                "mean_confidence": float(np.mean([score for _n, score, _c in boxes])) if boxes else 0.0,
                "seconds": seconds,
            }
        )
    return panels





#: IoU a restored detection has to reach against a raw one to be the same object. It is the
#: threshold the analysis matches at (`scripts/find_failure_cases.py` uses 0.5 too), so the
#: app's improved/unchanged/degraded verdict is the paper's rule rather than a second one.
MATCH_IOU = 0.5


def box_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    area_first = max(first[2] - first[0], 0.0) * max(first[3] - first[1], 0.0)
    area_second = max(second[2] - second[0], 0.0) * max(second[3] - second[1], 0.0)
    union = area_first + area_second - overlap
    return float(overlap / union) if union > 0 else 0.0


def match_arms(
    reference: Sequence[tuple[str, float, tuple[float, float, float, float]]],
    candidate: Sequence[tuple[str, float, tuple[float, float, float, float]]],
    iou_threshold: float = MATCH_IOU,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """What the candidate arm gained and lost against the reference arm.

    Greedy, class-aware, highest confidence first, one detection to one detection, at the
    analysis's own IoU - the rule ``src.metrics.match_predictions`` applies to annotations,
    applied here between two arms because an uploaded picture has no annotations to match
    against. The raw frame is the reference, exactly as it is in the failure-case table.

    Returns:
        ``(gained, lost)``, each a list of ``(class name, confidence)``.
    """
    unmatched = list(range(len(reference)))
    gained: list[tuple[str, float]] = []
    for name, confidence, box in sorted(candidate, key=lambda item: -item[1]):
        best, best_iou = None, iou_threshold
        for position in unmatched:
            other_name, _other_confidence, other_box = reference[position]
            if other_name != name:
                continue
            value = box_iou(box, other_box)
            if value >= best_iou:
                best, best_iou = position, value
        if best is None:
            gained.append((name, confidence))
        else:
            unmatched.remove(best)
    lost = [(reference[position][0], reference[position][1]) for position in unmatched]
    return gained, lost


def arm_state(gained: int, lost: int) -> str:
    """The three states, in plain English, from what one arm gained and lost against raw."""
    if gained > lost:
        return "improved"
    if gained == lost:
        return "unchanged"
    return "degraded"


def render_states(panels: Sequence[dict[str, Any]]) -> None:
    """The per-arm verdict, and the objects behind it, one row per restoration arm."""
    reference = next((panel for panel in panels if panel["arm"] == "raw"), None)
    if reference is None or len(panels) == 1:
        return
    rows: list[dict[str, Any]] = []
    detail: dict[str, tuple[list[tuple[str, float]], list[tuple[str, float]]]] = {}
    for panel in panels:
        if panel["arm"] == "raw":
            continue
        gained, lost = match_arms(reference["boxes"], panel["boxes"])
        detail[panel["arm"]] = (gained, lost)
        rows.append(
            {
                "arm": panel["arm"],
                "state": arm_state(len(gained), len(lost)),
                "raw detections": reference["count"],
                "arm detections": panel["count"],
                "gained": len(gained),
                "lost": len(lost),
            }
        )
    st.subheader("Raw against each restorer")
    st.caption(
        f"Class-aware matching at IoU {MATCH_IOU}, highest confidence first, the raw frame as "
        "the reference: the same rule the failure-case table counts objects with. Improved "
        "means the arm matched more objects than raw, degraded fewer, unchanged the same "
        "number. Each arm is judged on its own, so the three can disagree."
    )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for arm, (gained, lost) in detail.items():
        if not gained and not lost:
            continue
        with st.expander(f"{arm}: {len(gained)} gained, {len(lost)} lost"):
            left, right = st.columns(2)
            left.write("Gained (only after restoration)")
            left.dataframe(
                pd.DataFrame(gained, columns=["class", "confidence"]), hide_index=True, width="stretch"
            )
            right.write("Lost (only on the raw frame)")
            right.dataframe(
                pd.DataFrame(lost, columns=["class", "confidence"]), hide_index=True, width="stretch"
            )


@st.cache_data(show_spinner="Counting improved, unchanged and degraded over the evaluated frames ...")
def state_shares(
    run_dir: str, project_root: str, iou_threshold: float, score_floor: float
) -> tuple[list[dict[str, Any]], int, str]:
    """How many frames each restoration arm improved, left unchanged, or degraded.

    Read from the per-image records a finished Stage 3 run already wrote - the ``chunk_*.npz``
    files behind its ``per_image.json`` - so this is a recount of the run the paper's tables
    come from, not a new measurement. The count is the mAP's own matcher
    (:func:`src.metrics.match_predictions`), class-aware at the given IoU, exactly as
    ``scripts/find_failure_cases.py`` counts objects.

    ``score_floor`` drops the detections below the confidence the page draws with, before
    matching. The records hold every detection down to the protocol's floor of 0.001, and the
    failure-case table counts those; a demo shows boxes above a higher floor, so counting at
    0.001 here would print percentages that the boxes on screen do not explain. Passing the
    drawn floor makes the table and the pictures one comparison.

    Returns:
        ``(rows, frames, source)``: one row per restoration arm with its three counts and
        shares, the number of frames compared, and the run directory the numbers came from.
    """
    root = Path(run_dir)
    index = load_per_image_index(root)
    entries = list(index.get("rows") or [])
    if not entries:
        raise ValueError(f"{root / 'per_image.json'} lists no rows")
    classes = sorted(EXDARK_TO_COCO_ID.values())

    matched: dict[str, dict[str, int]] = {}
    detectors: dict[str, str] = {}
    for entry in entries:
        label = per_image_row_label(entry)
        records = read_cached_records(recorded_cache(entry, project_root))
        counts: dict[str, int] = {}
        for record in records:
            kept = np.asarray(record.pred_scores, dtype=np.float64) >= score_floor
            visible = ImageRecord(
                image_id=record.image_id,
                gt_boxes=record.gt_boxes,
                gt_classes=record.gt_classes,
                pred_boxes=np.asarray(record.pred_boxes)[kept],
                pred_classes=np.asarray(record.pred_classes)[kept],
                pred_scores=np.asarray(record.pred_scores)[kept],
                brightness=record.brightness,
                image_area=record.image_area,
            )
            result = match_predictions([visible], classes, [iou_threshold])
            counts[str(record.image_id)] = int(
                sum(int(np.asarray(result.true_positive[cls])[:, 0].sum()) for cls in classes)
            )
        matched[label] = counts
        detectors[label] = str(entry.get("detector"))

    baselines = [
        entry
        for entry in entries
        if str(entry.get("kind", "baseline")) == "baseline"
    ]
    if not baselines:
        raise ValueError(f"{root / 'per_image.json'} records no baseline row to compare against")
    baseline_label = per_image_row_label(baselines[0])
    baseline = matched[baseline_label]

    rows: list[dict[str, Any]] = []
    frames = 0
    for entry in entries:
        if str(entry.get("kind", "baseline")) == "baseline":
            continue
        label = per_image_row_label(entry)
        if detectors.get(label) != detectors.get(baseline_label):
            continue  # a row from another detector is a different comparison
        shared = sorted(set(baseline) & set(matched[label]))
        improved = unchanged = degraded = 0
        for image_id in shared:
            difference = matched[label][image_id] - baseline[image_id]
            if difference > 0:
                improved += 1
            elif difference == 0:
                unchanged += 1
            else:
                degraded += 1
        frames = len(shared)
        total = max(improved + unchanged + degraded, 1)
        rows.append(
            {
                "arm": label,
                "improved": improved,
                "unchanged": unchanged,
                "degraded": degraded,
                "improved %": round(100.0 * improved / total, 1),
                "unchanged %": round(100.0 * unchanged / total, 1),
                "degraded %": round(100.0 * degraded / total, 1),
            }
        )
    return rows, frames, f"{root.name} (baseline row {baseline_label.replace('/seedNone', '')})"


def render_state_shares(cfg: Config, score_floor: float) -> None:
    """The dataset-level shares, as a table and a bar, with the set and threshold named."""
    run = newest_stage3_run(cfg.outputs.runs_root)
    if run is None:
        st.info(
            "No Stage 3 run with per-image records under outputs/runs, so the shares over the "
            "evaluated set cannot be counted yet. Run:\n\n"
            "```\npython scripts/run_stage3.py\n```"
        )
        return
    try:
        rows, frames, source = state_shares(
            str(run), str(cfg.project_root), MATCH_IOU, float(score_floor)
        )
    except (OSError, ValueError, KeyError, FileNotFoundError) as exc:
        st.info(f"The per-image records of {run.name} could not be read here: {exc}")
        return
    if not rows:
        st.info(f"{run.name} holds no restoration row to compare with its baseline.")
        return

    st.subheader("Across the evaluated test set")
    st.caption(
        f"{frames} frames from {source}, class-aware matching at IoU {MATCH_IOU} with the "
        f"same matcher the mAP is computed from, on the detections at or above "
        f"{score_floor:.2f} - the same confidence the boxes are drawn at, so these percentages "
        "and the pictures describe one comparison. The run itself was scored at "
        f"{cfg.baseline.conf}, which is what mAP integrates. A frame counts as improved when "
        "the arm matched more annotated objects than the raw frame did, degraded when it "
        "matched fewer, unchanged when it matched the same number. This is a recount of that "
        "run's own per-image records, not a new measurement."
    )
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch")
    chart = table.set_index("arm")[["improved %", "unchanged %", "degraded %"]]
    st.bar_chart(chart, height=260)


def page_upload(cfg: Config) -> None:
    """Detect on a picture from the laptop, raw and through each trained restorer."""
    st.header("Upload a picture")
    st.caption(
        "Drop in any picture and the frozen detector runs on it. Tick the box to send the same "
        "picture through the three trained restorers as well, so the raw frame and the restored "
        "ones can be compared side by side. Nothing is uploaded anywhere: the picture is read "
        "in this session, and nothing is written to disk."
    )

    uploaded = st.file_uploader("Picture", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        st.info("Choose a picture to run the detector on it.")
        return

    runs = stage2_runs_by_family(cfg)
    with_restorers = st.checkbox(
        "Also run the three restorers" + ("" if not runs else f" ({', '.join(sorted(runs))})"),
        value=bool(runs),
        disabled=not runs,
        help="Needs a finished Stage 2 run per family under outputs/runs.",
    )

    primary = next(spec for spec in cfg.baseline.models if spec.role == "primary")
    score_floor = st.slider(
        "Confidence drawn and compared",
        min_value=0.05,
        max_value=0.90,
        value=float(cfg.evaluation.confusion_confidence),
        step=0.05,
        help=(
            "The detector always runs at the protocol's own floor ("
            f"{cfg.baseline.conf}), which is what mAP integrates. A box has to reach this "
            "score to be drawn and to enter the improved/unchanged/degraded count, so the "
            "picture and the verdict agree."
        ),
    )
    settings = (
        cfg.baseline.imgsz,
        cfg.baseline.conf,
        cfg.baseline.iou,
        cfg.baseline.max_det,
        cfg.stage3.working_size,
        float(score_floor),
    )
    arms: tuple[tuple[str, str], ...] = (("raw", ""),)
    if with_restorers and runs:
        arms += tuple((family, str(runs[family])) for family in FAMILIES if family in runs)

    try:
        panels = uploaded_panels(uploaded.getvalue(), arms, primary.weights, settings, comparison_device())
    except (RuntimeError, OSError, FileNotFoundError, ValueError, KeyError) as exc:
        st.error(f"Could not run the detector on this picture: {exc}")
        return

    columns = st.columns(len(panels))
    for column, panel in zip(columns, panels):
        caption = f"{panel['arm']} - {panel['count']} box{'es' if panel['count'] != 1 else ''}"
        column.image(panel["picture"], caption=caption, width="stretch")

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "arm": panel["arm"],
                    "boxes drawn": panel["count"],
                    "mean confidence": round(panel["mean_confidence"], 3),
                    "restore seconds": round(panel["seconds"], 3),
                }
                for panel in panels
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    render_states(panels)
    render_state_shares(cfg, float(score_floor))
    if len(panels) == 1 and not with_restorers:
        st.caption(
            "Only the raw frame was measured. Tick the restorers to see the same picture after "
            "each one."
        )


@st.cache_data(show_spinner="Running the detector on the picture ...")
def uploaded_panels(
    payload: bytes,
    arms: tuple[tuple[str, str], ...],
    weights: str,
    settings: tuple[int, float, float, int, int, float],
    device: str,
) -> list[dict[str, Any]]:
    """The uploaded picture through the same arm loop the ExDark page uses."""
    import io

    with Image.open(io.BytesIO(payload)) as opened:
        frame = np.asarray(opened.convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    return arm_panels(frame, arms, weights, settings, device)


def page_compare(cfg: Config) -> None:
    """One frame, raw and restored by each family, with the detector's boxes on every panel."""
    st.header("Compare arms on one frame")
    st.caption(
        "Inspection only. This page restores one saved ExDark frame with each trained family "
        "and runs the frozen detector on the raw frame and on each restored one, at the same "
        "working size. It trains nothing, evaluates nothing and writes nothing; the numbers "
        "in the thesis come from the stage scripts, not from here."
    )

    images_dir = cfg.paths.exdark_yolo / "images" / "test"
    files = list_images(images_dir)
    if not files:
        st.error(
            f"No converted ExDark test images in {images_dir}. Run:\n\n"
            "```\npython scripts/download_data.py\npython scripts/convert_labels.py\n```"
        )
        return

    runs = stage2_runs_by_family(cfg)
    missing = [family for family in FAMILIES if family not in runs]
    if missing:
        st.warning(
            "No finished Stage 2 run for: "
            + ", ".join(missing)
            + ". Those panels are left out of the row. Train one with:\n\n"
            + "```\npython scripts/train_restoration.py --family "
            + missing[0]
            + " --seed 0\n```"
        )

    query = st.text_input("Filter by file name", value="")
    matches = [path for path in files if query.lower() in path.name.lower()] or files
    st.caption(f"{len(matches)} of {len(files)} test frames")
    chosen_name = st.selectbox("Frame", [path.name for path in matches])
    chosen = next(path for path in matches if path.name == chosen_name)

    primary = next(spec for spec in cfg.baseline.models if spec.role == "primary")
    arms: list[tuple[str, str]] = [("raw", "")]
    arms += [(family, str(runs[family])) for family in FAMILIES if family in runs]

    score_floor = st.slider(
        "Confidence drawn and compared",
        min_value=0.05,
        max_value=0.90,
        value=float(cfg.evaluation.confusion_confidence),
        step=0.05,
        help=(
            "The detector always runs at the protocol's own floor ("
            f"{cfg.baseline.conf}), which is what mAP integrates. A box has to reach this "
            "score to be drawn and to enter the improved/unchanged/degraded count, so the "
            "picture and the verdict agree."
        ),
    )
    settings = (
        cfg.baseline.imgsz,
        cfg.baseline.conf,
        cfg.baseline.iou,
        cfg.baseline.max_det,
        cfg.stage3.working_size,
        float(score_floor),
    )
    try:
        panels = comparison_panels(
            str(chosen), tuple(arms), primary.weights, settings, comparison_device()
        )
    except (RuntimeError, OSError, FileNotFoundError, ValueError, KeyError) as exc:
        st.error(
            f"Could not build the comparison: {exc}\n\n"
            "A panel needs that family's Stage 2 checkpoint and the detector weights "
            f"({primary.weights}). Check the runs under outputs/runs and run "
            "`python scripts/check_gpu.py` to see what this machine can load."
        )
        return

    columns = st.columns(len(panels))
    for column, panel in zip(columns, panels):
        caption = f"{panel['arm']} - {panel['count']} box{'es' if panel['count'] != 1 else ''}"
        if panel["seconds"]:
            caption += f", {panel['seconds']:.2f} s"
        column.image(panel["picture"], caption=caption, width="stretch")

    st.caption(
        f"{chosen.name}, long side at most {cfg.stage3.working_size} px, "
        f"detector {primary.name} scored at conf {cfg.baseline.conf}, NMS IoU {cfg.baseline.iou}; "
        f"boxes drawn and compared at {score_floor:.2f}. "
        "Boxes outside the twelve ExDark classes are not drawn."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "arm": panel["arm"],
                    "boxes drawn": panel["count"],
                    "mean confidence": round(panel["mean_confidence"], 3),
                    "restore seconds": round(panel["seconds"], 3),
                }
                for panel in panels
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    render_states(panels)
    render_state_shares(cfg, float(score_floor))


def main() -> None:
    """Entry point: sidebar configuration, then the selected page."""
    st.sidebar.title("Low-light datasets")
    config_path = st.sidebar.text_input("Config file", value="configs/stage1.yaml")
    data_root = st.sidebar.text_input("Data root (blank = value from the config)", value="")

    try:
        cfg = load_configuration(str(ROOT / config_path), data_root)
    except (ConfigError, OSError) as exc:
        st.sidebar.error(f"Could not load {config_path}: {exc}")
        st.stop()
        return

    st.sidebar.caption(f"Data root: {cfg.paths.data_root}")
    page = st.sidebar.radio("Page", ("Dataset browser", "Compare arms", "Upload a picture", "Stats"))
    if page == "Dataset browser":
        page_browser(cfg)
    elif page == "Compare arms":
        page_compare(cfg)
    elif page == "Upload a picture":
        page_upload(cfg)
    else:
        page_stats(cfg)


main()
