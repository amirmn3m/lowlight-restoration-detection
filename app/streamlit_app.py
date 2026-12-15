"""Streamlit dataset browser and statistics dashboard.

Two pages:

* **Dataset browser** - one image at a time with its boxes drawn on top and its
  brightness measured, for ExDark or for a LOL pair (dark and bright side by
  side). This is how label quality and image darkness get checked by eye.
* **Stats** - the data card written by ``scripts/make_data_card.py`` and the
  baseline results of the latest run, as tables and charts.

Run it from the project root:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import Config, ConfigError, load_config  # noqa: E402
from src.constants import IMAGE_EXTENSIONS, IGNORED_FILENAMES  # noqa: E402
from src.image_metrics import psnr as image_psnr  # noqa: E402
from src.visualize import draw_yolo_boxes, luminance_stats, read_yolo_label, yolo_to_pixels  # noqa: E402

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
    page = st.sidebar.radio("Page", ("Dataset browser", "Stats"))
    if page == "Dataset browser":
        page_browser(cfg)
    else:
        page_stats(cfg)


main()
