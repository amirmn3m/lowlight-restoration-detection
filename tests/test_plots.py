"""Every figure function must draw when there is data and stay quiet when there is not."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.plots import (
    apply_style,
    label_anchor,
    plot_box_density,
    plot_confidence_curves,
    plot_confusion_matrices,
    plot_detection_grid,
    plot_label_distribution,
    plot_latency_benchmark,
    plot_map_by_brightness,
    plot_map_by_variant,
    plot_pipeline_diagram,
    plot_training_history,
)


def png_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def dpi(path: Path) -> tuple[float, float]:
    with Image.open(path) as image:
        value = image.info.get("dpi", (0.0, 0.0))
    return (float(value[0]), float(value[1]))


def test_style_is_three_hundred_dpi() -> None:
    apply_style()
    import matplotlib.pyplot as plt

    assert plt.rcParams["savefig.dpi"] == 300
    assert plt.rcParams["figure.dpi"] == 300


def test_training_curves_are_skipped_without_history(tmp_path: Path) -> None:
    assert plot_training_history(None, tmp_path / "fig.png") is None
    assert plot_training_history({}, tmp_path / "fig.png") is None
    assert not (tmp_path / "fig.png").exists()


def history() -> dict[str, list[float]]:
    return {
        "epoch": list(range(1, 6)),
        "box_loss": [1.0, 0.8, 0.7, 0.65, 0.6],
        "cls_loss": [0.9, 0.7, 0.6, 0.5, 0.45],
        "dfl_loss": [1.1, 0.9, 0.8, 0.75, 0.7],
    }


def validation_metrics() -> dict[str, list[float]]:
    epochs = list(range(1, 6))
    return {
        "epoch": epochs,
        "precision": [0.2, 0.3, 0.4, 0.45, 0.5],
        "recall": [0.1, 0.2, 0.3, 0.35, 0.4],
        "map50": [0.1, 0.2, 0.3, 0.35, 0.4],
        "map50_low": [0.05, 0.15, 0.25, 0.3, 0.35],
        "map50_high": [0.15, 0.25, 0.35, 0.4, 0.45],
        "map50_95": [0.05, 0.1, 0.15, 0.18, 0.2],
        "map50_95_low": [0.02, 0.05, 0.1, 0.12, 0.15],
        "map50_95_high": [0.08, 0.15, 0.2, 0.24, 0.26],
    }


def test_training_curves_draw_when_history_exists(tmp_path: Path) -> None:
    path = plot_training_history(history(), tmp_path / "fig_training.png")
    assert path is not None and path.is_file()
    assert dpi(path) == pytest.approx((300.0, 300.0), abs=1.0)


def test_training_curves_draw_validation_metrics_with_intervals(tmp_path: Path) -> None:
    path = plot_training_history(
        history(), tmp_path / "fig_training_val.png", metrics=validation_metrics()
    )
    assert path is not None and path.is_file()
    # The two panels are wider than a single panel would be.
    assert png_size(path)[0] > 1200


def test_training_curves_tolerate_missing_validation_metrics(tmp_path: Path) -> None:
    assert plot_training_history(history(), tmp_path / "a.png", metrics={}) is not None
    partial = {"epoch": [1, 2], "precision": [0.2, 0.3]}
    assert plot_training_history(history(), tmp_path / "b.png", metrics=partial) is not None


def test_training_curves_tolerate_missing_losses(tmp_path: Path) -> None:
    only_epochs = {"epoch": [1, 2, 3]}
    assert plot_training_history(only_epochs, tmp_path / "c.png") is not None


def test_map50_ci_shorthand_still_works(tmp_path: Path) -> None:
    """The shorthand has to fold into the panel the explicit keys draw.

    Asserted on the bytes of the two files, because the assertion this test used to make
    (the call returned something) held with the folding removed: the figure came out
    without the interval band and the test still passed. Matplotlib writes identical
    bytes for the same figure on the same machine - two draws of one history hash equal,
    which is what lets equality be the claim here - so the shorthand's file must match
    the explicit one and differ from the figure with no band at all.
    """
    shorthand = {
        "epoch": list(range(1, 6)),
        "map50": [0.1, 0.2, 0.3, 0.35, 0.4],
        "low": [0.05, 0.15, 0.25, 0.3, 0.35],
        "high": [0.15, 0.25, 0.35, 0.4, 0.45],
    }
    explicit = {
        "epoch": list(range(1, 6)),
        "map50": [0.1, 0.2, 0.3, 0.35, 0.4],
        "map50_low": [0.05, 0.15, 0.25, 0.3, 0.35],
        "map50_high": [0.15, 0.25, 0.35, 0.4, 0.45],
    }
    from_shorthand = plot_training_history(history(), tmp_path / "d.png", map50_ci=shorthand)
    from_explicit = plot_training_history(history(), tmp_path / "e.png", metrics=explicit)
    without_band = plot_training_history(history(), tmp_path / "f.png")
    assert from_shorthand.read_bytes() == from_explicit.read_bytes()
    assert from_shorthand.read_bytes() != without_band.read_bytes()


def test_confidence_curves_need_data(tmp_path: Path) -> None:
    assert plot_confidence_curves(None, tmp_path) == {}
    assert plot_confidence_curves({}, tmp_path) == {}


def test_confidence_curves_draw_three_figures(tmp_path: Path) -> None:
    confidence = np.linspace(1.0, 0.0, 50)
    curves = {
        "car": {
            "confidence": confidence,
            "precision": np.linspace(0.9, 0.1, 50),
            "recall": np.linspace(0.1, 0.9, 50),
            "f1": np.linspace(0.2, 0.8, 50),
        }
    }
    written = plot_confidence_curves(curves, tmp_path)
    assert set(written) == {"precision_recall", "f1", "precision_recall_vs_conf"}
    for path in written.values():
        assert path.is_file() and png_size(path)[0] > 300


def test_confusion_matrices_need_data(tmp_path: Path) -> None:
    assert plot_confusion_matrices(None, ["car"], tmp_path) == {}
    assert plot_confusion_matrices(np.zeros((0, 0)), ["car"], tmp_path) == {}


def test_confusion_matrices_draw_raw_and_normalised(tmp_path: Path) -> None:
    matrix = np.asarray([[5, 1, 0], [2, 3, 0], [1, 0, 4]])
    written = plot_confusion_matrices(matrix, ["car", "cat"], tmp_path)
    assert set(written) == {"raw", "normalised"}
    for path in written.values():
        assert path.is_file()


def test_binned_and_variant_charts_need_data(tmp_path: Path) -> None:
    assert plot_map_by_variant(None, tmp_path / "a.png") is None
    assert plot_map_by_brightness(None, tmp_path / "b.png") is None


def test_variant_and_binned_charts_draw_with_intervals(tmp_path: Path) -> None:
    variant_rows = [
        {"model": "yolo26s", "variant": "none", "map50": 0.5, "low": 0.45, "high": 0.55},
        {"model": "yolo26s", "variant": "gamma(0.6)", "map50": 0.6, "low": 0.55, "high": 0.65},
    ]
    path = plot_map_by_variant(variant_rows, tmp_path / "fig_variants.png")
    assert path is not None and path.is_file()

    binned = [
        {"variant": "none", "label": "0.00-0.10", "map50": 0.4, "low": 0.3, "high": 0.5},
        {"variant": "none", "label": "0.10-0.20", "map50": 0.6, "low": 0.5, "high": 0.7},
        {"variant": "gamma(0.6)", "label": "0.00-0.10", "map50": 0.5, "low": 0.4, "high": 0.6},
        {"variant": "gamma(0.6)", "label": "0.10-0.20", "map50": 0.65, "low": 0.55, "high": 0.75},
    ]
    path = plot_map_by_brightness(binned, tmp_path / "fig_bins.png")
    assert path is not None and path.is_file()


def test_a_bin_without_an_interval_still_draws(tmp_path: Path) -> None:
    rows = [{"variant": "none", "label": "0.00-0.10", "map50": 0.4, "low": None, "high": None}]
    assert plot_map_by_brightness(rows, tmp_path / "fig.png") is not None


def test_pipeline_diagram_is_written(tmp_path: Path) -> None:
    path = plot_pipeline_diagram(tmp_path / "fig_pipeline.png")
    assert path is not None and path.is_file()
    assert dpi(path) == pytest.approx((300.0, 300.0), abs=1.0)


def test_label_distribution_needs_data(tmp_path: Path) -> None:
    assert plot_label_distribution(None, ["car"], tmp_path / "a.png") is None
    assert plot_label_distribution({}, ["car"], tmp_path / "a.png") is None


def test_label_distribution_draws_per_split_bars(tmp_path: Path) -> None:
    counts = {
        "train": [10, 20, 30],
        "test": [5, 6, 7],
    }
    path = plot_label_distribution(counts, ["bicycle", "boat", "bottle"], tmp_path / "fig_labels.png")
    assert path is not None and path.is_file()


def test_box_density_needs_boxes(tmp_path: Path) -> None:
    assert plot_box_density(None, tmp_path / "a.png") is None
    assert plot_box_density(np.zeros((0, 2)), tmp_path / "a.png") is None


def test_box_density_draws_a_heatmap(tmp_path: Path) -> None:
    centres = np.random.default_rng(0).random((200, 2))
    path = plot_box_density(centres, tmp_path / "fig_density.png")
    assert path is not None and path.is_file()


def test_detection_grid_needs_scenes(tmp_path: Path) -> None:
    assert plot_detection_grid(None, tmp_path / "a.png") is None
    assert plot_detection_grid([], tmp_path / "a.png") is None


def test_detection_grid_draws_panels(tmp_path: Path) -> None:
    image = np.random.default_rng(1).integers(0, 255, size=(48, 64, 3), dtype=np.uint8)
    scenes = [
        {
            "title": "2015_00001",
            "panels": [
                {"image": image, "boxes": np.asarray([[4.0, 4.0, 30.0, 30.0]]), "labels": ["car"]},
                {"image": image, "boxes": np.zeros((0, 4)), "labels": []},
            ],
        },
        {
            "title": "2015_00002",
            "panels": [
                {"image": image, "boxes": np.zeros((0, 4)), "labels": []},
                {"image": image, "boxes": np.asarray([[1.0, 2.0, 20.0, 24.0]]), "labels": ["people"]},
            ],
        },
    ]
    path = plot_detection_grid(scenes, tmp_path / "fig_grid.png", panel_titles=["raw", "gamma(0.6)"])
    assert path is not None and path.is_file()


def test_latency_benchmark_skips_when_nothing_measured(tmp_path: Path) -> None:
    assert plot_latency_benchmark(None, tmp_path / "a.png") is None
    skipped = [{"model": "yolo26s", "device": "cuda", "status": "skipped: CUDA not available"}]
    assert plot_latency_benchmark(skipped, tmp_path / "a.png") is None


def test_latency_benchmark_draws_two_panels(tmp_path: Path) -> None:
    rows = [
        {"model": "yolo26s", "device": "cpu", "status": "ok", "ms_mean": 210.0, "fps": 4.8},
        {"model": "yolo26s", "device": "cuda", "status": "ok", "ms_mean": 9.0, "fps": 111.0},
    ]
    path = plot_latency_benchmark(rows, tmp_path / "fig_bench.png")
    assert path is not None and path.is_file()


def test_label_stays_inside_for_boxes_at_every_edge() -> None:
    width, height = 640, 480
    text = "motorbike"
    font_size = 5.0
    estimated = len(text) * font_size * 0.62
    boxes = {
        "top": [100.0, 0.0, 300.0, 200.0],
        "bottom": [100.0, 380.0, 300.0, 480.0],
        "left": [0.0, 100.0, 200.0, 300.0],
        "right": [540.0, 100.0, 640.0, 300.0],
        "whole_frame": [0.0, 0.0, 640.0, 480.0],
    }
    for name, box in boxes.items():
        x, y, horizontal, vertical = label_anchor(box, width, height, text, font_size)
        assert 0.0 <= x, name
        assert x + estimated <= width + 1e-6, name
        assert 0.0 <= y <= height, name
        assert horizontal == "left" and vertical in {"bottom", "top"}, name


def test_label_at_the_top_edge_is_drawn_inside_the_box() -> None:
    x, y, _, vertical = label_anchor([0.0, 0.0, 640.0, 480.0], 640, 480, "people")
    assert vertical == "top"
    assert y > 0.0
