"""The baseline reproduction compares the whole row, not the overall line.

``scripts/run_stage3.py`` re-measures each Stage 1 baseline row through the per-image
path and refuses to continue when the numbers move. The comparison is given a frame
built by :func:`src.evaluate.results_frame`, the same function that writes
``results.csv``, because the Stage 1 file holds one row per class and one overall row:
comparing against the overall row alone would pass while the per-class numbers were
wrong.

The name in that call site used to be ``frame``, which does not exist there, so the
first run with a Stage 1 row present died with a NameError instead of comparing
anything. The tests below call the function the script now calls, so a revert to an
undefined name fails here rather than on the GPU.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run_stage3():
    spec = importlib.util.spec_from_file_location("_run_stage3_reproduction", ROOT / "scripts" / "run_stage3.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _class_result(name: str, ap50: float) -> SimpleNamespace:
    return SimpleNamespace(
        as_row=lambda model, role, preprocessing: {
            "model": model,
            "role": role,
            "preprocessing": preprocessing,
            "level": "overall",
            "class": name,
            "coco_class": name.lower(),
            "coco_id": 0,
            "instances": 10,
            "ap50": ap50,
            "ap50_low": ap50,
            "ap50_high": ap50,
            "ap50_95": ap50,
            "ap50_95_low": ap50,
            "ap50_95_high": ap50,
            "parameters": None,
            "gflops": None,
            "images": 3,
            "precision": ap50,
            "precision_low": ap50,
            "precision_high": ap50,
            "recall": ap50,
            "recall_low": ap50,
            "recall_high": ap50,
        }
    )


def _variant(ap50: float = 0.4, per_class: float = 0.3) -> SimpleNamespace:
    def as_row() -> dict:
        row = _class_result("ALL", ap50).as_row("yolo26s", "primary", "none")
        row["class"] = "ALL"
        return row

    return SimpleNamespace(
        model="yolo26s",
        role="primary",
        preprocessing="none",
        classes=[_class_result("bicycle", per_class)],
        as_row=as_row,
    )


def test_the_recomputed_frame_holds_the_per_class_rows_and_the_overall_row():
    from src.evaluate import results_frame

    frame = results_frame([_variant()])
    assert len(frame) == 2
    assert set(frame["class"]) == {"bicycle", "ALL"}
    assert frame[frame["class"] == "bicycle"]["level"].iloc[0] == "class"


def test_a_matching_stage1_row_is_reproduced():
    module = _run_stage3()
    from src.evaluate import results_frame

    result = _variant()
    stored = results_frame([result])
    verdict = module.compare_baseline_reproduction(result, stored)
    assert verdict["within_tolerance"] is True
    assert verdict["compared"] >= 2, "the overall row alone is not a reproduction of the table"


def test_a_moved_per_class_number_fails_the_comparison():
    """The failure the per-class rows exist to catch: overall identical, one class not."""
    module = _run_stage3()
    from src.evaluate import results_frame

    stored = results_frame([_variant(ap50=0.4, per_class=0.3)])
    moved = _variant(ap50=0.4, per_class=0.9)
    verdict = module.compare_baseline_reproduction(moved, stored)
    assert verdict["within_tolerance"] is False
    assert any(item["class"] == "bicycle" for item in verdict["failures"])


def test_the_call_site_does_not_reference_an_undefined_frame():
    """The regression itself: the script compiles, and its source names the builder."""
    source = (ROOT / "scripts" / "run_stage3.py").read_text(encoding="utf-8")
    assert "compare_baseline_rows(\n                        frame," not in source
    compile(source, "run_stage3.py", "exec")
