"""The benchmark table, and the peak-memory counter behind its VRAM column.

The bug these tests guard: ``torch.cuda.max_memory_allocated`` is a high-water
mark that never falls on its own, so a benchmark that reads it per model without
resetting first reports the second model's peak as the maximum over every model
before it.
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import pytest

from src import benchmark


def fake_torch(events: list[str], peak_mb: float = 1024.0) -> types.SimpleNamespace:
    """A stand-in ``torch`` whose CUDA calls are appended to ``events``."""

    def reset() -> None:
        events.append("reset")

    def empty_cache() -> None:
        events.append("empty_cache")

    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            reset_peak_memory_stats=reset,
            max_memory_allocated=lambda: peak_mb * 1e6,
            empty_cache=empty_cache,
        )
    )


def test_peak_vram_is_absent_on_the_cpu() -> None:
    assert benchmark._peak_vram_mb("cpu") is None


def test_reset_does_nothing_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))
    benchmark._reset_peak_vram("cpu")
    assert events == []


def test_reset_clears_the_counter_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))
    benchmark._reset_peak_vram("cuda:0")
    assert events == ["reset"]


def test_every_model_starts_from_a_clean_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))
    monkeypatch.setattr(benchmark, "_load_model", lambda weights: events.append("load") or object())
    monkeypatch.setattr(benchmark, "_model_size", lambda model, imgsz: (1, 1.0))
    monkeypatch.setattr(benchmark, "_time_once", lambda *args, **kwargs: 1.0)

    spec = types.SimpleNamespace(name="yolo26s", role="primary", weights="yolo26s.pt")
    settings = types.SimpleNamespace(warmup=1, repeats=1)
    images: list[Any] = [object(), object()]
    cfg = types.SimpleNamespace(baseline=types.SimpleNamespace(imgsz=640))
    logger = logging.getLogger("test-benchmark")

    rows = [
        benchmark._measure_model(spec, "cuda:0", images, cfg, settings, logger)
        for _ in range(2)
    ]

    assert [row["status"] for row in rows] == ["ok", "ok"]
    assert events.count("reset") == 2, "every model must reset the counter before it is measured"
    assert events.index("reset") < events.index("load"), "reset before the weights are loaded"
    assert events.count("load") == 2


def test_a_model_that_fails_is_recorded_rather_than_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))

    def explode(weights: str) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(benchmark, "_load_model", explode)

    spec = types.SimpleNamespace(name="yolo11s", role="reference", weights="yolo11s.pt")
    settings = types.SimpleNamespace(warmup=0, repeats=1)
    cfg = types.SimpleNamespace(baseline=types.SimpleNamespace(imgsz=640))

    row = benchmark._measure_model(
        spec, "cuda:0", [object()], cfg, settings, logging.getLogger("test-benchmark")
    )

    assert row["status"].startswith("failed: CUDA out of memory")
    assert "Lower the input size" in row["status"]
    assert events.count("reset") == 1
