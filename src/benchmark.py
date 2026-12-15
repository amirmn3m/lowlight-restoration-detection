"""Per-image latency and throughput for each detector, on the hardware it runs on.

A thesis table that says "X ms per image" without naming the card and the batch
size is not reproducible, so this module measures at batch 1, records the device,
and reports the spread (mean, standard deviation, median, 95th percentile) rather
than a single number.

The benchmark is written to run on a 6 GB laptop card: batch 1, no gradient, an
empty CUDA cache between models, and an explicit, readable failure when the card
runs out of memory instead of a truncated run.
"""

from __future__ import annotations

import logging
import platform
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.evaluate import _load_model, _model_size, _read_image
from src.logging_utils import write_frame_csv, write_json
from src.plots import plot_latency_benchmark

__all__ = ["benchmark_models", "hardware_report"]


def hardware_report() -> dict[str, Any]:
    """Describe the machine the numbers were measured on."""
    report: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            report["gpu"] = {
                "name": properties.name,
                "vram_mb": round(properties.total_memory / 1e6, 1),
                "compute_capability": f"{properties.major}.{properties.minor}",
                "cuda": torch.version.cuda,
                "device_count": torch.cuda.device_count(),
            }
    except Exception as exc:  # noqa: BLE001 - the report must survive a broken torch
        report["torch_error"] = str(exc)
    return report


def _time_once(model: Any, image: np.ndarray, cfg: Any, device: str) -> float:
    """Run one image and return the wall time in milliseconds."""
    started = time.perf_counter()
    model.predict(
        source=[image],
        imgsz=cfg.baseline.imgsz,
        conf=cfg.baseline.conf,
        iou=cfg.baseline.iou,
        device=device,
        verbose=False,
    )
    return (time.perf_counter() - started) * 1000.0


def benchmark_models(
    cfg: Any,
    logger: logging.Logger,
    run_dir: Path,
    *,
    models: Sequence[str] | None = None,
    images: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Measure latency and throughput for every model on every configured device.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        run_dir: Directory for the CSV, JSON and figure.
        models: Optional subset of configured model names.
        images: Optional explicit image paths; defaults to the first
            ``benchmark.images`` test images.

    Returns:
        The benchmark payload, also written to ``benchmark.json``.
    """
    settings = cfg.benchmark
    selected = [spec for spec in cfg.baseline.models if not models or spec.name in set(models)]
    if not selected:
        raise RuntimeError(f"none of the requested models {list(models or [])} is configured")

    if images is None:
        root = cfg.paths.exdark_coco / "images" / cfg.baseline.split
        pool = sorted(path for path in root.iterdir() if path.is_file())
        if not pool:
            raise RuntimeError(f"no images to benchmark in {root}; run scripts/convert_labels.py first")
        images = pool[: max(int(settings.images), 1)]
    image_arrays = [_read_image(path) for path in images]

    rows: list[dict[str, Any]] = []
    for spec in selected:
        for device in settings.devices:
            device_name = str(device)
            if device_name.startswith("cuda"):
                try:
                    import torch

                    available = torch.cuda.is_available()
                except Exception:  # noqa: BLE001
                    available = False
                if not available:
                    logger.warning(
                        "%s: CUDA is not available, GPU benchmark skipped (this is the "
                        "expected result on a machine without a GPU)",
                        spec.name,
                    )
                    rows.append(
                        {
                            "model": spec.name,
                            "role": spec.role,
                            "device": device_name,
                            "status": "skipped: CUDA not available",
                        }
                    )
                    continue
            logger.info("benchmarking %s on %s over %d images", spec.name, device_name, len(image_arrays))
            rows.append(_measure_model(spec, device_name, image_arrays, cfg, settings, logger))

    hardware = hardware_report()
    payload = {
        "stage": "benchmark",
        "hardware": hardware,
        "settings": {
            "imgsz": cfg.baseline.imgsz,
            "batch": 1,
            "warmup": int(settings.warmup),
            "repeats": int(settings.repeats),
            "images": len(image_arrays),
            "devices": list(settings.devices),
        },
        "rows": rows,
    }

    import pandas as pd

    frame = pd.DataFrame(rows)
    write_frame_csv(frame, run_dir / "benchmark.csv")
    (run_dir / "benchmark.md").write_text(_markdown(payload), encoding="utf-8")
    figure = plot_latency_benchmark(rows, run_dir / "figures" / "fig_benchmark.png")
    payload["outputs"] = {
        "csv": str(run_dir / "benchmark.csv"),
        "markdown": str(run_dir / "benchmark.md"),
        "figure": str(figure) if figure else None,
    }
    write_json(run_dir / "benchmark.json", payload)
    return payload


def _measure_model(
    spec: Any,
    device_name: str,
    image_arrays: Sequence[Any],
    cfg: Any,
    settings: Any,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Time one model on one device and return its row for the table.

    The peak-memory counter is reset before the model is loaded, so the number in
    the row belongs to that model alone. ``torch.cuda.max_memory_allocated`` is a
    high-water mark that never falls on its own and that ``empty_cache`` does not
    lower, so without the reset the second model would report the maximum over
    every model before it, and the table would claim it used at least as much
    memory as the first.

    Args:
        spec: The configured model.
        device_name: The device string, for example ``cuda:0``.
        image_arrays: The images to predict on.
        cfg: Effective configuration.
        settings: The ``benchmark`` configuration block.
        logger: Logger.

    Returns:
        A row with ``status`` ``ok``, or ``failed`` with the reason.
    """
    _reset_peak_vram(device_name)
    try:
        model = _load_model(spec.weights)
        parameters, gflops = _model_size(model, cfg.baseline.imgsz)
        for warmup in range(max(int(settings.warmup), 0)):
            _time_once(model, image_arrays[warmup % len(image_arrays)], cfg, device_name)
        timings: list[float] = []
        for _ in range(max(int(settings.repeats), 1)):
            for image in image_arrays:
                timings.append(_time_once(model, image, cfg, device_name))
    except RuntimeError as exc:
        message = str(exc)
        hint = ""
        if "out of memory" in message.lower():
            hint = (
                " The card ran out of memory. Lower the input size "
                "(benchmark.imgsz or baseline.imgsz) or close other GPU work, then rerun."
            )
        logger.error("%s on %s failed: %s%s", spec.name, device_name, message, hint)
        return {
            "model": spec.name,
            "role": spec.role,
            "device": device_name,
            "status": f"failed: {message}{hint}",
        }
    finally:
        try:
            import torch

            if device_name.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    values = np.asarray(timings, dtype=np.float64)
    row = {
        "model": spec.name,
        "role": spec.role,
        "device": device_name,
        "status": "ok",
        "images": len(image_arrays),
        "runs": int(values.size),
        "ms_mean": round(float(values.mean()), 3),
        "ms_std": round(float(values.std(ddof=1)) if values.size > 1 else 0.0, 3),
        "ms_median": round(float(np.median(values)), 3),
        "ms_p95": round(float(np.percentile(values, 95)), 3),
        "fps": round(1000.0 / float(values.mean()), 2) if values.mean() > 0 else float("nan"),
        "parameters": parameters,
        "gflops": gflops,
        "peak_vram_mb": _peak_vram_mb(device_name),
    }
    logger.info(
        "%s on %s: %.1f ms/image (sd %.1f), %.1f FPS",
        spec.name,
        device_name,
        row["ms_mean"],
        row["ms_std"],
        row["fps"],
    )
    return row


def _reset_peak_vram(device: str) -> None:
    """Zero the peak-memory counter so the next reading belongs to one model.

    Args:
        device: The device string, for example ``cuda:0`` or ``cpu``.
    """
    if not device.startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        return


def _peak_vram_mb(device: str) -> float | None:
    """Peak allocated GPU memory in MB, or ``None`` when running on the CPU."""
    if not device.startswith("cuda"):
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / 1e6, 1)
    except Exception:  # noqa: BLE001
        return None


def _markdown(payload: dict[str, Any]) -> str:
    """A markdown table naming the hardware, ready for the thesis."""
    hardware = payload["hardware"]
    gpu = hardware.get("gpu") or {}
    lines = [
        "# Latency benchmark",
        "",
        f"- Measured on: {gpu.get('name', 'CPU only')}"
        + (f", {gpu.get('vram_mb')} MB VRAM" if gpu else ""),
        f"- Platform: {hardware.get('platform')}",
        f"- Processor: {hardware.get('processor')}",
        f"- torch {hardware.get('torch')}, CUDA {gpu.get('cuda', 'n/a')}",
        f"- Batch 1, imgsz {payload['settings']['imgsz']}, "
        f"{payload['settings']['images']} images, {payload['settings']['repeats']} repeats",
        "",
        "| Model | Device | ms/image (mean) | sd | median | p95 | FPS | Params | GFLOPs | Peak VRAM |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        if row.get("status") != "ok":
            lines.append(f"| {row['model']} | {row['device']} | {row.get('status', '')} | | | | | | | |")
            continue
        params = f"{row['parameters'] / 1e6:.2f} M" if row.get("parameters") else "n/a"
        gflops = f"{row['gflops']:.1f}" if row.get("gflops") else "n/a"
        vram = f"{row['peak_vram_mb']:.0f} MB" if row.get("peak_vram_mb") else "n/a"
        lines.append(
            f"| {row['model']} | {row['device']} | {row['ms_mean']:.1f} | {row['ms_std']:.1f} | "
            f"{row['ms_median']:.1f} | {row['ms_p95']:.1f} | {row['fps']:.1f} | {params} | "
            f"{gflops} | {vram} |"
        )
    lines += [
        "",
        "Latency is measured on this machine only and is not comparable across hardware.",
        "",
    ]
    return "\n".join(lines)
