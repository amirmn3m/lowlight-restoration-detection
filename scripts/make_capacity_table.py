#!/usr/bin/env python
"""Prove the capacity claim: parameters and MACs per family, at the working size.

The paper says the three families are capacity-matched within 5 percent, and a table of
parameter counts alone leaves the obvious objection open: two networks can hold the same
number of weights and still do different amounts of work per frame. So this script
measures both on one frame at the size the frames are actually worked on, and it says in
words whether the claim holds.

What it counts, and what it leaves out
    * **parameters**: the trainable parameters of each generator, through the same
      :func:`src.models.unet.count_parameters` the trainer's budget check uses.
    * **MACs**: multiply-accumulate operations of every convolution and linear layer for
      one frame at the working size, at batch 1. Convolutions and linear layers are where
      a U-Net spends its arithmetic; normalisation, activations, the attention's
      elementwise product and the sigmoid head are not counted, so the number is a floor,
      and it is the same floor for all three families. FLOPs are 2 x MACs.
    * **the GAN's discriminator**, separately and outside the budget. It is a training
      device that is thrown away afterwards, and counting it would make the GAN look
      twice the size of the autoencoder it shares a generator with.
    * **the two published arms** by parameter count only, from the weights spec in
      :mod:`src.external`, because a reader will ask how the in-house backbone compares
      with Zero-DCE and Retinexformer. They are not capacity-matched to anything and
      their MACs are not measured here.

The verdict is a gate, not a decoration: the script exits non-zero when the spread
exceeds ``stage2.restoration.param_tolerance``, and the markdown says which of the two
measurements failed. A table that implied a claim it had not checked is the thing this
file exists to prevent.

Examples:
    python scripts/make_capacity_table.py
    python scripts/make_capacity_table.py --size 640x480
    python scripts/make_capacity_table.py --override stage3.working_size=512
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from src.constants import FAMILIES as _FAMILIES  # noqa: E402
from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.external import EXTERNAL_WEIGHTS  # noqa: E402
from src.logging_utils import write_frame_csv, write_json, write_text  # noqa: E402
from src.models import build_discriminator, build_restorer  # noqa: E402
from src.models.unet import count_parameters  # noqa: E402
from src.train import ParameterBudgetError, check_parameter_budget  # noqa: E402

#: The families this table is about, in the order the paper lists them, from the one definition
#: in ``src.constants``: a copy here went stale the moment a family was added, and the table
#: then printed three families while the grid trained four.
FAMILIES: tuple[str, ...] = _FAMILIES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage3.yaml"))
    parser.add_argument(
        "--size",
        default=None,
        metavar="WxH",
        help=(
            "frame size the MACs are counted at (default: stage3.working_size wide at 4:3, "
            "which is the modal ExDark frame reduced to the working size)"
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="largest allowed spread as a fraction (default: stage2.restoration.param_tolerance)",
    )
    return parser.parse_args(argv)


def frame_size(args: argparse.Namespace, cfg: Any) -> tuple[int, int]:
    """The (width, height) one frame is measured at.

    The working size is the resolution every frame is restored at, so a MAC count at the
    working size is the count the detector's restored rows actually pay. A 4:3 frame is
    the modal shape in ExDark; the default is that shape at the working size.
    """
    if args.size:
        text = str(args.size).lower().replace(" ", "")
        if "x" not in text:
            raise SystemExit(f"--size wants WxH, got {args.size!r}")
        width, height = (int(part) for part in text.split("x", 1))
    else:
        working = int(getattr(cfg.stage3, "working_size", 0) or 0)
        if working <= 0:
            raise SystemExit(
                "stage3.working_size is 0, so frames keep their native sizes and there is no "
                "single frame size to count MACs at. Pass --size WxH, e.g. --size 640x480."
            )
        width, height = working, round(working * 3 / 4)
    if width <= 0 or height <= 0:
        raise SystemExit(f"a frame of {width}x{height} is not a frame")
    stride = 8
    if width % stride or height % stride:
        raise SystemExit(
            f"{width}x{height} is not divisible by {stride}, and the backbone has three down "
            "stages, so a frame of that size does not survive the encoder. Round it to a "
            f"multiple of {stride}."
        )
    return width, height


def _conv_macs(module: nn.Conv2d, output: torch.Tensor) -> int:
    """MACs one convolution performs: every output element sums over its receptive field."""
    kernel = int(module.kernel_size[0]) * int(module.kernel_size[1])
    per_output = (int(module.in_channels) // int(module.groups)) * kernel
    return int(output.numel()) * per_output


def _linear_macs(module: nn.Linear, output: torch.Tensor) -> int:
    """MACs one linear layer performs: one dot product of ``in_features`` per output."""
    return int(output.numel()) * int(module.in_features)


def count_macs(
    model: nn.Module, size: tuple[int, int], *, frames: int = 1
) -> dict[str, Any]:
    """MACs of one forward pass over one frame, by layer kind.

    Args:
        model: A restorer, or any module taking ``frames`` frames of ``[1, 3, H, W]``.
        size: ``(width, height)`` of that frame.
        frames: How many frames the module's forward takes. A restorer takes one; the
            conditional PatchGAN takes the low frame and the candidate, so it takes two.

    Returns:
        ``{"macs", "by_kind", "layers", "size"}``. ``by_kind`` splits the total into
        ``conv`` and ``linear`` so a reader can see the count is not one term.

    The count is taken from the tensors the layers actually produced, not from an
    analytic formula over the module list, so a shape that changes inside the network
    (a stride-2 down stage, a padded convolution) is counted as it happened.
    """
    width, height = size
    total = {"conv": 0, "linear": 0}
    layers = {"conv": 0, "linear": 0}
    handles: list[Callable[[], None]] = []

    def hook(kind: str, counter: Callable[[Any, torch.Tensor], int]) -> Callable[..., None]:
        def inner(module: nn.Module, _inputs: Sequence[Any], output: Any) -> None:
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(tensor, torch.Tensor):
                return
            total[kind] += counter(module, tensor)
            layers[kind] += 1

        return inner

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook("conv", _conv_macs)))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(hook("linear", _linear_macs)))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(*[torch.zeros(1, 3, height, width) for _ in range(frames)])
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return {
        "macs": total["conv"] + total["linear"],
        "by_kind": dict(total),
        "layers": dict(layers),
        "size": {"width": width, "height": height},
    }


def measure_families(cfg: Any, size: tuple[int, int]) -> list[dict[str, Any]]:
    """Parameters and MACs of each generator, on one frame of ``size``."""
    restoration = cfg.stage2.restoration
    rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        model = build_restorer(
            family,
            channels=restoration.channels,
            attention=restoration.attention,
            dropout=float(restoration.dropout),
        )
        measured = count_macs(model, size)
        rows.append(
            {
                "family": family,
                "parameters": count_parameters(model),
                "macs": measured["macs"],
                "macs_by_kind": measured["by_kind"],
                "layers": measured["layers"],
                "in_budget": True,
                "note": "generator, the object the 5 percent claim is about",
            }
        )
    return rows


def measure_discriminator(cfg: Any, size: tuple[int, int]) -> dict[str, Any]:
    """The GAN's discriminator, which is deliberately outside the capacity budget."""
    discriminator_cfg = cfg.stage2.restoration.discriminator
    model = build_discriminator(
        channels=discriminator_cfg.channels, layers=discriminator_cfg.layers
    )
    measured = count_macs(model, size, frames=2)
    return {
        "family": "gan discriminator",
        "parameters": count_parameters(model, trainable_only=False),
        "macs": measured["macs"],
        "macs_by_kind": measured["by_kind"],
        "layers": measured["layers"],
        "in_budget": False,
        "note": "training device, thrown away after training; outside the 5 percent claim",
    }


def published_arms() -> list[dict[str, Any]]:
    """The two published arms by parameter count, from the weights spec.

    Not measured here: their MACs would need the architectures built, and the two are not
    part of a capacity-matched comparison anyway. The count is the number the repository
    already records beside each weight file, so it is quoted rather than re-derived.
    """
    rows: list[dict[str, Any]] = []
    for family in ("zero_dce", "retinexformer"):
        spec = EXTERNAL_WEIGHTS[family]
        rows.append(
            {
                "family": family,
                "parameters": int(spec.parameters),
                "macs": None,
                "in_budget": False,
                "note": f"published weights, {spec.filename}; parameter count from src/external.py",
            }
        )
    return rows


def spread(values: Sequence[int]) -> float:
    """``(max - min) / min`` over a set of counts, the spread the budget check uses."""
    counts = [value for value in values if value is not None]
    smallest, largest = min(counts), max(counts)
    return (largest - smallest) / smallest


def capacity_markdown(
    rows: Sequence[dict[str, Any]],
    budget: dict[str, Any],
    macs_spread: float,
    tolerance: float,
    size: tuple[int, int],
    holds: bool,
) -> str:
    """The table, the claim, and the sentence that says whether it holds."""
    width, height = size
    lines: list[str] = []
    lines.append("# Capacity of the three families, in parameters and in MACs")
    lines.append("")
    lines.append(
        f"One frame at **{width}x{height}** (the working size), batch 1, float32, counting "
        "convolutions and linear layers only. Parameters are trainable parameters. "
        "FLOPs are 2 x MACs."
    )
    lines.append("")
    lines.append(
        "| family | parameters | MACs per frame | GFLOPs per frame | in the budget | note |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for row in rows:
        macs = "-" if row.get("macs") is None else f"{row['macs']:,}"
        gflops = "-" if row.get("macs") is None else f"{2 * row['macs'] / 1e9:.3f}"
        lines.append(
            f"| `{row['family']}` | {row['parameters']:,} | {macs} | {gflops} | "
            f"{'yes' if row.get('in_budget') else 'no'} | {row.get('note', '')} |"
        )
    lines.append("")
    lines.append("## Does the claim hold")
    lines.append("")
    counts = ", ".join(f"{name} {count:,}" for name, count in sorted(budget["counts"].items()))
    lines.append(
        f"**Parameters.** {counts}. The spread is **{budget['spread']:.2%}** against a "
        f"tolerance of **{tolerance:.0%}**, so the parameter claim "
        f"{'holds' if budget['within_tolerance'] else 'does not hold'}."
    )
    lines.append("")
    lines.append(
        f"**MACs.** The spread over the same three generators is **{macs_spread:.2%}**. "
        "It is not zero because the VAE's latent head is a 1x1 convolution with twice the "
        "output channels, and it is the only place the three families differ. "
        + (
            "It is inside the same tolerance, so the claim holds in compute as well as in "
            "parameters."
            if macs_spread <= tolerance
            else "It is outside the same tolerance: the parameter claim holds and the compute "
            "claim does not, and the paper has to say which of the two it is making."
        )
    )
    lines.append("")
    if holds:
        lines.append(
            f"**Verdict.** Capacity is matched within {tolerance:.0%} on both measurements, "
            "so a difference between the families cannot be attributed to capacity."
        )
    else:
        lines.append(
            "**Verdict: the claim does not hold.** The table above is the evidence, not a "
            "claim: the spread is outside the tolerance on at least one of the two "
            "measurements, and the comparison is then partly a capacity comparison. Nothing "
            "in this project changes a model to make the number look better; the honest "
            "options are to report the families as capacity-matched in parameters only, or "
            "to change the backbone deliberately and re-run everything."
        )
    lines.append("")
    lines.append(
        "The GAN's discriminator is counted separately and is not in the budget: it is a "
        "training device that is thrown away, and it is the same for every seed of the GAN. "
        "The two published arms are listed by parameter count only, because they are "
        "reference methods and not part of a capacity-matched comparison."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Measure, write the table, and return a process exit code."""
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "capacity")
    logger = context.logger
    size = frame_size(args, cfg)
    tolerance = float(
        args.tolerance
        if args.tolerance is not None
        else cfg.stage2.restoration.param_tolerance
    )
    logger.info("counting at %dx%d, tolerance %.1f%%", size[0], size[1], tolerance * 100)

    rows = measure_families(cfg, size)
    discriminator = measure_discriminator(cfg, size)
    counts = {row["family"]: int(row["parameters"]) for row in rows}
    try:
        budget = check_parameter_budget(counts, tolerance)
    except ParameterBudgetError as exc:
        # The table still gets written: a reader needs the numbers that failed, not a
        # traceback. The verdict below says so in words.
        budget = {
            "counts": dict(counts),
            "min": min(counts.values()),
            "max": max(counts.values()),
            "spread": spread(list(counts.values())),
            "tolerance": tolerance,
            "within_tolerance": False,
            "error": str(exc),
        }
        logger.error("%s", exc)
    macs_spread = spread([int(row["macs"]) for row in rows])
    holds = bool(budget["within_tolerance"]) and macs_spread <= tolerance

    table_rows = rows + [discriminator] + published_arms()
    for row in table_rows:
        logger.info(
            "%-20s %12s params  %14s MACs",
            row["family"],
            f"{row['parameters']:,}",
            "-" if row.get("macs") is None else f"{row['macs']:,}",
        )
    logger.info(
        "parameter spread %.2f%%, MAC spread %.2f%%, tolerance %.1f%% -> %s",
        budget["spread"] * 100,
        macs_spread * 100,
        tolerance * 100,
        "holds" if holds else "DOES NOT HOLD",
    )

    payload = {
        "stage": "capacity",
        "size": {"width": size[0], "height": size[1]},
        "counted": "convolutions and linear layers, batch 1; FLOPs = 2 x MACs",
        "tolerance": tolerance,
        "families": rows,
        "discriminator": discriminator,
        "published_arms": published_arms(),
        "budget": budget,
        "macs_spread": macs_spread,
        "claim_holds": holds,
    }
    write_json(context.run_dir / "capacity.json", payload)
    _write_csv(context.run_dir / "capacity.csv", table_rows)
    write_text(
        context.run_dir / "capacity.md",
        capacity_markdown(table_rows, budget, macs_spread, tolerance, size, holds),
    )
    finish_run(
        context,
        {
            "claim_holds": holds,
            "parameter_spread": budget["spread"],
            "macs_spread": macs_spread,
            "tolerance": tolerance,
        },
        ok=holds,
    )
    if not holds:
        logger.error(
            "the capacity claim does not hold at a tolerance of %.1f%%; see capacity.md. "
            "Nothing was changed to make it hold.",
            tolerance * 100,
        )
        return 1
    return 0


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """The table as a CSV, in the columns the markdown shows, written atomically."""
    import pandas as pd

    table = pd.DataFrame(
        [
            {
                "family": row["family"],
                "parameters": int(row["parameters"]),
                "macs": "" if row.get("macs") is None else int(row["macs"]),
                "flops": "" if row.get("macs") is None else 2 * int(row["macs"]),
                "in_budget": bool(row.get("in_budget")),
                "note": row.get("note", ""),
            }
            for row in rows
        ],
        columns=["family", "parameters", "macs", "flops", "in_budget", "note"],
    )
    write_frame_csv(table, path)


if __name__ == "__main__":
    sys.exit(main())
