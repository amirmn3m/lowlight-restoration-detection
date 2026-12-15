#!/usr/bin/env python
"""Run the four validations against the real published weights.

``tests/test_external.py`` proves the adapters against seeded weights on the CPU,
which is what the suite can do offline. This script does the same four checks with
the checkpoints a Stage 3 row is actually measured with, because "the adapter is
right" and "the adapter is right with *these* weights" are two claims and only the
second one produces a number:

1. frame-level equality with the method's own reference implementation on
   ``tests/fixtures/external_frame.png``, inside the stated tolerance;
2. range and shape assertions that raise rather than clipping silently;
3. determinism: two passes agree bit for bit;
4. a frame that is not a multiple of eight, and the tiling behaviour of this arm.

The weights are downloaded into the cache and verified by size and sha256 before
anything is measured; the licence each one is used under is printed with it.

    python scripts/validate_external.py                      # both arms, CPU
    python scripts/validate_external.py --family zero_dce
    python scripts/validate_external.py --device cuda --cache-dir /content/weights

Exit status is 0 when every check passes and 1 when any of them fails, so it can
gate a session: an external row that has not passed this has no business in the
table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.external import (  # noqa: E402
    EXTERNAL_FAMILIES,
    EXTERNAL_WEIGHTS,
    build_external,
    fetch_weights,
    reference_retinexformer,
    reference_zero_dce,
)
from src.stage3 import RestorerTransform  # noqa: E402

#: The frames the equality check runs on. Two, because one is not enough: the even-sized frame
#: divides by eight, so the path where a frame is padded before the forward never runs on it,
#: and that is exactly how the arms came to be measured with padding their authors do not use.
FRAME_PATHS = (
    ROOT / "tests" / "fixtures" / "external_frame.png",
    ROOT / "tests" / "fixtures" / "external_frame_odd.png",
)
FRAME_PATH = FRAME_PATHS[0]

#: The tolerance each adapter's docstring states.
TOLERANCE = {"zero_dce": 1e-6, "retinexformer": 1e-5}


def fixed_frame_rgb(path: Path = FRAME_PATH) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def fixed_frame_tensor(path: Path = FRAME_PATH) -> torch.Tensor:
    array = fixed_frame_rgb(path).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()


def reference(family: str, frame: torch.Tensor, weights: Path) -> torch.Tensor:
    if family == "zero_dce":
        return reference_zero_dce(frame, weights)
    return reference_retinexformer(frame, weights)


def check_equality(family: str, model, weights: Path) -> tuple[bool, str]:
    """The adapter against the method's own recipe, on both fixtures.

    The adapter alone is checked here; the wrapper around it is checked by
    :func:`check_transform`, which is what catches a frame the wrapper reshapes before the
    adapter ever sees it.
    """
    tolerance = TOLERANCE[family]
    notes: list[str] = []
    ok = True
    for path in FRAME_PATHS:
        frame = fixed_frame_tensor(path)
        with torch.inference_mode():
            restored = model(frame).restored
        expected = reference(family, frame, weights)
        difference = float((restored - expected).abs().max())
        ok = ok and difference <= tolerance
        notes.append(
            f"{path.stem} {tuple(frame.shape[-2:])}: max |adapter - reference| = "
            f"{difference:.3e}"
        )
    return ok, f"{'; '.join(notes)} (tolerance {tolerance:.0e})"


def check_transform(family: str, model, weights: Path) -> tuple[bool, str]:
    """The whole pixel path the rows use, against the adapter on the frame it was given.

    ``RestorerTransform`` pads an in-house backbone's frame to a multiple of eight. It must
    not do that to a published arm: the arm's own recipe is the reference, so the wrapper's
    output has to be the adapter's output rounded to ``uint8`` and back, on a frame whose
    sides are not multiples of eight.
    """
    frame = fixed_frame_tensor(FRAME_PATHS[1])
    with torch.inference_mode():
        expected = model(frame).restored.clamp(0.0, 1.0)[0]
    expected_uint8 = (
        expected.permute(1, 2, 0).mul(255.0).round().clamp(0, 255).to(torch.uint8).numpy()
    )
    image = fixed_frame_rgb(FRAME_PATHS[1])[:, :, ::-1]  # the wrapper takes BGR
    restored = RestorerTransform(model, "cpu", amp=False, max_pixels=0)(image)
    difference = int(np.abs(restored.astype(np.int16) - expected_uint8[:, :, ::-1].astype(np.int16)).max())
    ok = difference <= 1
    return ok, (
        f"wrapper vs adapter on {tuple(frame.shape[-2:])}: max |difference| = {difference} "
        "of 255 (1 allows the rounding order)"
    )


def check_assertions(model) -> tuple[bool, str]:
    failures: list[str] = []
    cases = {
        "a 0-255 frame": (fixed_frame_tensor() * 255.0, ValueError),
        "a 3-D frame": (torch.rand(3, 64, 96), ValueError),
        "a four-channel frame": (torch.rand(1, 4, 64, 96), ValueError),
    }
    for name, (frame, expected) in cases.items():
        try:
            model(frame)
        except expected:
            continue
        except Exception as error:  # noqa: BLE001 - report what it did instead
            failures.append(f"{name} raised {type(error).__name__}, expected {expected.__name__}")
        else:
            failures.append(f"{name} was accepted")
    if failures:
        return False, "; ".join(failures)
    return True, "0-255, 3-D and 4-channel frames all raise"


def check_determinism(model) -> tuple[bool, str]:
    frame = fixed_frame_tensor()
    with torch.inference_mode():
        first = model(frame).restored.clone()
        second = model(frame).restored.clone()
    ok = bool(torch.equal(first, second))
    return ok, ("two passes are bit identical" if ok else "two passes differ")


def check_sizes(family: str, model, monkeypatch_core: int) -> tuple[bool, str]:
    """An odd size, and a frame above the tile core."""
    notes: list[str] = []

    frame = torch.rand(1, 3, 37, 53, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        restored = model(frame).restored
    if tuple(restored.shape) != tuple(frame.shape):
        return False, f"37x53 came back as {tuple(restored.shape)}"
    notes.append("37x53 keeps its size")

    import src.stage3 as stage3

    previous = (stage3.TILE_CORE, stage3.TILE_MARGIN)
    stage3.TILE_CORE, stage3.TILE_MARGIN = monkeypatch_core, monkeypatch_core // 2
    try:
        image = np.random.default_rng(4).integers(0, 200, size=(150, 210, 3), dtype=np.uint8)
        single = RestorerTransform(model, "cpu", amp=False, max_pixels=0)(image)
        if getattr(model, "GLOBAL_CONTEXT", False):
            transform = RestorerTransform(model, "cpu", amp=False, max_pixels=1)
            try:
                transform(image)
            except ValueError:
                notes.append(
                    f"tiling refused at TILE_CORE={monkeypatch_core} (whole-frame attention); "
                    "a frame above the real tile core needs one full-frame pass"
                )
                return True, "; ".join(notes)
            return False, "a global-context restorer was tiled instead of refused"
        tiled_transform = RestorerTransform(model, "cpu", amp=False, max_pixels=1)
        tiled = tiled_transform(image)
        if tiled_transform.tiled != 1:
            return False, "the tiled path was not taken"
        difference = int(np.abs(single.astype(np.int16) - tiled.astype(np.int16)).max())
        notes.append(
            f"150x210 above TILE_CORE={monkeypatch_core}: tiled vs single pass differ by "
            f"{difference} level(s) of 255"
        )
        return difference <= 1, "; ".join(notes)
    finally:
        stage3.TILE_CORE, stage3.TILE_MARGIN = previous


def validate(family: str, args: argparse.Namespace) -> bool:
    spec = EXTERNAL_WEIGHTS[family]
    print(f"\n=== {family} ===")
    weights = fetch_weights(spec, args.cache_dir)
    print(f"weights        : {weights.name}, {weights.stat().st_size:,} B")
    print(f"sha256         : {spec.sha256}")
    print(f"source         : {spec.url}")
    print(f"licence        : {spec.licence}")

    model = build_external(
        family, weights_path=weights, device=None if args.device == "cpu" else args.device
    )
    print(f"parameters     : {model.parameter_count:,} (published {spec.parameters:,})")
    if model.parameter_count != spec.parameters:
        print("FAIL           : the built network is not the published one")
        return False
    if args.device != "cpu":
        model.to("cpu")

    results: list[tuple[str, bool, str]] = []
    results.append(("equality", *check_equality(family, model, weights)))
    # The wrapper is where the extra padding lived, so it is checked on its own rather than
    # inferred from the adapter's equality: the adapter was always right.
    results.append(("pixel path", *check_transform(family, model, weights)))
    results.append(("assertions", *check_assertions(model)))
    results.append(("determinism", *check_determinism(model)))
    results.append(("sizes", *check_sizes(family, model, args.tile_core)))

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}           : {name}: {detail}")
    return all(ok for _, ok, _ in results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--family", default="all", choices=[*EXTERNAL_FAMILIES, "all"], help="which arm to check"
    )
    parser.add_argument("--cache-dir", default=None, help="where the weights live")
    parser.add_argument("--device", default="cpu", help="cpu or cuda; the checks run on the CPU")
    parser.add_argument(
        "--tile-core",
        type=int,
        default=64,
        help="tile core used for the size check, in px (64 keeps the check cheap on a CPU)",
    )
    args = parser.parse_args(argv)

    families = list(EXTERNAL_FAMILIES) if args.family == "all" else [args.family]
    verdicts = {family: validate(family, args) for family in families}
    print("")
    for family, ok in verdicts.items():
        print(f"{family:<16} {'VALIDATED' if ok else 'NOT VALIDATED'}")
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
