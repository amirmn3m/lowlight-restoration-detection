#!/usr/bin/env python
"""Prove that the same seed gives the same weights on this machine.

Two short runs of the same family and seed, in this process, each hashing every
parameter and buffer afterwards, plus the epoch history with the clock column removed.
On a GPU this is the check that matters: it is the one that says whether the card and
the CUDA build really give reproducible kernels, rather than merely being asked to.

    python scripts/check_determinism.py                       # 2 epochs, GPU if present
    python scripts/check_determinism.py --family gan --epochs 3 --limit-batches 8

Exit status is 0 when both runs agree and 1 when they do not, so it can gate a session.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.cli import add_config_arguments, read_config  # noqa: E402
from src.logging_utils import get_logger  # noqa: E402
from src.train import FAMILIES, _Trainer  # noqa: E402


def state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def comparable(history: list[dict]) -> list[dict]:
    rows = []
    for row in history:
        rows.append({
            key: ("nan" if isinstance(value, float) and math.isnan(value) else value)
            for key, value in row.items()
            if key != "seconds"
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage2.yaml"))
    parser.add_argument("--family", default="ae", choices=FAMILIES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit-batches", type=int, default=8)
    args = parser.parse_args(argv)
    cfg = read_config(args)

    logger = get_logger("determinism-check")
    runs = []
    with tempfile.TemporaryDirectory() as temporary:
        for index in ("first", "second"):
            trainer = _Trainer(
                args.family, args.seed, cfg, logger, Path(temporary) / index,
                epochs=args.epochs, limit_batches=args.limit_batches,
            )
            trainer.run()
            runs.append((state_hash(trainer.model), comparable(trainer.state.history), trainer.describe()))

    first, second = runs
    print()
    print(f"device            : {first[2]['device']} ({first[2]['determinism']['device_name']})")
    print(f"torch / cuda      : {first[2]['determinism']['torch']} / {first[2]['determinism']['cuda']}")
    print(f"determinism state : {first[2]['determinism']}")
    print(f"weights  first    : {first[0]}")
    print(f"weights  second   : {second[0]}")
    print(f"history identical : {first[1] == second[1]}")
    ok = first[0] == second[0] and first[1] == second[1]
    print()
    if ok:
        print("PASS: the same seed gave the same weights and the same history on this machine.")
        return 0
    print("FAIL: two runs with the same seed differ. The first differing epoch row is printed above"
          " by history identical: False; check the determinism notes in RUN_STAGE2.md for the ops"
          " this hardware cannot make deterministic.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
