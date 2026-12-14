#!/usr/bin/env python
"""Write the 440 / 45 split of the 485 LOL training pairs, once.

The split is a deterministic function of the sorted stem list and a fixed seed, so
this script is reproducible rather than arbitrary: running it again on the same
data produces a byte-identical file. The file it writes
(``configs/lol_split_440_45.json``) is committed, which is what lets a reader
check which 45 pairs were held out without running anything.

``eval15`` is not in this file on purpose: it is the test set, it is scored once
per trained model by ``scripts/evaluate_stage2.py``, and it is never used for a
decision during training.

Examples
--------
    python scripts/make_lol_split.py                      # rewrite the committed file
    python scripts/make_lol_split.py --check              # verify it still matches the data
    python scripts/make_lol_split.py --val-count 60       # a different split
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, read_config  # noqa: E402
from src.data.datamodule import _list_images  # noqa: E402
from src.data.lol_split import check_split_document, build_split, describe_split, load_split_file, write_split_file  # noqa: E402
from src.logging_utils import get_logger  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage2.yaml"))
    parser.add_argument("--val-count", type=int, default=None, help="pairs to hold out (default: 45)")
    parser.add_argument(
        "--out", type=Path, default=None, help="where to write (default: the configured split file)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare the committed file with the data on disk instead of rewriting it",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    logger = get_logger("lol-split")
    data = cfg.stage2.restoration.data

    directory = cfg.paths.lol_root / data.train_split / "low"
    try:
        stems = [path.stem for path in _list_images(directory)]
    except FileNotFoundError:
        print(
            f"error: no LOL pairs at {directory}. Run scripts/download_data.py first, or point "
            "paths.data_root at the downloaded data with --override.",
            file=sys.stderr,
        )
        return 2
    logger.info("%d pairs in %s", len(stems), directory)

    target = args.out or (cfg.project_root / data.split_file)
    val_count = args.val_count if args.val_count is not None else data.val_count
    split = build_split(stems, val_count=val_count, seed=data.split_seed)
    summary = describe_split(split, "file" if target.is_file() else "generated")

    if args.check:
        if not target.is_file():
            logger.error("%s does not exist; run this script without --check", target)
            return 1
        document = load_split_file(target)
        problems = check_split_document(
            document, stems, val_count=val_count, seed=data.split_seed
        )
        if problems:
            for problem in problems:
                logger.error("%s: %s", target, problem)
                print(f"FAIL {target}: {problem}")
            return 1
        logger.info(
            "%s matches the data: %d train, %d validation, fingerprint %s",
            target,
            len(document["train"]),
            len(document["val"]),
            document.get("fingerprint"),
        )
        # The same line on stdout as well as in the log. The notebook cell shows
        # stdout, and the fingerprint is the one number that says which split a run
        # used: a log line nobody can see is how a mismatch had to be inferred from
        # an exit code.
        print(
            f"{target} matches the data: {len(document['train'])} train, "
            f"{len(document['val'])} validation, fingerprint {document.get('fingerprint')}"
        )
        return 0

    write_split_file(target, split)
    logger.info("wrote %s", target)
    logger.info("  %d train, %d validation, seed %d", len(split.train), len(split.val), split.seed)
    logger.info("  fingerprint %s", summary["fingerprint"])
    logger.info("  eval15 is not in this file: it is the test set")
    print(
        f"wrote {target}: {len(split.train)} train, {len(split.val)} validation, "
        f"seed {split.seed}, fingerprint {summary['fingerprint']}"
    )
    print("eval15 is not in this file: it is the test set")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
