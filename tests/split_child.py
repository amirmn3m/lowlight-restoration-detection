"""Build the 440/45 split in a fresh interpreter and print it as JSON.

Run as a separate process by ``tests/test_lol_split.py``. Two invocations of this
script, in two fresh interpreters with different hash seeds, must print the same
bytes: that is the only way to show the splitter depends on nothing in the process
that produced it - a hash order, a global RNG, an environment variable.

    python tests/split_child.py [split-file]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RestorationDataConfig  # noqa: E402
from src.data.lol_split import build_split, load_split_file  # noqa: E402

SPLIT_FILE = ROOT / RestorationDataConfig().split_file


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else SPLIT_FILE
    document = load_split_file(path)
    # The stems the file records are the stems the real run splits: the LOL release is
    # not numbered 1..485, so the file is the only record of them.
    stems = list(document["train"]) + list(document["val"])
    split = build_split(stems, seed=RestorationDataConfig().split_seed)
    print(
        json.dumps(
            {"train": list(split.train), "val": list(split.val), "fingerprint": split.fingerprint()},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
