"""Build the ExDark membership in a fresh interpreter and print it as JSON.

Run as a separate process by ``tests/test_exclusions.py``. Two invocations of this
script, in two fresh interpreters with different hash seeds, must print the same
bytes: that is the only way to show that the split a run trains and measures on
depends on nothing in the process that produced it - a hash order, a filesystem
order, an environment variable.

The membership is the thing every count downstream rests on, and it is built here
the way the converter, the verifier and the data card build it: the official class
list, then the committed exclusions on top. The whole membership is printed, not a
summary of it, so a difference in one frame is visible.

    python tests/membership_child.py <classlist> <exclusions>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.exclusions import count_splits, split_membership  # noqa: E402


def main(argv: list[str]) -> int:
    classlist_path = Path(argv[1])
    exclusions_path = Path(argv[2])
    cfg = load_config(ROOT / "configs" / "stage1.yaml")
    kept, dropped = split_membership(
        classlist_path,
        cfg.data.split_map,
        Path("/"),
        str(exclusions_path),
    )
    # Sorted, so the digest is a fact about the membership and not about the order the
    # class list happens to be written in.
    lines = [f"{name}\t{kept[name]}" for name in sorted(kept)]
    print(
        json.dumps(
            {
                "sizes": count_splits(kept),
                "dropped": sorted(exclusion.image for exclusion in dropped),
                "digest": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
                "members": lines,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
