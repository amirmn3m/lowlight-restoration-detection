"""Train one tiny run and print a hash of its weights and its history.

Run as a separate process by ``tests/test_determinism.py``. Two invocations of this
script, in two fresh interpreters, must print the same hash, which is the only way to
prove that nothing in the process (a hash seed, an unseeded RNG, a global) is leaking
into the numbers.

    python tests/determinism_child.py <data-root> <run-dir>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.synthetic import build_synthetic_lol  # noqa: E402
from src.logging_utils import get_logger  # noqa: E402
from src.train import _Trainer  # noqa: E402

CONFIG = ROOT / "configs" / "stage2.yaml"


def state_hash(model: torch.nn.Module) -> str:
    """A hash over every parameter and buffer, in name order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main(argv: list[str]) -> int:
    data_root = Path(argv[1])
    run_dir = Path(argv[2])
    build_synthetic_lol(data_root / "raw" / "lol" / "lol_dataset", train_pairs=6, val_pairs=3, size=(96, 64))
    cfg = load_config(
        CONFIG,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.eval_batch=2",
            "stage2.restoration.data.patch_size=64",
            "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=2",
            "stage2.restoration.preview_images=0",
            "stage2.restoration.epochs=2",
            "stage2.restoration.loss.perceptual_pretrained=false",
            "stage2.restoration.eval_lpips=false",
        ],
    )
    trainer = _Trainer("ae", 0, cfg, get_logger("determinism"), run_dir, epochs=2, limit_batches=2)
    trainer.run()
    print(json.dumps({
        "state": state_hash(trainer.model),
        "history": trainer.state.history,
        "determinism": trainer.describe()["determinism"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
