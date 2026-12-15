"""The batch order is a function of (seed, epoch), so a resumed run is the same run.

``RandomSampler`` hands the next permutation to whichever epoch asks first, so a run
resumed at epoch 60 used to draw the order epoch 1 drew. That is not a cosmetic
difference: the optimiser sees the same frames in another sequence, and two runs of one
seed - one interrupted, one not - stop being the same run. These tests pin the order to
the two numbers a checkpoint actually stores.
"""

from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.data.datamodule import build_lol_loader, epoch_seed, set_loader_epoch
from src.data.synthetic import build_synthetic_lol

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stage2.yaml"


def _config(tmp_path: Path):
    data_root = tmp_path / "data"
    build_synthetic_lol(
        data_root / "raw" / "lol" / "lol_dataset", train_pairs=6, val_pairs=3, size=(96, 64)
    )
    return load_config(
        CONFIG,
        [
            f"paths.data_root={data_root}",
            "device=cpu",
            "num_workers=0",
            "stage2.restoration.batch=2",
            "stage2.restoration.data.split_file=\"\"",
            "stage2.restoration.data.val_count=2",
        ],
    )


def _order(loader, epoch: int) -> list[str]:
    """The frame names one epoch hands out, in order."""
    set_loader_epoch(loader, epoch)
    return [name for batch in loader for name in batch["name"]]


def test_a_resumed_epoch_draws_the_order_the_uninterrupted_run_drew(tmp_path: Path) -> None:
    config = _config(tmp_path)
    uninterrupted = build_lol_loader(config, "our485", batch_size=2, image_size=32, shuffle=True)
    reached = {epoch: _order(uninterrupted, epoch) for epoch in (1, 2, 3)}

    # A session that died after epoch 2 comes back as a fresh loader and asks for epoch 3.
    resumed = build_lol_loader(config, "our485", batch_size=2, image_size=32, shuffle=True)
    assert _order(resumed, 3) == reached[3], (
        "a resumed run drew a different order from the uninterrupted run of the same seed"
    )


def test_the_order_moves_between_epochs(tmp_path: Path) -> None:
    config = _config(tmp_path)
    loader = build_lol_loader(config, "our485", batch_size=2, image_size=32, shuffle=True)
    orders = [_order(loader, epoch) for epoch in (1, 2, 3)]
    assert len({tuple(order) for order in orders}) > 1, (
        "every epoch drew the same order, so the shuffle is not keyed on the epoch"
    )


def test_the_order_covers_every_pair_once(tmp_path: Path) -> None:
    config = _config(tmp_path)
    loader = build_lol_loader(config, "our485", batch_size=2, image_size=32, shuffle=True)
    order = _order(loader, 1)
    assert sorted(order) == sorted(loader.dataset.stems)


def test_two_seeds_draw_different_orders(tmp_path: Path) -> None:
    config = _config(tmp_path)
    first = build_lol_loader(config, "our485", batch_size=2, image_size=32, shuffle=True, seed=0)
    second = build_lol_loader(config, "our485", batch_size=2, image_size=32, shuffle=True, seed=1)
    assert _order(first, 1) != _order(second, 1)


def test_epoch_seed_separates_its_inputs() -> None:
    assert epoch_seed(0, 0) != epoch_seed(0, 1) != epoch_seed(1, 0)
    assert epoch_seed(2, 100) == epoch_seed(2, 100)


def test_the_worker_seeder_survives_being_sent_to_a_spawned_worker() -> None:
    """Windows starts loader workers with ``spawn``, so ``worker_init_fn`` has to be picklable.

    Under ``fork`` the function is inherited and nothing is pickled, which is why a Linux test
    suite never saw this: a closure raises ``Can't pickle local object`` on the machine this
    project runs on, at the first batch of a run with ``num_workers: 2``.
    """
    import pickle
    import random

    from src.data.datamodule import _worker_init

    seeder = _worker_init(7)
    restored = pickle.loads(pickle.dumps(seeder))
    restored(3)

    # Same seed arithmetic as before the change: run seed plus worker id.
    random.seed(7 + 3)
    expected = random.random()
    restored(3)
    assert random.random() == expected
