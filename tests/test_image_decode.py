"""A decode failure names the file, wherever the image was being read.

The failure this prevents is silent in the way that costs hours: a truncated image in
a smoke tree made ``scripts/make_data_card.py`` die on the first read with a traceback
ending in ``OSError: Truncated File Read`` and no path in it, and the tree held 7,363
images. The fix is one helper (:mod:`src.imaging`) used by every caller, so these
tests pin the helper and then two of the callers that used to be blind: the paired
loader and the dataset verification, which must report a bad pair rather than crash
the walk.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.datamodule import LOLPairDataset
from src.data.synthetic import build_synthetic_lol
from src.data.verify import verify_lol
from src.imaging import ImageDecodeError, image_size, open_image, read_bgr


def _truncate(path: Path, keep: float = 0.5) -> Path:
    """Cut a file in half, which is what an interrupted download leaves behind."""
    data = path.read_bytes()
    assert len(data) > 200, "the fixture image is too small to truncate meaningfully"
    path.write_bytes(data[: int(len(data) * keep)])
    return path


def _pair_tree(root: Path, pairs: int = 3) -> Path:
    return build_synthetic_lol(root, train_pairs=pairs, val_pairs=2, size=(96, 64))


def test_a_truncated_image_names_its_path(tmp_path: Path) -> None:
    path = _truncate(_pair_tree(tmp_path / "data") / "our485" / "low" / "1.png")
    with pytest.raises(ImageDecodeError) as caught:
        open_image(path)
    message = str(caught.value)
    assert str(path) in message, message
    assert "truncated" in message.lower(), message


def test_a_file_that_is_not_an_image_names_its_path(tmp_path: Path) -> None:
    path = tmp_path / "not-an-image.png"
    path.write_bytes(b"this is not a png, it is a sentence about one")
    with pytest.raises(ImageDecodeError) as caught:
        open_image(path)
    assert str(path) in str(caught.value)


def test_a_missing_file_names_its_path(tmp_path: Path) -> None:
    path = tmp_path / "gone.png"
    with pytest.raises(ImageDecodeError) as caught:
        open_image(path)
    assert str(path) in str(caught.value)


def test_the_size_read_names_its_path(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    with pytest.raises(ImageDecodeError) as caught:
        image_size(path)
    assert str(path) in str(caught.value)


def test_the_opencv_read_names_its_path(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"\xff\xd8\xff" + b"\x00" * 64)
    with pytest.raises(ImageDecodeError) as caught:
        read_bgr(path)
    assert str(path) in str(caught.value)


def test_an_empty_file_is_refused_by_name(tmp_path: Path) -> None:
    path = tmp_path / "empty.jpg"
    path.write_bytes(b"")
    with pytest.raises(ImageDecodeError) as caught:
        read_bgr(path)
    assert str(path) in str(caught.value)


def test_the_paired_loader_names_the_broken_frame(tmp_path: Path) -> None:
    """The loader used to fail inside PIL, several frames from the path it came from."""
    root = _pair_tree(tmp_path / "data")
    broken = _truncate(root / "our485" / "low" / "1.png")
    dataset = LOLPairDataset(root, "our485", image_size=None, augment=False, seed=0)
    index = dataset.stems.index("1")
    with pytest.raises(ImageDecodeError) as caught:
        dataset[index]
    assert str(broken) in str(caught.value)


def test_verification_reports_the_broken_pair_instead_of_crashing(config) -> None:
    """The walk keeps going and the failing check carries the path.

    A verification step exists to report what is wrong with a dataset. A traceback
    out of the middle of it says only that something is wrong.
    """
    broken = _truncate(config.paths.lol_root / "our485" / "low" / "1.png")
    checks = verify_lol(config, logger=__import__("logging").getLogger("test"))
    readable = [check for check in checks if getattr(check, "name", "") == "lol.our485.readable"]
    assert readable, [getattr(check, "name", "?") for check in checks]
    check = readable[0]
    assert not getattr(check, "ok", True), check
    assert str(broken) in getattr(check, "detail", ""), getattr(check, "detail", "")
