"""The environment record has to name what is actually installed.

The record used to list ``opencv-python`` and nothing else, so every Colab and Kaggle run wrote
"not installed" for OpenCV while measuring the quality axis with ``opencv-contrib-python-headless``.
A metadata file that is wrong about its own environment reads as a fact, which is worse than
having no field at all.
"""

from __future__ import annotations

from importlib import metadata

import pytest

from src.runtime import OPENCV_DISTRIBUTIONS, package_versions


def installed_opencv() -> list[str]:
    """Which of the four distributions is actually installed here."""
    present = []
    for name in OPENCV_DISTRIBUTIONS:
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        present.append(name)
    return present


def test_the_opencv_record_names_the_distribution_that_is_installed() -> None:
    versions = package_versions()
    assert "opencv" in versions
    present = installed_opencv()
    if not present:
        assert versions["opencv"] == "not installed"
        return
    assert any(name in versions["opencv"] for name in present), (
        f"package_versions recorded {versions['opencv']!r} while {present} is installed"
    )


def test_the_opencv_record_carries_a_version_with_the_name() -> None:
    versions = package_versions()
    if versions["opencv"] == "not installed":
        pytest.skip("no OpenCV distribution in this environment")
    version, _, distribution = versions["opencv"].partition(" (")
    assert version and distribution.endswith(")"), versions["opencv"]
    assert distribution.strip("()") in OPENCV_DISTRIBUTIONS


def test_the_contrib_headless_build_is_probed_first() -> None:
    """The order matters: it is the build the Colab and Kaggle requirements install."""
    assert OPENCV_DISTRIBUTIONS[0] == "opencv-contrib-python-headless"
