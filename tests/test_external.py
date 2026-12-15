"""The two external arms have to prove themselves before they may produce a row.

The audit's rule is one sentence: a row from an unvalidated adapter is the exact
failure mode this project spent a day finding, so no row is emitted until the
adapter passes four validations. Each one is a way the arm could produce a
plausible number from the wrong computation:

1. **frame-level equality** with the method's own reference implementation on the
   fixed frame in ``tests/fixtures/external_frame.png``, inside a stated tolerance.
   This is the test that catches a wrong output tensor, a wrong pad/crop, or the
   four-step Zero-DCE image instead of the eight-step one.
2. **a range and shape assertion that raises.** A 0-255 frame handed to a network
   that expects 0-1 still returns an image; every number after it is wrong and
   none of them looks wrong.
3. **determinism**, two passes bit for bit on the CPU, because a row that cannot be
   reproduced cannot be reported.
4. **a frame that is not a multiple of eight, and a frame above the tiling core**,
   so the padding and the tiling agree with the single pass instead of shifting an
   edge.

Everything here is synthetic and tiny: seeded weights (never the published files,
which are downloaded at run time), a 96x64 fixture frame, and a small
Retinexformer architecture for the equality tests. The published weights are
verified by :func:`src.external.fetch_weights` against a size and a sha256, which
the tests below exercise against a ``file://`` URL so they need no network.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.external import (
    EXTERNAL_WEIGHTS,
    RETINEXFORMER_ARCH,
    RETINEXFORMER_WEIGHTS,
    ZERO_DCE_WEIGHTS,
    ExternalWeights,
    ExternalWeightsError,
    RetinexformerAdapter,
    ZeroDCEAdapter,
    build_external,
    check_frame,
    fetch_weights,
    reference_retinexformer,
    reference_zero_dce,
)
from src.models import build_restorer
from src.models.unet import RestorerOutput
from src.stage3 import RestorerTransform
from src.vendor.zero_dce_model import enhance_net_nopool

ROOT = Path(__file__).resolve().parents[1]
FRAME_PATH = ROOT / "tests" / "fixtures" / "external_frame.png"
#: A frame whose sides are not multiples of eight. The even-sized one divides by eight, so it
#: never reaches the wrapper's padding path - which is how both published arms came to be fed
#: a padded frame their own recipes do not use, with every check still green.
FRAME_PATH_ODD = ROOT / "tests" / "fixtures" / "external_frame_odd.png"
VENDOR_DIR = ROOT / "src" / "vendor"

#: The vendored files are the upstream files, byte for byte. If someone edits one
#: to make it fit, the reference implementation stops being a reference, and this
#: is the test that says so.
VENDORED = {
    "zero_dce_model.py": "8adcc8b73b5bfdb1b6e5a16e672c59a7f8f664ee21aafc3eea44bb316d4b97f8",
    "retinexformer_arch.py": "1567c89d55285a3c1a4d4ca33f288b1fd98dc6b6bbdf971eda02d745f9087631",
}

#: A small Retinexformer for the CPU tests. The published architecture
#: (:data:`RETINEXFORMER_ARCH`) is asserted separately; running 1.6 M parameters
#: with whole-frame attention on every test would make the suite unusable, and the
#: properties under test (pad, crop, range, determinism) do not depend on width.
TEST_ARCH = {"n_feat": 8, "stage": 1, "num_blocks": (1, 1, 1)}


# ---------------------------------------------------------------------------
# the fixed frame and the reference recipes
# ---------------------------------------------------------------------------


def fixed_frame_rgb(path: Path = FRAME_PATH) -> np.ndarray:
    """The fixed frame, as the RGB ``uint8`` array a baseline reads."""
    array = np.asarray(Image.open(path).convert("RGB"))
    if path == FRAME_PATH:
        assert array.shape == (64, 96, 3) and array.dtype == np.uint8
    else:
        assert array.shape == (37, 53, 3) and array.dtype == np.uint8
    return array


def fixed_frame_bgr(path: Path = FRAME_PATH) -> np.ndarray:
    """The same frame the way the detector path hands it to a restorer."""
    return np.ascontiguousarray(fixed_frame_rgb(path)[:, :, ::-1])


def fixed_frame_tensor(path: Path = FRAME_PATH) -> torch.Tensor:
    """The fixed frame as a ``[1, 3, H, W]`` RGB batch in ``[0, 1]``."""
    array = fixed_frame_rgb(path).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()


def zero_dce_reference(frame: torch.Tensor, weights: Path) -> torch.Tensor:
    """Zero-DCE as its own repository runs it, from ``src.external``.

    The recipe lives in the module rather than here so that
    ``scripts/validate_external.py`` checks the adapter against the same code this
    suite does, on the real published weights.
    """
    return reference_zero_dce(frame, weights)


def retinexformer_reference(frame: torch.Tensor, weights: Path) -> torch.Tensor:
    """Retinexformer as its own test script runs it, with the small test network."""
    return reference_retinexformer(frame, weights, arch=TEST_ARCH)


# ---------------------------------------------------------------------------
# seeded weights, so the tests need no download
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def zero_dce_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A deterministic Zero-DCE checkpoint with the published layout."""
    directory = tmp_path_factory.mktemp("weights-zero-dce")
    torch.manual_seed(20261213)
    net = enhance_net_nopool()
    path = directory / "Epoch99.pth"
    torch.save(net.state_dict(), path)
    return path


@pytest.fixture(scope="module")
def retinexformer_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A deterministic Retinexformer checkpoint in the published wrapper."""
    from src.vendor.retinexformer_arch import RetinexFormer

    directory = tmp_path_factory.mktemp("weights-retinexformer")
    torch.manual_seed(20261213)
    net = RetinexFormer(
        in_channels=3,
        out_channels=3,
        n_feat=TEST_ARCH["n_feat"],
        stage=TEST_ARCH["stage"],
        num_blocks=list(TEST_ARCH["num_blocks"]),
    )
    path = directory / "LOL_v1.pth"
    torch.save({"params": net.state_dict()}, path)
    return path


@pytest.fixture(scope="module")
def zero_dce(zero_dce_weights: Path) -> ZeroDCEAdapter:
    return ZeroDCEAdapter(zero_dce_weights)


@pytest.fixture(scope="module")
def retinexformer(retinexformer_weights: Path) -> RetinexformerAdapter:
    return RetinexformerAdapter(retinexformer_weights, **TEST_ARCH)


ADAPTER_FIXTURES = ("zero_dce", "retinexformer")


def adapter_named(name: str, request: pytest.FixtureRequest):
    return request.getfixturevalue(name)


# ---------------------------------------------------------------------------
# validation 1: frame-level equality with the reference implementation
# ---------------------------------------------------------------------------


def test_zero_dce_matches_the_reference_implementation_on_the_fixed_frame(
    zero_dce: ZeroDCEAdapter, zero_dce_weights: Path
) -> None:
    frame = fixed_frame_tensor()
    reference = zero_dce_reference(frame, zero_dce_weights)
    with torch.no_grad():
        restored = zero_dce(frame).restored
    difference = float((restored - reference).abs().max())
    # 1e-6 in float32 on values in [0, 1] is rounding, not a different computation.
    assert difference <= 1e-6, f"adapter differs from the reference by {difference:.3e}"


def test_retinexformer_matches_the_reference_implementation_on_the_fixed_frame(
    retinexformer: RetinexformerAdapter, retinexformer_weights: Path
) -> None:
    frame = fixed_frame_tensor()
    reference = retinexformer_reference(frame, retinexformer_weights)
    with torch.no_grad():
        restored = retinexformer(frame).restored
    difference = float((restored - reference).abs().max())
    # Looser than Zero-DCE: the attention normalisation sums over the padded frame,
    # so a different order of summation moves the last digits and nothing else.
    assert difference <= 1e-5, f"adapter differs from the reference by {difference:.3e}"


def test_zero_dce_returns_the_eight_step_image_not_the_four_step_one(
    zero_dce: ZeroDCEAdapter,
) -> None:
    """The vendored forward returns both; the four-step one is a plausible wrong row."""
    frame = fixed_frame_tensor()
    with torch.no_grad():
        four_steps, eight_steps, _ = zero_dce.net(frame)
        restored = zero_dce(frame).restored
    assert torch.allclose(restored, eight_steps.clamp(0.0, 1.0), atol=1e-6)
    assert not torch.allclose(restored, four_steps.clamp(0.0, 1.0), atol=1e-3)


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
@pytest.mark.parametrize("frame_path", [FRAME_PATH, FRAME_PATH_ODD], ids=["even", "odd"])
def test_the_transform_and_the_adapter_agree_about_channel_order(
    name: str, frame_path: Path, request: pytest.FixtureRequest
) -> None:
    """A BGR/RGB swap changes every detection number and raises nothing.

    The frame goes in as the detector path hands it over (BGR ``uint8``), comes
    back the same way, and is compared against the reference computed in RGB. If
    either side of the boundary swapped channels, this is where it shows.
    """
    adapter = adapter_named(name, request)
    weights = {
        "zero_dce": request.getfixturevalue("zero_dce_weights"),
        "retinexformer": request.getfixturevalue("retinexformer_weights"),
    }[name]
    reference = (
        zero_dce_reference(fixed_frame_tensor(frame_path), weights)
        if name == "zero_dce"
        else retinexformer_reference(fixed_frame_tensor(frame_path), weights)
    )
    restored = RestorerTransform(adapter, "cpu", amp=False)(fixed_frame_bgr(frame_path))
    assert restored.shape == fixed_frame_bgr(frame_path).shape and restored.dtype == np.uint8
    expected = np.rint(reference[0].permute(1, 2, 0).numpy() * 255.0).astype(np.int16)
    expected_bgr = expected[:, :, ::-1]
    # One level, because the two sides round independently: the adapter rounds once
    # in RestorerTransform, the reference is rounded here.
    assert int(np.abs(restored.astype(np.int16) - expected_bgr).max()) <= 1


def test_a_published_arm_is_not_padded_to_the_in_house_multiple(
    zero_dce: ZeroDCEAdapter,
) -> None:
    """The wrapper pads an in-house backbone's frame to a multiple of eight, and only that.

    Padding a published arm gives it up to seven pixels of reflected content its authors never
    fed it - 0.109 of the range at the edge of a 37x53 frame - so the arm is no longer the
    published method. The in-house path keeps the padding because its backbones downsample by
    eight; this checks both sides of that line on the same frame.
    """
    from src.external import ExternalRestorer
    from src.models.unet import RestorerOutput

    seen: dict[str, tuple[int, int]] = {}

    class Recorder(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> RestorerOutput:
            seen["in_house"] = (int(x.shape[-2]), int(x.shape[-1]))
            return RestorerOutput(restored=x)

    frame = fixed_frame_bgr(FRAME_PATH_ODD)
    RestorerTransform(Recorder(), "cpu", amp=False)(frame)
    assert seen["in_house"] == (40, 56), "an in-house backbone's frame is padded to a multiple of 8"

    class RecordingAdapter(ExternalRestorer):
        FAMILY = "zero_dce"
        WEIGHTS = zero_dce.WEIGHTS

        def _build(self, **options):
            return zero_dce.net

        def forward(self, x):
            seen["external"] = (int(x.shape[-2]), int(x.shape[-1]))
            return zero_dce(x)

    RestorerTransform(RecordingAdapter(zero_dce.weights_path), "cpu", amp=False)(frame)
    assert seen["external"] == (37, 53), "a published arm gets the frame its recipe expects"


# ---------------------------------------------------------------------------
# validation 2: range and shape assertions that raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_an_unscaled_frame_raises_instead_of_being_clipped(
    name: str, request: pytest.FixtureRequest
) -> None:
    adapter = adapter_named(name, request)
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        adapter(fixed_frame_tensor() * 255.0)


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_a_frame_with_the_wrong_shape_raises(name: str, request: pytest.FixtureRequest) -> None:
    adapter = adapter_named(name, request)
    with pytest.raises(ValueError, match="expected a"):
        adapter(torch.rand(3, 64, 96))
    with pytest.raises(ValueError, match="3 RGB channels"):
        adapter(torch.rand(1, 4, 64, 96))


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_a_uint8_frame_raises_and_says_what_to_do(
    name: str, request: pytest.FixtureRequest
) -> None:
    adapter = adapter_named(name, request)
    frame = torch.from_numpy(np.array(fixed_frame_rgb())).permute(2, 0, 1).unsqueeze(0)
    assert frame.dtype == torch.uint8
    with pytest.raises(ValueError, match="divide by 255"):
        adapter(frame)


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_a_non_tensor_raises_a_type_error(name: str, request: pytest.FixtureRequest) -> None:
    adapter = adapter_named(name, request)
    with pytest.raises(TypeError, match="expected a torch tensor"):
        adapter(fixed_frame_rgb())


def test_the_input_check_names_the_family_that_refused_it() -> None:
    with pytest.raises(ValueError, match="retinexformer: frame values"):
        check_frame(torch.full((1, 3, 8, 8), 2.0), "retinexformer")


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_the_output_keeps_the_frame_shape_and_stays_in_range(
    name: str, request: pytest.FixtureRequest
) -> None:
    adapter = adapter_named(name, request)
    frame = fixed_frame_tensor()
    with torch.no_grad():
        output = adapter(frame)
    assert isinstance(output, RestorerOutput)
    assert output.restored.shape == frame.shape
    assert output.restored.dtype == torch.float32
    assert float(output.restored.min()) >= 0.0 and float(output.restored.max()) <= 1.0
    assert output.mu is None and output.logvar is None


# ---------------------------------------------------------------------------
# validation 3: determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_two_passes_are_bit_identical(name: str, request: pytest.FixtureRequest) -> None:
    adapter = adapter_named(name, request)
    frame = fixed_frame_tensor()
    with torch.no_grad():
        first = adapter(frame).restored
        second = adapter(frame).restored
    assert torch.equal(first, second), f"{name} is not deterministic on the CPU"


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_two_runs_of_the_transform_are_bit_identical(
    name: str, request: pytest.FixtureRequest
) -> None:
    adapter = adapter_named(name, request)
    frame = fixed_frame_bgr()
    first = RestorerTransform(adapter, "cpu", amp=False)(frame)
    second = RestorerTransform(adapter, "cpu", amp=False)(frame)
    assert np.array_equal(first, second)


# ---------------------------------------------------------------------------
# validation 4: sizes that are not a multiple of eight, and above the tile core
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ADAPTER_FIXTURES)
def test_a_frame_that_is_not_a_multiple_of_eight_keeps_its_size(
    name: str, request: pytest.FixtureRequest
) -> None:
    adapter = adapter_named(name, request)
    frame = torch.rand(1, 3, 37, 53, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        restored = adapter(frame).restored
    assert restored.shape == frame.shape
    assert bool(torch.isfinite(restored).all())

    # The same frame the way Stage 3 hands it over: uint8 BGR, restored, cropped back.
    image = np.random.default_rng(3).integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    out = RestorerTransform(adapter, "cpu", amp=False)(image)
    assert out.shape == image.shape and out.dtype == np.uint8


def test_zero_dce_tiles_a_frame_above_the_tile_core_the_way_a_single_pass_does(
    zero_dce: ZeroDCEAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seven 3x3 convolutions have a receptive field the margin covers.

    The tile core is shrunk to 64 px so the frame is above it without a 1000 px
    frame on the CPU; the property is the same one a real frame exercises.
    """
    import src.stage3 as stage3

    monkeypatch.setattr(stage3, "TILE_CORE", 64)
    monkeypatch.setattr(stage3, "TILE_MARGIN", 32)
    image = np.random.default_rng(4).integers(0, 200, size=(150, 210, 3), dtype=np.uint8)
    single = RestorerTransform(zero_dce, "cpu", amp=False, max_pixels=0)(image)
    tiled_transform = RestorerTransform(zero_dce, "cpu", amp=False, max_pixels=1)
    tiled = tiled_transform(image)
    assert tiled_transform.tiled == 1
    assert tiled.shape == single.shape == image.shape
    difference = int(np.abs(single.astype(np.int16) - tiled.astype(np.int16)).max())
    assert difference <= 1, f"tiling moved a pixel by {difference} levels"


def test_retinexformer_refuses_to_be_tiled_instead_of_measuring_something_else(
    retinexformer: RetinexformerAdapter,
) -> None:
    """Whole-frame attention makes a tile a different problem, not a cheaper one."""
    import src.stage3 as stage3

    assert retinexformer.GLOBAL_CONTEXT is True
    image = np.random.default_rng(5).integers(0, 200, size=(64, 64, 3), dtype=np.uint8)
    transform = RestorerTransform(retinexformer, "cpu", amp=False, max_pixels=1)
    with pytest.raises(ValueError, match="whole frame at once"):
        transform(image)
    # And with tiling off, the same frame goes through and keeps its geometry.
    restored = RestorerTransform(retinexformer, "cpu", amp=False, max_pixels=0)(image)
    assert restored.shape == image.shape
    assert stage3.TILE_CORE > 0


def test_the_in_house_families_are_still_tileable() -> None:
    """The guard must not have narrowed the three families it was not written for."""
    for family in ("ae", "vae", "gan"):
        assert getattr(build_restorer(family), "GLOBAL_CONTEXT", False) is False


# ---------------------------------------------------------------------------
# the weights: pinned provenance, verified download
# ---------------------------------------------------------------------------


def test_the_vendored_sources_are_the_upstream_files() -> None:
    for name, expected in VENDORED.items():
        digest = hashlib.sha256((VENDOR_DIR / name).read_bytes()).hexdigest()
        assert digest == expected, f"{name} is not the upstream file it claims to be"


def test_every_weight_url_is_pinned_to_a_commit_or_revision() -> None:
    for spec in EXTERNAL_WEIGHTS.values():
        assert "/master/" not in spec.url and "/main/" not in spec.url, spec.url
        assert len(spec.sha256) == 64
        int(spec.sha256, 16)
        assert spec.byte_size > 0


def test_the_zero_dce_architecture_matches_the_published_parameter_count() -> None:
    assert sum(p.numel() for p in enhance_net_nopool().parameters()) == ZERO_DCE_WEIGHTS.parameters


def test_the_retinexformer_architecture_matches_the_published_parameter_count() -> None:
    """A typo in the arch block would load the checkpoint into the wrong network."""
    from src.vendor.retinexformer_arch import RetinexFormer

    model = RetinexFormer(
        in_channels=3,
        out_channels=3,
        n_feat=RETINEXFORMER_ARCH["n_feat"],
        stage=RETINEXFORMER_ARCH["stage"],
        num_blocks=list(RETINEXFORMER_ARCH["num_blocks"]),
    )
    assert sum(p.numel() for p in model.parameters()) == RETINEXFORMER_WEIGHTS.parameters


def _spec_for(source: Path, *, filename: str = "tiny.pth") -> ExternalWeights:
    data = source.read_bytes()
    return ExternalWeights(
        family="zero_dce",
        filename=filename,
        url=source.as_uri(),
        byte_size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        parameters=0,
        licence="test",
        source="test",
    )


def test_a_verified_file_is_cached_and_not_downloaded_twice(tmp_path: Path) -> None:
    source = tmp_path / "source.pth"
    source.write_bytes(b"weights" * 1024)
    cache = tmp_path / "cache"
    spec = _spec_for(source)

    first = fetch_weights(spec, cache)
    assert first.read_bytes() == source.read_bytes()

    def refuse(*args, **kwargs):  # pragma: no cover - only runs if it downloads again
        raise AssertionError("a verified file in the cache must not be downloaded again")

    assert fetch_weights(spec, cache, opener=refuse) == first


def test_a_wrong_digest_is_refused_and_nothing_is_cached(tmp_path: Path) -> None:
    source = tmp_path / "source.pth"
    source.write_bytes(b"weights" * 1024)
    spec = _spec_for(source)
    wrong = ExternalWeights(
        family=spec.family,
        filename="wrong.pth",
        url=spec.url,
        byte_size=spec.byte_size,
        sha256="0" * 64,
        parameters=0,
        licence="test",
        source="test",
    )
    cache = tmp_path / "cache"
    with pytest.raises(ExternalWeightsError, match="sha256"):
        fetch_weights(wrong, cache)
    assert list(cache.iterdir()) == []


def test_a_short_download_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "source.pth"
    source.write_bytes(b"weights" * 1024)
    spec = _spec_for(source)
    short = ExternalWeights(
        family=spec.family,
        filename="short.pth",
        url=spec.url,
        byte_size=spec.byte_size + 1,
        sha256=spec.sha256,
        parameters=0,
        licence="test",
        source="test",
    )
    cache = tmp_path / "cache"
    with pytest.raises(ExternalWeightsError, match="expected"):
        fetch_weights(short, cache)
    assert list(cache.iterdir()) == []


def test_a_corrupt_file_in_the_cache_is_replaced_not_served(tmp_path: Path) -> None:
    source = tmp_path / "source.pth"
    source.write_bytes(b"weights" * 1024)
    cache = tmp_path / "cache"
    cache.mkdir()
    spec = _spec_for(source)
    (cache / spec.filename).write_bytes(b"truncated")
    fetched = fetch_weights(spec, cache)
    assert fetched.read_bytes() == source.read_bytes()


def test_an_interrupted_download_leaves_no_partial_file(tmp_path: Path) -> None:
    source = tmp_path / "source.pth"
    source.write_bytes(b"weights" * 1024)
    spec = _spec_for(source)
    cache = tmp_path / "cache"

    def explode(url, timeout=None):
        raise OSError("connection reset")

    with pytest.raises(OSError, match="connection reset"):
        fetch_weights(spec, cache, opener=explode)
    assert list(cache.iterdir()) == []


def test_an_unknown_family_is_a_key_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="unknown external family"):
        build_external("zero_dce_v2", weights_path=tmp_path / "nope.pth")


def test_the_adapter_loads_a_checkpoint_strictly(
    zero_dce_weights: Path, tmp_path: Path
) -> None:
    """A checkpoint with one tensor missing must fail, not leave a random layer."""
    state = torch.load(zero_dce_weights, map_location="cpu", weights_only=True)
    del state["e_conv7.bias"]
    broken = tmp_path / "broken.pth"
    torch.save(state, broken)
    with pytest.raises(RuntimeError, match="e_conv7.bias"):
        ZeroDCEAdapter(broken)
