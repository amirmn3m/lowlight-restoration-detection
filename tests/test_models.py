"""The three generators, their shared backbone, and the PatchGAN.

What is asserted here is the claim the thesis rests on: one backbone, three
objectives, capacity held within 5 percent. A test that only checked the shapes
would let a family quietly gain a decoder and stop being comparable.
"""

from __future__ import annotations

import pytest
import torch

from src.models import (
    PatchDiscriminator,
    build_discriminator,
    build_restorer,
    count_parameters,
    parameter_table,
)
from src.models.blocks import SpatialAttention
from src.train import ParameterBudgetError, check_parameter_budget


def test_the_three_generators_are_within_five_percent_of_each_other() -> None:
    counts = parameter_table()
    assert set(counts) == {"ae", "vae", "gan"}
    spread = (max(counts.values()) - min(counts.values())) / min(counts.values())
    assert spread < 0.05, counts
    # The VAE is the one that differs: a mean map and a log-variance map instead
    # of one code map, and nothing else.
    assert counts["vae"] > counts["ae"]
    assert counts["gan"] == counts["ae"]


def test_parameter_budget_reports_the_spread_and_refuses_a_bad_one() -> None:
    summary = check_parameter_budget({"ae": 1000, "vae": 1040, "gan": 1000}, 0.05)
    assert summary["within_tolerance"] is True
    assert summary["spread"] == pytest.approx(0.04)

    with pytest.raises(ParameterBudgetError):
        check_parameter_budget({"ae": 1000, "vae": 1200, "gan": 1000}, 0.05)


@pytest.mark.parametrize("family", ["ae", "vae", "gan"])
def test_a_forward_pass_returns_a_frame_in_the_unit_range(family: str) -> None:
    model = build_restorer(family).eval()
    with torch.no_grad():
        output = model(torch.rand(2, 3, 64, 64))
    assert output.restored.shape == (2, 3, 64, 64)
    assert output.restored.min() >= 0.0
    assert output.restored.max() <= 1.0


def test_only_the_vae_returns_latent_statistics() -> None:
    batch = torch.rand(2, 3, 64, 64)
    assert build_restorer("vae").eval()(batch).mu is not None
    assert build_restorer("ae").eval()(batch).mu is None
    assert build_restorer("gan").eval()(batch).mu is None


def test_the_vae_samples_while_training_and_uses_the_mean_at_evaluation() -> None:
    model = build_restorer("vae")
    batch = torch.rand(2, 3, 64, 64)
    model.train()
    torch.manual_seed(0)
    first = model(batch).restored
    torch.manual_seed(1)
    second = model(batch).restored
    assert not torch.allclose(first, second), "training mode should sample the latent"

    model.eval()
    with torch.no_grad():
        third = model(batch).restored
        fourth = model(batch).restored
    assert torch.allclose(third, fourth), "evaluation must be deterministic"


def test_every_stage_carries_a_spatial_attention_block() -> None:
    model = build_restorer("ae", attention=True)
    blocks = [module for module in model.modules() if isinstance(module, SpatialAttention)]
    assert len(blocks) == 6, "three down stages and three up stages, one gate each"

    plain = build_restorer("ae", attention=False)
    assert not [module for module in plain.modules() if isinstance(module, SpatialAttention)]
    assert count_parameters(plain) < count_parameters(model)


def test_the_bottleneck_sits_at_an_eighth_of_the_input_resolution() -> None:
    model = build_restorer("ae").eval()
    with torch.no_grad():
        features = model.encode(torch.rand(1, 3, 64, 64))[1]
    assert features.shape[-2:] == (8, 8)
    assert features.shape[1] == 128


def test_a_backward_pass_reaches_every_generator_parameter() -> None:
    model = build_restorer("vae")
    output = model(torch.rand(2, 3, 64, 64))
    output.restored.mean().backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    assert not missing, f"these parameters never saw a gradient: {missing[:5]}"
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_the_discriminator_is_a_seventy_pixel_patchgan() -> None:
    discriminator = build_discriminator()
    assert isinstance(discriminator, PatchDiscriminator)
    assert discriminator.receptive_field == 70
    with torch.no_grad():
        score = discriminator(torch.rand(2, 3, 256, 256), torch.rand(2, 3, 256, 256))
    # One score per patch: a 256 px frame gives a 30x30 grid with this stack.
    assert score.shape == (2, 1, 30, 30)


def test_the_discriminator_is_conditional_on_the_low_light_frame() -> None:
    discriminator = build_discriminator().eval()
    low = torch.zeros(1, 3, 128, 128)
    candidate = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        with_low = discriminator(low, candidate)
        with_other_low = discriminator(torch.ones(1, 3, 128, 128), candidate)
    assert not torch.allclose(with_low, with_other_low), "the discriminator ignored its condition"


def test_an_unknown_family_is_refused() -> None:
    with pytest.raises(ValueError):
        build_restorer("diffusion")
    with pytest.raises(ValueError):
        build_restorer("ae", channels=(32, 64))


def test_the_three_families_start_from_the_same_shared_weights() -> None:
    """At one seed, every tensor the three families share must be identical.

    The VAE's latent head has twice the output channels and therefore draws twice
    as many random numbers. While that head was built on the global RNG, the draw
    shifted everything constructed after it, so the VAE's decoder started from
    different weights than the autoencoder's and the GAN's - a difference between
    families that has nothing to do with the objective they are meant to differ in.
    The sequence below is the trainer's: seed, build the three models for the
    parameter table, then build the one that trains.
    """
    from src.runtime import seed_everything

    states = {}
    for family in ("ae", "vae", "gan"):
        seed_everything(0)
        parameter_table(("ae", "vae", "gan"))
        states[family] = build_restorer(family).state_dict()

    for first, second in (("ae", "vae"), ("ae", "gan"), ("vae", "gan")):
        compared = 0
        for name, tensor in states[first].items():
            other = states[second].get(name)
            if other is None or other.shape != tensor.shape:
                continue
            compared += 1
            assert torch.equal(tensor, other), f"{first} and {second} disagree at {name}"
        assert compared > 100, f"only {compared} tensors compared between {first} and {second}"

    # The one thing that must still differ: the head that defines the family.
    assert states["ae"]["latent.weight"].shape != states["vae"]["latent.weight"].shape
