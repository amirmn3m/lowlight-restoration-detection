"""Exponential moving average of a model's weights.

Why it is here: a restoration network's last epochs wander by a few hundredths of
a dB, and the weights of the best epoch are not necessarily the weights that
would score best on a new image. Averaging the weights over the last few hundred
steps is the cheapest way to smooth that out, and it is what the reported
checkpoint is built from when ``stage2.restoration.optimizer.ema`` is on.

Two details that matter in practice:

* Batch-norm running statistics are **averaged** with the same decay as the
  weights, and integer counters such as ``num_batches_tracked`` are copied. The
  average is the choice that matches the weights it is paired with: the averaged
  model describes a point on the recent trajectory, and copying the statistics of
  the single latest step would give it a different model's normalisation. The
  rigorous version is a recalibration pass over the training split with the
  averaged weights, which this class does not do, and an averaged variance is not
  the variance of the average - it is the same heuristic the running statistics
  themselves already are.
* Early in training the average is dominated by the initial random weights, so
  the decay is ramped in over the first few hundred updates. Without the ramp the
  first epochs' numbers look much worse than the model actually is.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn

__all__ = ["ModelEMA"]


class ModelEMA:
    """A slowly moving copy of a model.

    Args:
        model: The model to track. Its current weights seed the average.
        decay: Target decay, e.g. 0.999. The effective decay ramps up to it.
        ramp_updates: Number of updates over which the decay reaches ``decay``.
            The default is about eight epochs of the configured 485 pairs at batch
            8; a longer ramp leaves the first third of a run reporting something
            close to the initial weights.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, ramp_updates: int = 500) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        self.decay = float(decay)
        self.ramp_updates = max(int(ramp_updates), 1)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Fold the model's current weights into the average."""
        self.updates += 1
        decay = self.decay * (1.0 - math.exp(-self.updates / self.ramp_updates))
        model_state = model.state_dict()
        for name, value in self.module.state_dict().items():
            source = model_state[name]
            if value.dtype.is_floating_point:
                value.mul_(decay).add_(source.detach(), alpha=1.0 - decay)
            else:
                value.copy_(source)

    def copy_to(self, model: nn.Module) -> None:
        """Overwrite ``model``'s weights with the averaged ones."""
        model.load_state_dict(self.module.state_dict())

    def state_dict(self) -> dict:
        """Everything needed to resume the average."""
        return {"module": self.module.state_dict(), "decay": self.decay, "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        """Restore a :meth:`state_dict`."""
        self.module.load_state_dict(state["module"])
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
