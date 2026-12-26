"""The network in floating point, which training moves, and its quantization
into the network `rinsai_train.network` writes.

An activation here runs from 0.0 to 1.0 where the file's runs from 0 to
`ACTIVATION_MAX`, and the output is a logit.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from rinsai_train.features import INPUT_DIM, MAX_ACTIVE
from rinsai_train.network import ACTIVATION_MAX, I16_MAX, I32_MAX, WEIGHT_SHIFT, Network

WEIGHT_SCALE = 1 << WEIGHT_SHIFT
SUM_SCALE = ACTIVATION_MAX * WEIGHT_SCALE
WEIGHT_MIN = np.iinfo(np.int8).min / WEIGHT_SCALE
WEIGHT_MAX = np.iinfo(np.int8).max / WEIGHT_SCALE
ACCUMULATOR_MAX = (I16_MAX - (1 + MAX_ACTIVE) / 2) / ACTIVATION_MAX
# The most a hidden or output layer's sum may reach, as the loader bounds it.
SUM_MAX = I32_MAX / SUM_SCALE


@dataclass
class Layers:
    """One forward pass, with what each layer reached, as
    `rinsai_train.network.Forward` holds it but in this module's units."""

    input: torch.Tensor
    """(n, 2 * l1): the clipped accumulator, the side to move's half first."""
    first: torch.Tensor
    """(n, l2)"""
    second: torch.Tensor
    """(n, l3)"""
    logit: torch.Tensor
    """(n,)"""


class Model(nn.Module):
    """HalfKP into `l1` per view, then `l2`, `l3` and one output."""

    def __init__(self, l1: int, l2: int, l3: int):
        super().__init__()
        self.ft = nn.EmbeddingBag(INPUT_DIM, l1, mode="sum")
        self.ft_bias = nn.Parameter(torch.full((l1,), 0.5))
        self.h1 = nn.Linear(2 * l1, l2)
        self.h2 = nn.Linear(l2, l3)
        self.out = nn.Linear(l3, 1)
        with torch.no_grad():
            self.ft.weight.normal_(0.0, 0.01)

    def layers(
        self, black: torch.Tensor, white: torch.Tensor, side_to_move: torch.Tensor
    ) -> Layers:
        """Evaluates positions from their active inputs in Black's view and in
        White's, (n, k) each, for the side to move (0 Black, 1 White)."""
        views = (self.ft(black) + self.ft_bias, self.ft(white) + self.ft_bias)
        white_to_move = side_to_move.bool()[:, None]
        ours = torch.where(white_to_move, views[1], views[0])
        theirs = torch.where(white_to_move, views[0], views[1])
        x = torch.cat([ours, theirs], dim=1).clamp(0.0, 1.0)
        first = self.h1(x).clamp(0.0, 1.0)
        second = self.h2(first).clamp(0.0, 1.0)
        return Layers(input=x, first=first, second=second, logit=self.out(second)[:, 0])

    def quantized_layers(
        self, black: torch.Tensor, white: torch.Tensor, side_to_move: torch.Tensor
    ) -> Layers:
        """`layers` as the network `quantize` makes reaches them, each rounding
        and each hidden layer's floor passing its gradient straight through.

        ⚠️ Exact while every sum stays within float32's whole numbers, 2**24."""

        def steps(values: torch.Tensor, unit: int) -> torch.Tensor:
            # Rounded in float64, as `quantize` rounds: float32 can tip a
            # value near halfway to the other side.
            rounded = torch.round(values.detach().double() * unit).to(values.dtype)
            scaled = values * unit
            return scaled + (rounded - scaled).detach()

        def floor(values: torch.Tensor) -> torch.Tensor:
            return values + (torch.floor(values) - values).detach()

        table, bias = steps(self.ft.weight, ACTIVATION_MAX), steps(self.ft_bias, ACTIVATION_MAX)
        views = [
            functional.embedding_bag(view, table, mode="sum") + bias for view in (black, white)
        ]
        white_to_move = side_to_move.bool()[:, None]
        ours = torch.where(white_to_move, views[1], views[0])
        theirs = torch.where(white_to_move, views[0], views[1])
        x = torch.cat([ours, theirs], dim=1).clamp(0, ACTIVATION_MAX)

        def hidden(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
            weight, bias = steps(layer.weight, WEIGHT_SCALE), steps(layer.bias, SUM_SCALE)
            return floor((x @ weight.T + bias) / WEIGHT_SCALE).clamp(0, ACTIVATION_MAX)

        first = hidden(x, self.h1)
        second = hidden(first, self.h2)
        weight, bias = steps(self.out.weight, WEIGHT_SCALE), steps(self.out.bias, SUM_SCALE)
        raw = (second @ weight.T + bias)[:, 0]
        return Layers(
            input=x / ACTIVATION_MAX,
            first=first / ACTIVATION_MAX,
            second=second / ACTIVATION_MAX,
            logit=raw / SUM_SCALE,
        )

    def forward(
        self,
        black: torch.Tensor,
        white: torch.Tensor,
        side_to_move: torch.Tensor,
        quantized: bool = False,
    ) -> torch.Tensor:
        """The logits `layers` reaches, or `quantized_layers` if `quantized`."""
        layers = self.quantized_layers if quantized else self.layers
        return layers(black, white, side_to_move).logit

    @torch.no_grad()
    def clip_(self) -> None:
        """Clamps every hidden and output weight to what `int8` holds at
        `WEIGHT_SCALE` a unit, and each of those layers' biases to what its sum
        bound leaves with every weight at the widest; and each feature
        transformer output's bias, then its weights; so that `quantize` and the
        loader take them."""
        for layer in (self.h1, self.h2, self.out):
            layer.weight.clamp_(WEIGHT_MIN, WEIGHT_MAX)
            room = SUM_MAX + WEIGHT_MIN * layer.in_features
            layer.bias.clamp_(-room, room)
        bias = self.ft_bias.clamp_(-ACCUMULATOR_MAX, ACCUMULATOR_MAX)
        widest = (ACCUMULATOR_MAX - bias.abs()) / MAX_ACTIVE
        self.ft.weight.clamp_(-widest, widest)


def quantize(model: Model, scale: int) -> Network:
    """`model` as the file stores it, each value rounded to its nearest step,
    with `scale` centipawns per unit of logit. Refuses a value that is not
    finite or rounds past its type, rather than converting it."""

    def fixed(name: str, values: torch.Tensor, steps: int, dtype) -> np.ndarray:
        rounded = torch.round(values.detach().cpu().double() * steps).numpy()
        if not np.isfinite(rounded).all():
            raise ValueError(f"{name}: {(~np.isfinite(rounded)).sum()} not finite")
        info = np.iinfo(dtype)
        outside = (rounded < info.min) | (rounded > info.max)
        if outside.any():
            raise ValueError(f"{name}: {outside.sum()} past {info.dtype} at {steps} a unit")
        return rounded.astype(dtype)

    return Network(
        scale=(scale, SUM_SCALE),
        ft_bias=fixed("ft_bias", model.ft_bias, ACTIVATION_MAX, np.int16),
        ft_weights=fixed("ft_weights", model.ft.weight, ACTIVATION_MAX, np.int16),
        h1_bias=fixed("h1_bias", model.h1.bias, SUM_SCALE, np.int32),
        h1_weights=fixed("h1_weights", model.h1.weight, WEIGHT_SCALE, np.int8),
        h2_bias=fixed("h2_bias", model.h2.bias, SUM_SCALE, np.int32),
        h2_weights=fixed("h2_weights", model.h2.weight, WEIGHT_SCALE, np.int8),
        out_bias=int(fixed("out_bias", model.out.bias, SUM_SCALE, np.int32)[0]),
        out_weights=fixed("out_weights", model.out.weight[0], WEIGHT_SCALE, np.int8),
    )
