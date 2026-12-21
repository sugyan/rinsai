"""The network file, laid out as the table in `rinsai-nnue`'s `network.rs`
lays it out, and the integer forward pass the engine reads it with."""

import operator
import struct
from dataclasses import dataclass

import numpy as np

from rinsai_train.features import INPUT_DIM, MAX_ACTIVE

MAGIC = b"RINSAINN"
VERSION = 1
HALFKP = 1
ACTIVATION_MAX = 127
WEIGHT_SHIFT = 6
MAX_L1 = 2048
MAX_HIDDEN = 128
I16_MAX = 2**15 - 1
I32_MAX = 2**31 - 1
I32_MIN = -(2**31)


@dataclass
class Network:
    """A network as the file stores it: each array in the file's type."""

    scale: tuple[int, int]
    """Centipawns per output unit, as a numerator and a denominator."""
    ft_bias: np.ndarray
    """int16 (l1,)"""
    ft_weights: np.ndarray
    """int16 (INPUT_DIM, l1): each input's column."""
    h1_bias: np.ndarray
    """int32 (l2,)"""
    h1_weights: np.ndarray
    """int8 (l2, 2 * l1): each output's row, the side to move's half first."""
    h2_bias: np.ndarray
    """int32 (l3,)"""
    h2_weights: np.ndarray
    """int8 (l3, l2)"""
    out_bias: int
    out_weights: np.ndarray
    """int8 (l3,)"""

    def to_bytes(self) -> bytes:
        """The file. Refuses an array of another type or shape, an output bias
        that is not an integer, or a scale term that is not one or is past i32,
        rather than converting it, which would wrap or truncate a value
        silently; and refuses a network the engine's loader refuses, for the
        loader's reason in its words."""
        file = self._file()
        reason = self._refusal()
        if reason is not None:
            raise ValueError(reason)
        return file

    def _file(self) -> bytes:
        """The file, without the loader's checks: `to_bytes`, and the tests
        that hand the engine a network past them."""
        if not isinstance(self.out_bias, int | np.integer):
            raise TypeError(f"output bias {self.out_bias!r} is not an integer")
        l1, l2, l3 = len(self.ft_bias), len(self.h1_bias), len(self.h2_bias)
        blocks = [
            (self.ft_bias, np.int16, (l1,)),
            (self.ft_weights, np.int16, (INPUT_DIM, l1)),
            (self.h1_bias, np.int32, (l2,)),
            (self.h1_weights, np.int8, (l2, 2 * l1)),
            (self.h2_bias, np.int32, (l3,)),
            (self.h2_weights, np.int8, (l3, l2)),
            (np.array([self.out_bias], dtype=np.int32), np.int32, (1,)),
            (self.out_weights, np.int8, (l3,)),
        ]
        for i, (array, dtype, shape) in enumerate(blocks):
            if array.dtype != dtype or array.shape != shape:
                raise ValueError(f"block {i} is {array.dtype} {array.shape}, not {shape}")
        scale = self._scale()
        header = MAGIC + struct.pack("<6I2i", VERSION, HALFKP, INPUT_DIM, l1, l2, l3, *scale)
        little = (np.ascontiguousarray(a, np.dtype(t).newbyteorder("<")) for a, t, _ in blocks)
        return header + b"".join(array.tobytes() for array in little)

    def _scale(self) -> tuple[int, int]:
        """The scale's terms as Python integers, which do not wrap. Refuses a
        term that is not an integer, or that the header's i32 cannot hold."""
        try:
            numerator, denominator = map(operator.index, self.scale)
        except TypeError:
            raise TypeError(f"scale {self.scale!r} is not two integers") from None
        if not (I32_MIN <= numerator <= I32_MAX and I32_MIN <= denominator <= I32_MAX):
            raise ValueError(f"scale {numerator}/{denominator}: a term past i32")
        return numerator, denominator

    def _refusal(self) -> str | None:
        """Why the engine's loader refuses this network, in its words, or None.
        The checks run in the loader's order."""
        widths = [("l1", len(self.ft_bias), MAX_L1)]
        widths += [("l2", len(self.h1_bias), MAX_HIDDEN), ("l3", len(self.h2_bias), MAX_HIDDEN)]
        for layer, size, most in widths:
            if not 1 <= size <= most:
                return f"{layer} is {size} wide; it must be 1 to {most}"
        numerator, denominator = self._scale()
        if numerator <= 0 or denominator <= 0:
            return f"scale {numerator}/{denominator}: both must be positive"

        weights = self.ft_weights
        widest = np.maximum(
            weights.max(axis=0).astype(np.int64), -weights.min(axis=0).astype(np.int64)
        )
        over = np.abs(self.ft_bias.astype(np.int64)) + MAX_ACTIVE * widest > I16_MAX
        if over.any():
            return (
                f"feature transformer output {over.argmax()}: "
                f"|bias| + {MAX_ACTIVE} × the widest |weight| passes i16"
            )

        def reach(bias: np.ndarray, weights: np.ndarray) -> np.ndarray:
            magnitude = np.abs(weights.astype(np.int64)).sum(axis=-1)
            return np.abs(bias.astype(np.int64)) + ACTIVATION_MAX * magnitude

        layers = [
            ("first hidden layer", self.h1_bias, self.h1_weights),
            ("second hidden layer", self.h2_bias, self.h2_weights),
            ("output layer", np.array([self.out_bias]), self.out_weights[None, :]),
        ]
        for name, bias, weights in layers:
            over = reach(bias, weights) > I32_MAX
            if over.any():
                return (
                    f"{name} output {over.argmax()}: "
                    f"|bias| + {ACTIVATION_MAX} × Σ|weight| passes i32"
                )
        raw = int(reach(np.array([self.out_bias]), self.out_weights[None, :])[0])
        if raw * numerator // denominator > I32_MAX:
            return "the output's bound passes i32 once scaled to centipawns"
        return None


@dataclass
class Forward:
    """One forward pass, with what each layer reached."""

    input: np.ndarray
    """(n, 2 * l1): the clipped accumulator, the side to move's half first."""
    first: np.ndarray
    """(n, l2): the first hidden layer, clipped."""
    second: np.ndarray
    """(n, l3): the second hidden layer, clipped."""
    raw: np.ndarray
    """(n,): output units."""
    centipawns: np.ndarray
    """(n,): `raw` scaled, rounded toward zero."""


def forward(
    network: Network, black: np.ndarray, white: np.ndarray, side_to_move: np.ndarray
) -> Forward:
    """Evaluates positions from their active inputs in Black's view and in
    White's, (n, k) each, for the side to move (0 Black, 1 White). Refuses an
    input outside `0..INPUT_DIM`.

    Agrees with the engine on a network its loader accepts."""
    views = (np.asarray(black), np.asarray(white))
    if any(((view < 0) | (view >= INPUT_DIM)).any() for view in views):
        raise ValueError(f"an input outside 0..{INPUT_DIM}")
    accumulator = np.stack(
        [
            network.ft_bias.astype(np.int32) + network.ft_weights[view].sum(axis=1, dtype=np.int32)
            for view in views
        ],
        axis=1,
    )
    if ((accumulator < -(2**15)) | (accumulator >= 2**15)).any():
        raise ValueError("an accumulator outside i16")
    white_to_move = np.asarray(side_to_move).astype(bool)[:, None]
    ours = np.where(white_to_move, accumulator[:, 1], accumulator[:, 0])
    theirs = np.where(white_to_move, accumulator[:, 0], accumulator[:, 1])
    x = np.clip(np.concatenate([ours, theirs], axis=1), 0, ACTIVATION_MAX).astype(np.int64)

    def hidden(x: np.ndarray, bias: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return np.clip((x @ weights.T.astype(np.int64) + bias) >> WEIGHT_SHIFT, 0, ACTIVATION_MAX)

    first = hidden(x, network.h1_bias, network.h1_weights)
    second = hidden(first, network.h2_bias, network.h2_weights)
    raw = second @ network.out_weights.astype(np.int64) + network.out_bias
    numerator, denominator = network.scale
    scaled = raw * numerator
    centipawns = np.sign(scaled) * (np.abs(scaled) // denominator)
    return Forward(input=x, first=first, second=second, raw=raw, centipawns=centipawns)
