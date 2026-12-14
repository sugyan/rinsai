from dataclasses import replace

import numpy as np
import pytest

from rinsai_train.features import halfkp
from rinsai_train.network import ACTIVATION_MAX, forward
from tests.support import random_network


def test_a_network_written_here_evaluates_alike_in_the_engine(small_records, evaluated):
    """Every position of the small shard, through a random network
    `rinsai_train.network` wrote, against `Network::evaluate` reading the same
    file: exact integers, at a shape whose three widths differ and at
    256x2-32-32.

    ⚠️ The network is what makes this able to fail, so what it reaches is
    asserted: every layer has activations strictly inside its clip, and some
    negative outputs leave a remainder when scaled.

    Sabotage: writing the second hidden layer's weights transposed turned both
    shapes red; so did flooring the scaled output."""
    network, centipawns, _, _ = evaluated
    passed = forward(
        network,
        halfkp(small_records, 0),
        halfkp(small_records, 1),
        small_records.side_to_move,
    )
    np.testing.assert_array_equal(passed.centipawns, centipawns)

    for name in ("input", "first", "second"):
        layer = getattr(passed, name)
        inside = (layer > 0) & (layer < ACTIVATION_MAX)
        assert inside.mean() > 0.25, f"{name}: {inside.mean():.2f} inside the clip"
    numerator, denominator = network.scale
    remainder = (passed.raw < 0) & (passed.raw * numerator % denominator != 0)
    assert remainder.any(), "no negative output that rounding can tell apart"
    assert len(np.unique(centipawns)) > len(centipawns) // 2, "the network ties positions"


def test_to_bytes_refuses_rather_than_converts():
    """Catches `to_bytes` converting what it should refuse: a weight array of a
    wider type, and an output bias that is not an integer.

    Sabotage: dropping the dtype comparison turned this red; so did dropping
    the output bias's check."""
    network = random_network(1, 8, 4, 4)
    with pytest.raises(ValueError, match="block 3"):
        replace(network, h1_weights=network.h1_weights.astype(np.int16)).to_bytes()
    with pytest.raises(TypeError, match="output bias"):
        replace(network, out_bias=0.5).to_bytes()
