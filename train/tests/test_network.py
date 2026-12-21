import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rinsai_train.features import INPUT_DIM, MAX_ACTIVE, halfkp
from rinsai_train.network import (
    ACTIVATION_MAX,
    I16_MAX,
    I32_MAX,
    MAX_HIDDEN,
    Network,
    forward,
)
from tests.support import cargo_run, random_network

STARTPOS = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
ACCUMULATOR = f"|bias| + {MAX_ACTIVE} × the widest |weight| passes i16"
SUM = f"|bias| + {ACTIVATION_MAX} × Σ|weight| passes i32"
SCALED = "the output's bound passes i32 once scaled to centipawns"


def zero(l1: int, l2: int, l3: int) -> Network:
    """A network of zeros at scale 1/1."""
    return Network(
        scale=(1, 1),
        ft_bias=np.zeros(l1, np.int16),
        ft_weights=np.zeros((INPUT_DIM, l1), np.int16),
        h1_bias=np.zeros(l2, np.int32),
        h1_weights=np.zeros((l2, 2 * l1), np.int8),
        h2_bias=np.zeros(l3, np.int32),
        h2_weights=np.zeros((l3, l2), np.int8),
        out_bias=0,
        out_weights=np.zeros(l3, np.int8),
    )


def refusal(network: Network, path: Path) -> str | None:
    """Why `to_bytes` refuses `network`, asserted to be why `rinsai-nnue`'s
    `evaluate` example refuses its file; None when `to_bytes` writes it and
    the example evaluates a position with it."""
    try:
        network.to_bytes()
        ours = None
    except ValueError as e:
        ours = str(e)
    path.write_bytes(network._file())
    done = cargo_run(
        "rinsai-nnue", [str(path)], example="evaluate", stdin=f"{STARTPOS}\n", check=False
    )
    theirs = None
    if done.returncode != 0:
        prefix = f"evaluate: {path}: "
        assert done.stderr.startswith(prefix), done.stderr
        theirs = done.stderr.removeprefix(prefix).strip()
    assert ours == theirs
    return ours


def changed(network: Network, *changes) -> Network:
    """`network` after each of `changes`, in order."""
    for change in changes:
        change(network)
    return network


def test_a_network_written_here_evaluates_alike_in_the_engine(small_records, evaluated):
    """Every position of the small shard, through a random network
    `rinsai_train.network` wrote, against `Network::evaluate` reading the same
    file: exact integers, at each shape of `SHAPES`.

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


def test_to_bytes_checks_the_feature_transformer_in_place():
    """Catches `to_bytes` copying the feature transformer into a wider type
    to check its bound: the most memory it holds at once stays under three
    times the file.

    ⚠️ A copy shows only beside a block that is most of the file, so the
    feature transformer is asserted to be.

    Sabotage: taking the widest weight from the block widened to int64
    turned this red."""
    network = random_network(1, 8, 4, 4)
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        held, _ = tracemalloc.get_traced_memory()
        written = network.to_bytes()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started:
            tracemalloc.stop()
    assert network.ft_weights.nbytes > len(written) / 2
    assert peak - held < 3 * len(written)


def test_forward_refuses_an_input_the_engine_has_no_column_for():
    """Catches an input outside `0..INPUT_DIM`, in either view, let through:
    numpy reads -1, the features module's "no input", as the last input.

    Sabotage: dropping either bound turned this red; so did checking one view
    alone, either one."""
    network = random_network(1, 8, 4, 4)
    good = np.array([[0]])
    for bad in (np.array([[-1]]), np.array([[INPUT_DIM]])):
        for black, white in ((bad, good), (good, bad)):
            with pytest.raises(ValueError, match="outside"):
                forward(network, black, white, np.array([0]))


def test_the_accumulator_bound_is_the_engines(tmp_path):
    """Catches `to_bytes` writing a feature transformer the engine refuses,
    or refusing one it loads: a bias and a full set of the widest weight that
    reach `I16_MAX`, of either sign, load, one more on |bias| is refused by
    both, and one wide weight in the last input's column is refused under its
    output, as is a weight of -32768, which int16 cannot negate.

    Sabotage: leaving the bias out of the feature transformer's bound turned
    this red; so did taking the greatest weight rather than the widest,
    counting one input fewer than a set holds, taking the widest weight over
    the other axis, negating the least weight in int16 or taking |weight| in
    int16, and `to_bytes` not asking for a refusal at all."""
    path = tmp_path / "net"
    assert 11 + MAX_ACTIVE * 862 == I16_MAX

    def ft(bias: int, weight: int):
        def change(network: Network):
            network.ft_bias[:] = bias
            network.ft_weights[:] = weight

        return change

    for weight in (862, -862):
        for bias in (11, -11):
            assert refusal(changed(zero(1, 1, 1), ft(bias, weight)), path) is None
            past = changed(zero(1, 1, 1), ft(bias + np.sign(bias), weight))
            assert refusal(past, path) == f"feature transformer output 0: {ACCUMULATOR}"

    def last_column(network: Network):
        network.ft_weights[INPUT_DIM - 1, 1] = 863

    past = changed(zero(3, 1, 1), last_column)
    assert refusal(past, path) == f"feature transformer output 1: {ACCUMULATOR}"

    def least(network: Network):
        network.ft_weights[5, 0] = np.iinfo(np.int16).min

    past = changed(zero(1, 1, 1), least)
    assert refusal(past, path) == f"feature transformer output 0: {ACCUMULATOR}"


def test_the_sum_bounds_are_the_engines(tmp_path):
    """Catches `to_bytes` and the engine disagreeing on a hidden or output
    layer's bound: each reaches `I32_MAX` and loads, and one past is refused,
    under the output that passes it.

    Sabotage: leaving the bias out of every hidden and output layer's bound,
    and the scaled bound, turned this red; so did summing the weights with
    their signs in each, checking the hidden and output layers' outputs from
    the second on, dropping the output layer's bound, and checking the scaled
    bound before the sums."""
    path = tmp_path / "net"

    def set_(array: str, index, value):
        def change(network: Network):
            getattr(network, array)[index] = value

        return change

    def second_row(bias: int):
        def change(network: Network):
            network.h2_weights[1, 0] = 1
            network.h2_weights[1, 2] = -1
            network.h2_bias[1] = bias

        return change

    def output(bias: int):
        def change(network: Network):
            network.out_weights[3] = 1
            network.out_bias = bias

        return change

    cases = [
        (set_("h1_bias", 2, I32_MAX), None),
        (set_("h1_bias", 2, -I32_MAX - 1), f"first hidden layer output 2: {SUM}"),
        (set_("h1_bias", 0, -I32_MAX - 1), f"first hidden layer output 0: {SUM}"),
        (second_row(I32_MAX - 2 * ACTIVATION_MAX), None),
        (second_row(I32_MAX - 2 * ACTIVATION_MAX + 1), f"second hidden layer output 1: {SUM}"),
        (output(I32_MAX - ACTIVATION_MAX), None),
        (output(I32_MAX - ACTIVATION_MAX + 1), f"output layer output 0: {SUM}"),
    ]
    for change, reason in cases:
        assert refusal(changed(zero(2, 3, 4), change), path) == reason


@pytest.mark.parametrize("term", [int, np.int32])
def test_the_scaled_bound_is_the_engines(tmp_path, term):
    """Catches `to_bytes` and the engine disagreeing on the output's bound
    once scaled to centipawns: the largest bound that fits loads, and one
    more is refused, at a scale that is not a whole number and at one that
    is, with the scale's terms Python integers or numpy int32, in which the
    scaled bound would wrap.

    Sabotage: dropping the scaled bound turned this red; so did scaling by the
    numerator alone. `_refusal` reading `self.scale` rather than `_scale()`
    turned the int32 case alone red, as did `_scale` dropping
    `operator.index`."""
    path = tmp_path / "net"
    top = 1_431_655_765
    assert top * 3 // 2 == I32_MAX

    def scaled(out_bias: int, scale: tuple[int, int]):
        def change(network: Network):
            network.out_weights[0] = ACTIVATION_MAX
            network.out_bias = out_bias
            network.scale = (term(scale[0]), term(scale[1]))

        return change

    at = top - ACTIVATION_MAX * ACTIVATION_MAX
    assert refusal(changed(zero(1, 1, 1), scaled(at, (3, 2))), path) is None
    assert refusal(changed(zero(1, 1, 1), scaled(at + 1, (3, 2))), path) == SCALED
    half = (I32_MAX + 1) // 2 - ACTIVATION_MAX * ACTIVATION_MAX
    assert refusal(changed(zero(1, 1, 1), scaled(half - 1, (2, 1))), path) is None
    assert refusal(changed(zero(1, 1, 1), scaled(half, (2, 1))), path) == SCALED


def test_a_scale_term_the_header_cannot_hold_is_refused(tmp_path):
    """Catches a scale term past i32, or not an integer, reaching the header,
    where packing it fails: each is refused with its reason before the file
    is laid out, and terms of `I32_MAX` are written and load.

    Sabotage: dropping the range check turned this red; so did refusing a
    term of `I32_MAX`, dropping the lower bounds, checking the numerator
    alone, `_file` packing `self.scale` rather than `_scale()`, `_scale`
    dropping `operator.index`, and letting `operator.index`'s own TypeError
    through."""
    assert refusal(replace(zero(1, 1, 1), scale=(I32_MAX, I32_MAX)), tmp_path / "net") is None
    for scale in [(I32_MAX + 1, 1), (1, I32_MAX + 1), (-(2**31) - 1, 1), (1, -(2**31) - 1)]:
        network = replace(zero(1, 1, 1), scale=scale)
        for write in (network.to_bytes, network._file):
            with pytest.raises(ValueError, match=f"^scale {scale[0]}/{scale[1]}: a term past i32$"):
                write()
    for scale in [(1.0, 1), (1, np.float32(1))]:
        with pytest.raises(TypeError, match="is not two integers"):
            replace(zero(1, 1, 1), scale=scale).to_bytes()


def test_the_header_limits_are_the_engines(tmp_path):
    """Catches `to_bytes` and the engine disagreeing on a layer's width or on
    the scale: the widest hidden layers load, and a width of zero, a hidden
    layer one wider, or a scale term that is not positive is refused by both.

    Sabotage: accepting a width of 0 in every layer turned this red; so did
    refusing every width at its limit, and dropping the scale's check."""
    path = tmp_path / "net"
    assert refusal(zero(1, MAX_HIDDEN, MAX_HIDDEN), path) is None
    for shape, reason in [
        ((0, 1, 1), "l1 is 0 wide; it must be 1 to 2048"),
        ((1, 0, 1), "l2 is 0 wide; it must be 1 to 128"),
        ((1, MAX_HIDDEN + 1, 1), "l2 is 129 wide; it must be 1 to 128"),
        ((1, 1, 0), "l3 is 0 wide; it must be 1 to 128"),
        ((1, 1, MAX_HIDDEN + 1), "l3 is 129 wide; it must be 1 to 128"),
    ]:
        assert refusal(zero(*shape), path) == reason
    for scale in [(0, 1), (1, 0), (-1, 1), (1, -1)]:
        network = replace(zero(1, 1, 1), scale=scale)
        assert refusal(network, path) == f"scale {scale[0]}/{scale[1]}: both must be positive"


def test_to_bytes_refuses_for_the_engines_first_reason(tmp_path):
    """Catches `to_bytes` checking in another order than the engine's loader,
    so that a network refused twice over is refused for another reason: l2's
    width and the scale have a case both of them refuse, and so does each
    adjacent pair of `to_bytes`'s checks from the scale on. The last is an
    output past its sum bound, which at scale 1/1 is past the scaled bound
    too.

    Sabotage: checking the scale before the widths turned this red; so did
    checking the feature transformer before the scale, the first hidden layer
    before the feature transformer, the second hidden layer before the first,
    the output before the second hidden layer, and the scaled bound before
    the sums."""
    path = tmp_path / "net"
    smallest = -I32_MAX - 1

    def scale(network: Network):
        network.scale = (0, 1)

    def accumulator(network: Network):
        network.ft_bias[0] = I16_MAX
        network.ft_weights[0, 0] = 1

    def first(network: Network):
        network.h1_bias[0] = smallest

    def second(network: Network):
        network.h2_bias[0] = smallest

    def output(network: Network):
        network.out_bias = smallest

    cases = [
        (changed(zero(1, MAX_HIDDEN + 1, 1), scale), "l2 is 129 wide; it must be 1 to 128"),
        (changed(zero(1, 1, 1), scale, accumulator), "scale 0/1: both must be positive"),
        (
            changed(zero(1, 1, 1), accumulator, first),
            f"feature transformer output 0: {ACCUMULATOR}",
        ),
        (changed(zero(1, 1, 1), first, second), f"first hidden layer output 0: {SUM}"),
        (changed(zero(1, 1, 1), second, output), f"second hidden layer output 0: {SUM}"),
        (changed(zero(1, 1, 1), output), f"output layer output 0: {SUM}"),
    ]
    for network, reason in cases:
        assert refusal(network, path) == reason
