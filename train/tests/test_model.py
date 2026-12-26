import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from rinsai_train.features import MAX_ACTIVE, halfkp
from rinsai_train.model import (
    ACCUMULATOR_MAX,
    SUM_SCALE,
    WEIGHT_MIN,
    WEIGHT_SCALE,
    Model,
    quantize,
)
from rinsai_train.network import ACTIVATION_MAX, I16_MAX, I32_MAX, forward
from rinsai_train.records import Records
from tests.support import evaluate, spread_model

SCALE = 600


def tensors(records: Records) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The model's inputs for `records`: both views and the side to move."""
    views = (torch.from_numpy(halfkp(records, 0)), torch.from_numpy(halfkp(records, 1)))
    return (*views, torch.from_numpy(records.side_to_move))


def mirror(records: Records) -> Records:
    """Each position turned through 180°, with colours, hands and the side
    to move swapped."""
    board = records.board[:, ::-1]
    board = np.where(board != 0, board ^ 16, 0).astype(np.uint8)
    hands = np.ascontiguousarray(records.hands[:, ::-1])
    return replace(records, board=board, hands=hands, side_to_move=1 - records.side_to_move)


@pytest.mark.parametrize("shape", [(16, 8, 8), (40, 24, 16)])
def test_each_layer_of_a_quantized_model_is_the_models(small_records, shape):
    """Catches `quantize` storing a block in another place or the other way
    round, and the model composing its layers otherwise than the network
    does: on a model the integer network reaches exactly, each layer
    `forward` reaches on the quantized model is the model's own, and each
    output is the model's to within the centipawn `forward` rounds it to.

    ⚠️ A clipped activation hides an error in it and a layer never clipped
    hides a clip left out, so each layer's activations are asserted to reach
    both ends of the clip and mostly to lie inside it, the outputs to differ
    and to leave 0..1 on both sides. The halves' order shows only on one
    side's moves, so the shard is asserted to hold both sides'.

    Sabotage: storing the second hidden layer's weights transposed turned both
    shapes red; so did reversing the first's columns, swapping the two hidden
    layers' biases, ordering the halves by colour, swapping them, leaving
    White's view without its bias, leaving out any one of the three clips or
    cutting it to either end alone, clipping the output, and averaging the
    feature transformer's inputs."""
    model = spread_model(1, *shape)
    black, white, side = tensors(small_records)
    assert set(np.unique(side.numpy())) == {0, 1}
    ints = forward(quantize(model, SCALE), black.numpy(), white.numpy(), side.numpy())
    with torch.no_grad():
        layers = model.layers(black, white, side)
    for name in ("input", "first", "second"):
        reached = getattr(ints, name)
        np.testing.assert_allclose(
            getattr(layers, name).numpy() * ACTIVATION_MAX, reached, rtol=0, atol=1e-9, err_msg=name
        )
        ends = (reached == 0).any() and (reached == ACTIVATION_MAX).any()
        assert ends, f"{name} never reaches an end of the clip"
        inside = ((reached > 0) & (reached < ACTIVATION_MAX)).mean()
        assert inside > 0.5, f"{name}: {inside:.2f} inside the clip"
    logit = layers.logit.numpy()
    assert (logit < 0).any() and (logit > 1).any()
    np.testing.assert_allclose(logit * SUM_SCALE, ints.raw, rtol=0, atol=1e-6)
    assert (np.abs(logit * SCALE - ints.centipawns) < 1).all()
    assert np.std(ints.centipawns) > 100, "the outputs barely differ"


def test_the_engine_evaluates_a_quantized_model_as_the_model_does(
    small_records, small_dump, tmp_path
):
    """Catches `quantize` making a network at the full shape that the engine
    refuses or reads otherwise: it loads, and on a model the integer network
    reaches exactly, the engine evaluates every position of the small shard
    as the model does, to within the centipawn it rounds to.

    ⚠️ Outputs alike would hide a misreading, so they are asserted to differ;
    and the halves' order shows only on one side's moves, so the shard is
    asserted to hold both sides'.

    Sabotage: ordering the halves by colour turned this red; so did storing
    the first hidden layer's bias at 8000 a unit, writing the scale over
    `ACTIVATION_MAX`, and leaving the second hidden layer unclipped."""
    assert set(np.unique(small_records.side_to_move)) == {0, 1}
    model = spread_model(2, 256, 32, 32)
    path = tmp_path / "quantized.nnue"
    path.write_bytes(quantize(model, SCALE).to_bytes())
    centipawns, _, _ = evaluate(path, [line[0] for line in small_dump])
    with torch.no_grad():
        logit = model(*tensors(small_records)).numpy()
    assert (np.abs(logit * SCALE - centipawns) < 1).all()
    assert np.std(centipawns) > 100, "the outputs barely differ"


def test_quantize_rounds_each_value_to_its_nearest_step():
    """Catches `quantize` storing a block other than the output bias at
    another scale, or truncating or flooring rather than rounding: in every
    block but the output bias, values a little either side of halfway between
    two whole numbers of steps, on both sides of zero, are stored as the
    nearer; so is the output bias's one value, a little past halfway; and the
    header holds the scale.

    ⚠️ Nearer zero, a scale one part in `ACTIVATION_MAX` off would round them
    as this one does, so they are asserted to be far enough out that it does
    not; a scale one part above rounds the output bias's value alike.

    Sabotage: storing the feature transformer's weights at 128 a unit turned
    this red; so did its bias at 128, each hidden and output weight block at
    63, each hidden and output bias at 8000, writing the scale over
    `ACTIVATION_MAX`, flooring, and truncating."""
    model = Model(4, 4, 4).double()
    steps = torch.tensor([100.4, 100.6, -100.4, -100.6], dtype=torch.float64)
    nearest = np.array([100, 101, -100, -101])
    for off in (ACTIVATION_MAX - 1, ACTIVATION_MAX + 1):
        assert (torch.round(steps * off / ACTIVATION_MAX).numpy() != nearest).any()
    with torch.no_grad():
        model.ft.weight[7] = steps / ACTIVATION_MAX
        model.ft_bias.copy_(steps / ACTIVATION_MAX)
        for layer in (model.h1, model.h2):
            layer.weight[1, :4] = steps / WEIGHT_SCALE
            layer.bias.copy_(steps / SUM_SCALE)
        model.out.weight[0] = steps / WEIGHT_SCALE
        model.out.bias.fill_(steps[1] / SUM_SCALE)
    network = quantize(model, SCALE)
    for name, values in [
        ("ft_weights", network.ft_weights[7]),
        ("ft_bias", network.ft_bias),
        ("h1_weights", network.h1_weights[1, :4]),
        ("h1_bias", network.h1_bias),
        ("h2_weights", network.h2_weights[1]),
        ("h2_bias", network.h2_bias),
        ("out_weights", network.out_weights),
    ]:
        np.testing.assert_array_equal(values, nearest, err_msg=name)
    assert network.out_bias == nearest[1]
    assert network.scale == (SCALE, SUM_SCALE)


@pytest.mark.parametrize(
    ("block", "unit", "taken", "refused"),
    [
        ("h1_weights", WEIGHT_SCALE, (127.4, -128.4), (127.6, -128.6)),
        ("out_weights", WEIGHT_SCALE, (127.4, -128.4), (127.6, -128.6)),
        ("ft_weights", ACTIVATION_MAX, (32767.4, -32768.4), (32767.6, -32768.6)),
        ("h2_bias", SUM_SCALE, (I32_MAX + 0.4, -I32_MAX - 1.4), (I32_MAX + 0.6, -I32_MAX - 1.6)),
    ],
)
def test_quantize_refuses_a_value_its_type_cannot_hold(block, unit, taken, refused):
    """Catches `quantize` saturating or wrapping a value: one that rounds to
    either end of its type is taken, and one that rounds one past either end
    is refused, naming its block.

    Sabotage: saturating rather than refusing turned every case red; so did
    refusing a value at its type's top, and one at its bottom. Rounding in
    single precision turned the bias red."""

    def parameter(model: Model) -> torch.Tensor:
        return {
            "h1_weights": model.h1.weight,
            "out_weights": model.out.weight,
            "ft_weights": model.ft.weight,
            "h2_bias": model.h2.bias,
        }[block]

    for steps, ok in [(value, True) for value in taken] + [(value, False) for value in refused]:
        model = Model(2, 2, 2).double()
        with torch.no_grad():
            parameter(model).view(-1)[0] = steps / unit
        if ok:
            quantize(model, SCALE)
        else:
            with pytest.raises(ValueError, match=f"^{block}: 1 past"):
                quantize(model, SCALE)


def test_clip_brings_every_hidden_and_output_weight_into_int8():
    """Catches `clip_` missing a layer or clamping short of `int8`'s ends:
    after it, weights of ±3 quantize to `int8`'s two ends, and a feature
    transformer weight inside the accumulator bound is left as it was.

    Sabotage: leaving any one of the three layers out of `clip_` turned this
    red; so did clamping the feature transformer's weights to `int8`'s range
    too, and clamping one step short of either end."""
    model = Model(2, 2, 2).double()
    with torch.no_grad():
        for layer in (model.h1, model.h2, model.out):
            layer.weight[0, :2] = torch.tensor([3.0, -3.0])
        model.ft.weight[0, 0] = 3.0
    model.clip_()
    network = quantize(model, SCALE)
    for weights in (network.h1_weights, network.h2_weights, network.out_weights[None, :]):
        np.testing.assert_array_equal(weights[0, :2], [127, -128])
    assert network.ft_weights[0, 0] == 3 * ACTIVATION_MAX


def test_clip_keeps_the_feature_transformer_inside_the_loaders_bound():
    """Catches `clip_` leaving a feature transformer output past the loader's
    accumulator bound: outputs past it by their bias alone, by one wide
    weight, or by every weight end where |bias| + `MAX_ACTIVE` × the widest
    |weight| stays within `I16_MAX` however `quantize` rounds them, and
    `to_bytes` takes the network; an output inside the bound is left as it
    was.

    ⚠️ Leaving the bias unclamped, or clamping it after the weights, shows
    only on a bias past the bound by itself, so output 0's is asserted to be.

    Sabotage: leaving the feature transformer out of `clip_` turned this
    red; so did leaving its bias unclamped, sharing what the bias leaves
    among one input fewer, or one more, than a set holds, dropping the
    rounding margin or keeping the bias's half step alone, clamping every
    output's weights as narrowly as the narrowest output's, and clamping
    the weights from the bias before clamping the bias."""
    model = Model(4, 1, 1)
    with torch.no_grad():
        model.ft.weight.zero_()
        model.ft_bias.copy_(torch.tensor([300.0, -100.0, 0.0, 1.0]))
        model.ft.weight[:, 0] = 1.0
        model.ft.weight[7, 1] = -10.0
        model.ft.weight[:, 2] = 10.0
        model.ft.weight[3, 3] = 3.0
    assert model.ft_bias[0] > ACCUMULATOR_MAX
    model.clip_()
    bias = model.ft_bias.double().abs()
    widest = model.ft.weight.double().abs().max(dim=0).values
    rounded_up = ACTIVATION_MAX * bias + 0.5 + MAX_ACTIVE * (ACTIVATION_MAX * widest + 0.5)
    assert (rounded_up < I16_MAX + 1).all()
    assert (rounded_up[:3] > I16_MAX - 1).all()
    assert model.ft_bias[3] == 1.0 and model.ft.weight[3, 3] == 3.0
    quantize(model, SCALE).to_bytes()


def test_clip_keeps_each_hidden_and_output_layer_inside_the_loaders_sum_bound():
    """Catches `clip_` leaving a hidden or output bias past its layer's sum
    bound, which `quantize` or `to_bytes` refuses: biases of either sign past
    it end where |bias| + `ACTIVATION_MAX` × Σ|weight| stays within `I32_MAX`
    with every weight at the widest `int8` holds, and within a unit of it,
    and `to_bytes` takes the network; a bias inside the bound is left as it
    was.

    Sabotage: dropping the bias clamp turned this red; so did leaving any one
    of the three layers out of `clip_`, leaving the weights out of what the
    bias may take or counting them twice, and `SUM_MAX` a unit short or a
    unit past."""
    model = Model(2, 3, 2)
    with torch.no_grad():
        for layer in (model.h1, model.h2, model.out):
            layer.weight.fill_(2 * WEIGHT_MIN)
        model.h1.bias.copy_(torch.tensor([1e6, -1e6, 0.5]))
        model.h2.bias.copy_(torch.tensor([-1e30, 1e30]))
        model.out.bias.fill_(3e5)
    model.clip_()
    network = quantize(model, SCALE)
    network.to_bytes()
    for bias, weights in [
        (network.h1_bias[:2], network.h1_weights[:2]),
        (network.h2_bias, network.h2_weights),
        (np.array([network.out_bias]), network.out_weights[None, :]),
    ]:
        assert (weights == np.iinfo(np.int8).min).all()
        reach = np.abs(bias.astype(np.int64)) + ACTIVATION_MAX * np.abs(
            weights.astype(np.int64)
        ).sum(axis=1)
        assert (reach <= I32_MAX).all() and (reach > I32_MAX - SUM_SCALE).all()
    assert model.h1.bias[2] == 0.5


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("block", ["ft_weights", "h1_weights", "h2_bias", "out_bias"])
def test_quantize_refuses_a_value_that_is_not_finite(block, value):
    """Catches `quantize` converting a value that is not finite: a NaN or an
    infinity is refused, naming its block.

    Sabotage: dropping the check turned every case red."""
    model = Model(2, 2, 2)
    parameter = {
        "ft_weights": model.ft.weight,
        "h1_weights": model.h1.weight,
        "h2_bias": model.h2.bias,
        "out_bias": model.out.bias,
    }[block]
    with torch.no_grad():
        parameter.view(-1)[0] = value
    with pytest.raises(ValueError, match=f"^{block}: 1 not finite$"):
        quantize(model, SCALE)


def test_a_position_and_its_mirror_evaluate_alike(small_records):
    """Catches the model reading Black's view and White's unlike each other,
    or ordering the halves by colour: every position of the small shard
    evaluates as its mirror does.

    ⚠️ It can fail only on a model that tells the positions apart, so most of
    their evaluations are asserted to differ, and the mirror is asserted to
    swap the two views' inputs.

    Sabotage: ordering the halves by colour turned this red; so did leaving
    White's view without its bias."""
    model = spread_model(3, 16, 8, 8)
    mirrored = mirror(small_records)
    for ours, theirs in ((0, 1), (1, 0)):
        np.testing.assert_array_equal(
            np.sort(halfkp(mirrored, ours), axis=1), np.sort(halfkp(small_records, theirs), axis=1)
        )
    with torch.no_grad():
        original = model(*tensors(small_records)).numpy()
        turned = model(*tensors(mirrored)).numpy()
    np.testing.assert_allclose(turned, original, rtol=0, atol=1e-9)
    assert len(np.unique(original.round(9))) > len(original) // 2, "the model ties positions"


def test_the_side_to_move_half_is_read_first():
    """Catches the model putting the other side's half first, which the
    mirror test passes: the first hidden layer weighs the front half twice as
    heavily as the back, and only Black's view has an input with a nonzero
    column, so the layer reads twice as much with Black to move.

    Sabotage: swapping the halves turned this red; so did ordering them by
    colour."""
    model = Model(1, 1, 1).double()
    with torch.no_grad():
        model.ft.weight.zero_()
        model.ft_bias.zero_()
        model.ft.weight[5, 0] = 0.25
        model.h1.weight.copy_(torch.tensor([[1.0, 0.5]]))
        model.h1.bias.zero_()
    black, white = torch.tensor([[5]]), torch.tensor([[6]])
    for side, first in ((0, 0.25), (1, 0.125)):
        layers = model.layers(black, white, torch.tensor([side]))
        assert layers.first.item() == first


def off_step_model(seed: int) -> Model:
    """A float32 model at the full shape with no value on a step and
    activations spread across each clip, as training leaves one."""
    torch.manual_seed(seed)
    model = Model(256, 32, 32)
    with torch.no_grad():
        model.ft.weight.normal_(0.0, 0.05)
        model.h1.weight.normal_(0.0, 0.1)
        model.h2.weight.normal_(0.0, 0.3)
        model.out.weight.uniform_(-1.9, 1.9)
        model.h1.bias.uniform_(0.0, 0.5)
        model.h2.bias.uniform_(0.0, 0.5)
    model.clip_()
    return model


def test_the_quantized_layers_are_the_networks_on_a_model_off_its_steps(small_records):
    """Catches `quantized_layers` reaching anything but what the network
    `quantize` makes reaches: on a float32 model with no value on a step,
    each layer is the integer forward pass's to float32's rounding, and the
    output is its raw sum to a hundredth of a unit.

    ⚠️ It can fail only where rounding and the floors move the layers, so the
    float model is asserted to lie far from the network, and each layer to
    reach both ends of its clip and mostly lie inside it.

    Sabotage: rounding each hidden sum rather than flooring it turned this
    red; so did rounding the weights in float32, leaving the feature
    transformer's bias unrounded, and leaving the output's bias unrounded."""
    model = off_step_model(0)
    black, white, side = tensors(small_records)
    ints = forward(quantize(model, SCALE), black.numpy(), white.numpy(), side.numpy())
    with torch.no_grad():
        layers = model.quantized_layers(black, white, side)
        float_logit = model(black, white, side).numpy()
    for name in ("input", "first", "second"):
        reached = getattr(ints, name)
        np.testing.assert_allclose(
            getattr(layers, name).double().numpy() * ACTIVATION_MAX,
            reached,
            rtol=0,
            atol=1e-4,
            err_msg=name,
        )
        assert (reached == 0).any() and (reached == ACTIVATION_MAX).any(), name
        assert ((reached > 0) & (reached < ACTIVATION_MAX)).mean() > 0.3, name
    np.testing.assert_allclose(
        layers.logit.double().numpy() * SUM_SCALE, ints.raw, rtol=0, atol=1e-2
    )
    assert np.abs(float_logit * SCALE - ints.centipawns).mean() > 10


def test_the_quantized_layers_pass_a_gradient_to_every_parameter(small_records):
    """Catches a rounding or a floor in `quantized_layers` stopping the
    gradient, which would leave a layer untrained: every parameter takes a
    gradient that is not zero.

    Sabotage: using each layer's rounded weights without passing the
    gradient through turned this red; so did the floor's."""
    model = off_step_model(1)
    model.quantized_layers(*tensors(small_records)).logit.sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
