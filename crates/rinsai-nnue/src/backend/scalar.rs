//! The reference arithmetic, which every other backend reproduces bit for bit
//! and hands what is left past its last whole vector.

// Where NEON is part of the target, the whole operations serve only the
// parity tests.
#![cfg_attr(
    all(target_arch = "aarch64", target_feature = "neon"),
    allow(dead_code)
)]

use super::Layers;
use crate::network::{ACTIVATION_MAX, Activations, WEIGHT_SHIFT};

/// `out` as `from`, with every one of `removed` taken off and then every one
/// of `added` put on.
///
/// ⚠️ Removals go first. Every partial sum is then over a subset of one of
/// the two positions' inputs, which is what the network's bound covers;
/// adding first can pass through more than [`MAX_ACTIVE`] inputs and overflow.
///
/// [`MAX_ACTIVE`]: crate::MAX_ACTIVE
pub(crate) fn update(out: &mut [i16], from: &[i16], removed: &[&[i16]], added: &[&[i16]]) {
    for (i, (out, &from)) in out.iter_mut().zip(from).enumerate() {
        let mut value = from;
        for column in removed {
            value -= column[i];
        }
        for column in added {
            value += column[i];
        }
        *out = value;
    }
}

/// `out` as `bias` plus every one of `columns`.
pub(crate) fn refresh<'a>(out: &mut [i16], bias: &[i16], columns: impl Iterator<Item = &'a [i16]>) {
    out.copy_from_slice(bias);
    for column in columns {
        add(out, column);
    }
}

/// Adds `column` into `out`.
pub(crate) fn add(out: &mut [i16], column: &[i16]) {
    for (value, &weight) in out.iter_mut().zip(column) {
        *value += weight;
    }
}

pub(crate) fn forward(
    layers: &Layers<'_>,
    ours: &[i16],
    theirs: &[i16],
    activations: &mut Activations,
) -> i32 {
    let l1 = ours.len();
    let input = &mut activations.input[..2 * l1];
    let (front, back) = input.split_at_mut(l1);
    clip(front, ours);
    clip(back, theirs);

    let first = &mut activations.first[..layers.h1_bias.len()];
    layer(first, layers.h1_bias, layers.h1_weights, input);
    let second = &mut activations.second[..layers.h2_bias.len()];
    layer(second, layers.h2_bias, layers.h2_weights, first);

    layers.out_bias + dot(layers.out_weights, second)
}

pub(crate) fn clip(out: &mut [u8], values: &[i16]) {
    for (out, &value) in out.iter_mut().zip(values) {
        *out = value.clamp(0, i16::from(ACTIVATION_MAX)) as u8;
    }
}

/// A hidden layer: each output is its bias plus its row against `input`,
/// shifted back and clipped.
pub(crate) fn layer(out: &mut [u8], bias: &[i32], weights: &[i8], input: &[u8]) {
    let rows = weights.chunks_exact(input.len());
    for ((out, &bias), row) in out.iter_mut().zip(bias).zip(rows) {
        *out = activate(bias + dot(row, input));
    }
}

/// A hidden layer's sum, shifted back and clipped.
pub(crate) fn activate(sum: i32) -> u8 {
    (sum >> WEIGHT_SHIFT).clamp(0, i32::from(ACTIVATION_MAX)) as u8
}

pub(crate) fn dot(row: &[i8], input: &[u8]) -> i32 {
    row.iter()
        .zip(input)
        .map(|(&weight, &x)| i32::from(weight) * i32::from(x))
        .sum()
}
