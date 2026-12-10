//! The kernels on NEON: 8 `i16` or 16 `u8` lanes to a vector, and the rest of
//! each slice to [`scalar`]. NEON is part of every target this module is
//! compiled for, so nothing is detected; but its intrinsics still ask for
//! `unsafe` outside a function that names the feature itself.

use std::arch::aarch64::{
    int8x16_t, int16x8_t, uint8x16_t, vaddq_s16, vaddvq_s32, vdupq_n_s32, vdupq_n_u8, vget_low_s8,
    vld1q_s8, vld1q_s16, vld1q_u8, vminq_u8, vmlal_high_s8, vmull_s8, vpadalq_s16,
    vqmovun_high_s16, vqmovun_s16, vreinterpretq_s8_u8, vst1q_s16, vst1q_u8, vsubq_s16,
};

use super::{Layers, scalar, tails};
use crate::accumulator::MAX_CHANGED;
use crate::network::{ACTIVATION_MAX, Activations};

pub(crate) const I16_LANES: usize = 8;
pub(crate) const U8_LANES: usize = 16;

pub(crate) fn update(out: &mut [i16], from: &[i16], removed: &[&[i16]], added: &[&[i16]]) {
    let body = out.len() / I16_LANES * I16_LANES;
    let (out_body, out_tail) = out.split_at_mut(body);
    let removed_chunks = chunks(removed, body);
    let added_chunks = chunks(added, body);
    let removed_chunks = &removed_chunks[..removed.len()];
    let added_chunks = &added_chunks[..added.len()];
    let (out_chunks, _) = out_body.as_chunks_mut::<I16_LANES>();
    let (from_chunks, _) = from[..body].as_chunks::<I16_LANES>();
    for (i, (out, from)) in out_chunks.iter_mut().zip(from_chunks).enumerate() {
        let mut value = load_i16(from);
        // SAFETY: neon is a target feature of every build this module is in, which
        // is all these intrinsics ask; no pointer is read or written here.
        unsafe {
            for column in removed_chunks {
                value = vsubq_s16(value, load_i16(&column[i]));
            }
            for column in added_chunks {
                value = vaddq_s16(value, load_i16(&column[i]));
            }
        }
        store_i16(out, value);
    }
    let removed_tails = tails(removed, body);
    let added_tails = tails(added, body);
    scalar::update(
        out_tail,
        &from[body..],
        &removed_tails[..removed.len()],
        &added_tails[..added.len()],
    );
}

/// Each of `columns`' first `body` values, as whole vectors.
fn chunks<'a>(columns: &[&'a [i16]], body: usize) -> [&'a [[i16; I16_LANES]]; MAX_CHANGED] {
    let mut chunks = [&[][..]; MAX_CHANGED];
    for (chunks, column) in chunks.iter_mut().zip(columns) {
        *chunks = column[..body].as_chunks().0;
    }
    chunks
}

pub(crate) fn refresh<'a>(out: &mut [i16], bias: &[i16], columns: impl Iterator<Item = &'a [i16]>) {
    out.copy_from_slice(bias);
    let body = out.len() / I16_LANES * I16_LANES;
    let (out_body, out_tail) = out.split_at_mut(body);
    let (out_chunks, _) = out_body.as_chunks_mut::<I16_LANES>();
    for column in columns {
        let (column_body, column_tail) = column.split_at(body);
        for (out, column) in out_chunks.iter_mut().zip(column_body.as_chunks().0) {
            // SAFETY: neon is a target feature of every build this module is in, which
            // is all these intrinsics ask; no pointer is read or written here.
            let sum = unsafe { vaddq_s16(load_i16(out), load_i16(column)) };
            store_i16(out, sum);
        }
        scalar::add(out_tail, column_tail);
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
    let body = out.len() / U8_LANES * U8_LANES;
    let (out_body, out_tail) = out.split_at_mut(body);
    let (out_chunks, _) = out_body.as_chunks_mut::<U8_LANES>();
    let (value_chunks, _) = values[..body].as_chunks::<U8_LANES>();
    for (out, values) in out_chunks.iter_mut().zip(value_chunks) {
        let (halves, _) = values.as_chunks::<I16_LANES>();
        // SAFETY: neon is a target feature of every build this module is in, which
        // is all these intrinsics ask; no pointer is read or written here.
        let clipped = unsafe {
            // Each half saturated to 0..=255.
            let low = vqmovun_s16(load_i16(&halves[0]));
            let both = vqmovun_high_s16(low, load_i16(&halves[1]));
            vminq_u8(both, vdupq_n_u8(ACTIVATION_MAX))
        };
        store_u8(out, clipped);
    }
    scalar::clip(out_tail, &values[body..]);
}

/// A hidden layer, as [`scalar::layer`] computes it.
fn layer(out: &mut [u8], bias: &[i32], weights: &[i8], input: &[u8]) {
    let rows = weights.chunks_exact(input.len());
    for ((out, &bias), row) in out.iter_mut().zip(bias).zip(rows) {
        *out = scalar::activate(bias + dot(row, input));
    }
}

/// ⚠️ An input above `ACTIVATION_MAX` is read as negative without a word.
/// Only [`forward`] calls this, on clipped inputs.
pub(crate) fn dot(row: &[i8], input: &[u8]) -> i32 {
    let body = row.len() / U8_LANES * U8_LANES;
    let (row_chunks, _) = row[..body].as_chunks::<U8_LANES>();
    let (input_chunks, _) = input[..body].as_chunks::<U8_LANES>();
    // SAFETY: neon is a target feature of every build this module is in, which
    // is all these intrinsics ask; no pointer is read or written here.
    let sum = unsafe {
        let mut sum = vdupq_n_s32(0);
        for (row, input) in row_chunks.iter().zip(input_chunks) {
            let input = vreinterpretq_s8_u8(load_u8(input));
            let weights = load_i8(row);
            // Two products to a lane, each at most 127 × 128 in magnitude, so
            // their sum fits `i16`.
            let products = vmull_s8(vget_low_s8(input), vget_low_s8(weights));
            let products = vmlal_high_s8(products, input, weights);
            sum = vpadalq_s16(sum, products);
        }
        vaddvq_s32(sum)
    };
    sum + scalar::dot(&row[body..], &input[body..])
}

fn load_i16(values: &[i16; I16_LANES]) -> int16x8_t {
    // SAFETY: one vector's bytes; this load takes any alignment.
    unsafe { vld1q_s16(values.as_ptr()) }
}

fn load_i8(values: &[i8; U8_LANES]) -> int8x16_t {
    // SAFETY: one vector's bytes; this load takes any alignment.
    unsafe { vld1q_s8(values.as_ptr()) }
}

fn load_u8(values: &[u8; U8_LANES]) -> uint8x16_t {
    // SAFETY: one vector's bytes; this load takes any alignment.
    unsafe { vld1q_u8(values.as_ptr()) }
}

fn store_i16(out: &mut [i16; I16_LANES], value: int16x8_t) {
    // SAFETY: one vector's bytes; this store takes any alignment.
    unsafe { vst1q_s16(out.as_mut_ptr(), value) }
}

fn store_u8(out: &mut [u8; U8_LANES], value: uint8x16_t) {
    // SAFETY: one vector's bytes; this store takes any alignment.
    unsafe { vst1q_u8(out.as_mut_ptr(), value) }
}
