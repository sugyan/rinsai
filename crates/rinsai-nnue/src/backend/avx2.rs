//! The kernels on AVX2: 16 `i16` or 32 `u8` lanes to a vector, and the rest
//! of each slice to [`scalar`].

use std::arch::x86_64::{
    __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_add_epi16,
    _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_min_epu8, _mm256_packus_epi16,
    _mm256_permute4x64_epi64, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256,
    _mm256_storeu_si256, _mm256_sub_epi16,
};

use super::{Layers, scalar, tails};
use crate::accumulator::MAX_CHANGED;
use crate::network::{ACTIVATION_MAX, Activations};

pub(crate) const I16_LANES: usize = 16;
pub(crate) const U8_LANES: usize = 32;

/// Proof that this machine runs AVX2, and the only way into this module's
/// kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Avx2(());

impl Avx2 {
    pub(crate) fn detect() -> Option<Self> {
        is_x86_feature_detected!("avx2").then_some(Self(()))
    }

    pub(crate) fn update(
        self,
        out: &mut [i16],
        from: &[i16],
        removed: &[&[i16]],
        added: &[&[i16]],
    ) {
        // SAFETY: an Avx2 exists only where avx2 was detected.
        unsafe { update(out, from, removed, added) }
    }

    pub(crate) fn refresh<'a>(
        self,
        out: &mut [i16],
        bias: &[i16],
        columns: impl Iterator<Item = &'a [i16]>,
    ) {
        // SAFETY: an Avx2 exists only where avx2 was detected.
        unsafe { refresh(out, bias, columns) }
    }

    pub(crate) fn forward(
        self,
        layers: &Layers<'_>,
        ours: &[i16],
        theirs: &[i16],
        activations: &mut Activations,
    ) -> i32 {
        // SAFETY: an Avx2 exists only where avx2 was detected.
        unsafe { forward(layers, ours, theirs, activations) }
    }

    #[cfg(test)]
    pub(crate) fn clip(self, out: &mut [u8], values: &[i16]) {
        // SAFETY: an Avx2 exists only where avx2 was detected.
        unsafe { clip(out, values) }
    }

    #[cfg(test)]
    pub(crate) fn dot(self, row: &[i8], input: &[u8]) -> i32 {
        // SAFETY: an Avx2 exists only where avx2 was detected.
        unsafe { dot(row, input) }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn update(out: &mut [i16], from: &[i16], removed: &[&[i16]], added: &[&[i16]]) {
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
        for column in removed_chunks {
            value = _mm256_sub_epi16(value, load_i16(&column[i]));
        }
        for column in added_chunks {
            value = _mm256_add_epi16(value, load_i16(&column[i]));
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

#[target_feature(enable = "avx2")]
#[inline]
fn refresh<'a>(out: &mut [i16], bias: &[i16], columns: impl Iterator<Item = &'a [i16]>) {
    out.copy_from_slice(bias);
    let body = out.len() / I16_LANES * I16_LANES;
    let (out_body, out_tail) = out.split_at_mut(body);
    let (out_chunks, _) = out_body.as_chunks_mut::<I16_LANES>();
    for column in columns {
        let (column_body, column_tail) = column.split_at(body);
        for (out, column) in out_chunks.iter_mut().zip(column_body.as_chunks().0) {
            store_i16(out, _mm256_add_epi16(load_i16(out), load_i16(column)));
        }
        scalar::add(out_tail, column_tail);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn forward(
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

#[target_feature(enable = "avx2")]
#[inline]
fn clip(out: &mut [u8], values: &[i16]) {
    let body = out.len() / U8_LANES * U8_LANES;
    let (out_body, out_tail) = out.split_at_mut(body);
    let ceiling = _mm256_set1_epi8(ACTIVATION_MAX as i8);
    let (out_chunks, _) = out_body.as_chunks_mut::<U8_LANES>();
    let (value_chunks, _) = values[..body].as_chunks::<U8_LANES>();
    for (out, values) in out_chunks.iter_mut().zip(value_chunks) {
        let (halves, _) = values.as_chunks::<I16_LANES>();
        // Saturated to 0..=255, and interleaved by 64-bit quarter: the first
        // half's first, the second's first, the first's second, the second's
        // second.
        let packed = _mm256_packus_epi16(load_i16(&halves[0]), load_i16(&halves[1]));
        let clipped = _mm256_min_epu8(packed, ceiling);
        store_u8(out, _mm256_permute4x64_epi64::<0b11_01_10_00>(clipped));
    }
    scalar::clip(out_tail, &values[body..]);
}

/// A hidden layer, as [`scalar::layer`] computes it.
#[target_feature(enable = "avx2")]
#[inline]
fn layer(out: &mut [u8], bias: &[i32], weights: &[i8], input: &[u8]) {
    let rows = weights.chunks_exact(input.len());
    for ((out, &bias), row) in out.iter_mut().zip(bias).zip(rows) {
        *out = scalar::activate(bias + dot(row, input));
    }
}

/// ⚠️ An input above `ACTIVATION_MAX` can saturate a pair's sum without a
/// word. Only [`forward`] calls this, on clipped inputs.
#[target_feature(enable = "avx2")]
#[inline]
fn dot(row: &[i8], input: &[u8]) -> i32 {
    let body = row.len() / U8_LANES * U8_LANES;
    let ones = _mm256_set1_epi16(1);
    let mut sum = _mm256_setzero_si256();
    let (row_chunks, _) = row[..body].as_chunks::<U8_LANES>();
    let (input_chunks, _) = input[..body].as_chunks::<U8_LANES>();
    for (row, input) in row_chunks.iter().zip(input_chunks) {
        let pairs = _mm256_maddubs_epi16(load_u8(input), load_i8(row));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, ones));
    }
    let sum = _mm_add_epi32(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256::<1>(sum),
    );
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b01_00_11_10>(sum));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b10_11_00_01>(sum));
    _mm_cvtsi128_si32(sum) + scalar::dot(&row[body..], &input[body..])
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_i16(values: &[i16; I16_LANES]) -> __m256i {
    // SAFETY: one vector's bytes; this load takes any alignment.
    unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_i8(values: &[i8; U8_LANES]) -> __m256i {
    // SAFETY: one vector's bytes; this load takes any alignment.
    unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_u8(values: &[u8; U8_LANES]) -> __m256i {
    // SAFETY: one vector's bytes; this load takes any alignment.
    unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn store_i16(out: &mut [i16; I16_LANES], value: __m256i) {
    // SAFETY: one vector's bytes; this store takes any alignment.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), value) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn store_u8(out: &mut [u8; U8_LANES], value: __m256i) {
    // SAFETY: one vector's bytes; this store takes any alignment.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), value) }
}
