//! The kernels on AVX2: whole vectors, and the rest of each slice to
//! [`scalar`].

use std::arch::x86_64::{
    __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_add_epi16,
    _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_min_epu8, _mm256_packs_epi32,
    _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_setzero_si256,
    _mm256_srai_epi32, _mm256_storeu_si256, _mm256_sub_epi16,
};

use super::{Blocks, Layers, scalar, tails};
use crate::MAX_ACTIVE;
use crate::network::{ACTIVATION_MAX, Activations, WEIGHT_SHIFT};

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
    match (removed.len(), added.len()) {
        (0, 0) => update_n::<0, 0>(out, from, removed, added),
        (0, 1) => update_n::<0, 1>(out, from, removed, added),
        (0, 2) => update_n::<0, 2>(out, from, removed, added),
        (1, 0) => update_n::<1, 0>(out, from, removed, added),
        (1, 1) => update_n::<1, 1>(out, from, removed, added),
        (1, 2) => update_n::<1, 2>(out, from, removed, added),
        (2, 0) => update_n::<2, 0>(out, from, removed, added),
        (2, 1) => update_n::<2, 1>(out, from, removed, added),
        (2, 2) => update_n::<2, 2>(out, from, removed, added),
        _ => unreachable!("at most MAX_CHANGED columns each way"),
    }
}

/// [`update`] of `R` columns taken off and `A` put on.
#[target_feature(enable = "avx2")]
#[inline]
fn update_n<const R: usize, const A: usize>(
    out: &mut [i16],
    from: &[i16],
    removed: &[&[i16]],
    added: &[&[i16]],
) {
    let body = out.len() / I16_LANES * I16_LANES;
    let (out_body, out_tail) = out.split_at_mut(body);
    let (out_chunks, _) = out_body.as_chunks_mut::<I16_LANES>();
    let n = out_chunks.len();
    let (from_chunks, _) = from[..body].as_chunks::<I16_LANES>();
    let removed_chunks: [&[[i16; I16_LANES]]; R] =
        std::array::from_fn(|k| &removed[k][..body].as_chunks().0[..n]);
    let added_chunks: [&[[i16; I16_LANES]]; A] =
        std::array::from_fn(|k| &added[k][..body].as_chunks().0[..n]);
    for (i, (out, from)) in out_chunks.iter_mut().zip(&from_chunks[..n]).enumerate() {
        let mut value = load_i16(from);
        for column in &removed_chunks {
            value = _mm256_sub_epi16(value, load_i16(&column[i]));
        }
        for column in &added_chunks {
            value = _mm256_add_epi16(value, load_i16(&column[i]));
        }
        store_i16(out, value);
    }
    if !out_tail.is_empty() {
        let removed_tails = tails(removed, body);
        let added_tails = tails(added, body);
        scalar::update(
            out_tail,
            &from[body..],
            &removed_tails[..R],
            &added_tails[..A],
        );
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn refresh<'a>(out: &mut [i16], bias: &[i16], mut columns: impl Iterator<Item = &'a [i16]>) {
    out.copy_from_slice(bias);
    let mut batch = [&[][..]; MAX_ACTIVE];
    loop {
        let mut len = 0;
        for (slot, column) in batch.iter_mut().zip(&mut columns) {
            *slot = column;
            len += 1;
        }
        if len == 0 {
            break;
        }
        add_columns(out, &batch[..len]);
    }
}

/// How many vectors of an accumulator [`add_columns`] keeps in registers at
/// once.
const HELD: usize = 8;

/// Adds every one of `columns`, each as long as `out`, into `out`: `HELD`
/// vectors of it at a time, held while every column is added.
#[target_feature(enable = "avx2")]
#[inline]
fn add_columns(out: &mut [i16], columns: &[&[i16]]) {
    const HELD_LANES: usize = HELD * I16_LANES;
    let held = out.len() / HELD_LANES * HELD_LANES;
    let body = out.len() / I16_LANES * I16_LANES;
    let (out_held, out_rest) = out.split_at_mut(held);
    for (b, out) in out_held
        .as_chunks_mut::<HELD_LANES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (out, _) = out.as_chunks_mut::<I16_LANES>();
        let mut sums: [__m256i; HELD] = std::array::from_fn(|k| load_i16(&out[k]));
        for column in columns {
            let (column, _) = column[b * HELD_LANES..][..HELD_LANES].as_chunks::<I16_LANES>();
            for (sum, column) in sums.iter_mut().zip(column) {
                *sum = _mm256_add_epi16(*sum, load_i16(column));
            }
        }
        for (out, &sum) in out.iter_mut().zip(&sums) {
            store_i16(out, sum);
        }
    }
    let (out_body, out_tail) = out_rest.split_at_mut(body - held);
    for (v, out) in out_body
        .as_chunks_mut::<I16_LANES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let mut sum = load_i16(out);
        for column in columns {
            let (column, _) = column[held + v * I16_LANES..][..I16_LANES].as_chunks();
            sum = _mm256_add_epi16(sum, load_i16(&column[0]));
        }
        store_i16(out, sum);
    }
    for column in columns {
        scalar::add(out_tail, &column[body..]);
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
    hidden(
        first,
        layers.h1_bias,
        layers.h1_weights,
        layers.h1_blocks,
        input,
    );
    let second = &mut activations.second[..layers.h2_bias.len()];
    hidden(
        second,
        layers.h2_bias,
        layers.h2_weights,
        layers.h2_blocks,
        first,
    );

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

/// The most rows [`blocks`] lays out, as vectors of eight `i32` sums.
const MAX_BLOCK_VECTORS: usize = 4;
const _: () = assert!(8 * MAX_BLOCK_VECTORS == U8_LANES);

/// A hidden layer's `weights`, `rows` rows of `width`, as [`blocked`] reads
/// them: for each four inputs, the rows' four weights each, rows in order,
/// padded with zero weights to whole vectors of rows and to a whole four
/// inputs. Empty past [`MAX_BLOCK_VECTORS`] vectors of rows.
pub(crate) fn blocks(weights: &[i8], rows: usize, width: usize) -> Blocks {
    let vectors = rows.div_ceil(8);
    if vectors > MAX_BLOCK_VECTORS {
        return Blocks::default();
    }
    let groups = width.div_ceil(4);
    let mut blocks = vec![0; groups * vectors * 32];
    for (g, block) in blocks.chunks_exact_mut(vectors * 32).enumerate() {
        for (row, lane) in block
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
            .take(rows)
        {
            for (k, weight) in lane.iter_mut().enumerate() {
                let input = 4 * g + k;
                if input < width {
                    *weight = weights[row * width + input];
                }
            }
        }
    }
    let window = (1..=groups)
        .rev()
        .find(|&window| fits_i16(&blocks, vectors, window))
        .unwrap_or(1);
    Blocks {
        weights: blocks.into(),
        window,
    }
}

/// Whether every `i16` lane of [`blocked`]'s sums stays in range over each
/// `window` groups from the first: whether every pair of weights' magnitudes,
/// summed over those groups and times a full activation, does.
fn fits_i16(blocks: &[i8], vectors: usize, window: usize) -> bool {
    blocks.chunks(window * vectors * 32).all(|groups| {
        let mut reach = vec![0; vectors * 16];
        for group in groups.chunks_exact(vectors * 32) {
            for (reach, pair) in reach.iter_mut().zip(group.as_chunks::<2>().0) {
                *reach += i32::from(pair[0]).abs() + i32::from(pair[1]).abs();
            }
        }
        reach
            .iter()
            .all(|&reach| reach * i32::from(ACTIVATION_MAX) <= i32::from(i16::MAX))
    })
}

/// A hidden layer, as [`scalar::layer`] computes it, from its weights as
/// [`blocks`] laid them out where it did, and from its rows where not.
#[target_feature(enable = "avx2")]
#[inline]
fn hidden(out: &mut [u8], bias: &[i32], weights: &[i8], blocks: &Blocks, input: &[u8]) {
    match bias.len().div_ceil(8) {
        _ if blocks.weights.is_empty() => layer(out, bias, weights, input),
        1 => blocked::<1>(out, bias, blocks, input),
        2 => blocked::<2>(out, bias, blocks, input),
        3 => blocked::<3>(out, bias, blocks, input),
        4 => blocked::<4>(out, bias, blocks, input),
        _ => unreachable!("blocks lays out at most MAX_BLOCK_VECTORS vectors"),
    }
}

/// A hidden layer of at most `8 × V` rows from its weights as [`blocks`] laid
/// them out: each four inputs, broadcast, against every row's four weights,
/// with every row's sum in a lane of its own, summed in `i16` over each
/// window of groups.
///
/// ⚠️ An input above `ACTIVATION_MAX` can saturate a pair's sum without a
/// word.
#[target_feature(enable = "avx2")]
#[inline]
fn blocked<const V: usize>(out: &mut [u8], bias: &[i32], blocks: &Blocks, input: &[u8]) {
    let ones = _mm256_set1_epi16(1);
    let mut sums = [_mm256_setzero_si256(); V];
    // Sums `groups` against `blocks` in `i16`, then widens them into `sums`.
    let mut add = |groups: &[[u8; 4]], blocks: &[[[i8; U8_LANES]; V]]| {
        let mut pairs = [_mm256_setzero_si256(); V];
        for (&group, block) in groups.iter().zip(blocks) {
            let x = _mm256_set1_epi32(i32::from_le_bytes(group));
            for (pairs, weights) in pairs.iter_mut().zip(block) {
                *pairs = _mm256_add_epi16(*pairs, _mm256_maddubs_epi16(x, load_i8(weights)));
            }
        }
        for (sum, &pairs) in sums.iter_mut().zip(&pairs) {
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, ones));
        }
    };
    let (groups, tail) = input.as_chunks::<4>();
    let (block_chunks, _) = blocks.weights.as_chunks::<U8_LANES>();
    let (block_chunks, _) = block_chunks.as_chunks::<V>();
    let mut start = 0;
    while start < groups.len() {
        let end = groups.len().min(start + blocks.window);
        add(&groups[start..end], &block_chunks[start..end]);
        start = end;
    }
    if !tail.is_empty() {
        let mut last = [0; 4];
        last[..tail.len()].copy_from_slice(tail);
        add(&[last], &block_chunks[groups.len()..]);
    }
    let mut padded = [[0; 8]; V];
    let biases = match bias.as_chunks::<8>() {
        (whole, []) => whole,
        _ => {
            padded.as_flattened_mut()[..bias.len()].copy_from_slice(bias);
            &padded
        }
    };
    let mut shifted = [_mm256_setzero_si256(); MAX_BLOCK_VECTORS];
    for ((shifted, &sum), bias) in shifted.iter_mut().zip(&sums).zip(biases) {
        let sum = _mm256_add_epi32(sum, load_i32(bias));
        *shifted = _mm256_srai_epi32::<{ WEIGHT_SHIFT as i32 }>(sum);
    }
    // Saturating to `i16` and then to `u8` clips as `scalar::activate` does,
    // into rows 0 to 3, 8 to 11, 16 to 19, 24 to 27, then 4 to 7, 12 to 15,
    // 20 to 23 and 28 to 31, which the permute puts in order.
    let packed = _mm256_packus_epi16(
        _mm256_packs_epi32(shifted[0], shifted[1]),
        _mm256_packs_epi32(shifted[2], shifted[3]),
    );
    let clipped = _mm256_min_epu8(packed, _mm256_set1_epi8(ACTIVATION_MAX as i8));
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let activated = _mm256_permutevar8x32_epi32(clipped, order);
    match out.as_chunks_mut::<U8_LANES>() {
        ([whole], []) => store_u8(whole, activated),
        _ => {
            let mut whole = [0; U8_LANES];
            store_u8(&mut whole, activated);
            out.copy_from_slice(&whole[..out.len()]);
        }
    }
}

/// A hidden layer, as [`scalar::layer`] computes it, row by row.
#[target_feature(enable = "avx2")]
#[inline]
fn layer(out: &mut [u8], bias: &[i32], weights: &[i8], input: &[u8]) {
    let rows = weights.chunks_exact(input.len());
    for ((out, &bias), row) in out.iter_mut().zip(bias).zip(rows) {
        *out = scalar::activate(bias + dot(row, input));
    }
}

/// ⚠️ An input above `ACTIVATION_MAX` can saturate a pair's sum without a
/// word.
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
fn load_i32(values: &[i32; 8]) -> __m256i {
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
