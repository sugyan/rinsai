//! Networks built in memory, for tests.
//!
//! Callers: this crate's tests and its `random-network` example, and through
//! the `testing` feature those of `rinsai-search` and `rinsai`, which need a
//! network with weights and no file is committed.

use std::fmt;

#[cfg(test)]
use shogi_core::{Color, Hand, PartialPosition, Piece, Square};
#[cfg(test)]
use shogi_usi_parser::FromUsi;

use crate::features::INPUT_DIM;
#[cfg(test)]
use crate::features::active_features;
use crate::network::{HALFKP, MAGIC, VERSION};
#[cfg(test)]
use crate::{Accumulator, Activations};
use crate::{Network, load_network};

/// A network shape, `(l1, l2, l3)`, on which every vector kernel has a whole
/// vector and a tail on both vector backends.
pub const SIMD_SHAPE: (usize, usize, usize) = (36, 33, 33);

/// The drop-heavy middlegame ("matsuri").
#[cfg(test)]
pub(crate) const MATSURI: &str =
    "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";

#[cfg(test)]
pub(crate) const MAX_MOVES: &str = "sfen R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1";

#[cfg(test)]
pub(crate) fn position(sfen: &str) -> PartialPosition {
    PartialPosition::from_usi(sfen).expect("valid sfen")
}

/// `position`'s active inputs in `perspective`'s view.
#[cfg(test)]
pub(crate) fn active(position: &PartialPosition, perspective: Color) -> Vec<usize> {
    let king = position.king_position(perspective).expect("both kings");
    let board = Square::all().filter_map(|square| Some((square, position.piece_at(square)?)));
    let hands: [Hand; 2] = Color::all().map(|color| position.hand_of_a_player(color));
    active_features(perspective, king, board, hands).collect()
}

/// `position` evaluated from nothing.
#[cfg(test)]
pub(crate) fn evaluate(network: &Network, position: &PartialPosition) -> i32 {
    let mut accumulator = Accumulator::new(network);
    for perspective in Color::all() {
        accumulator.refresh(network, perspective, active(position, perspective));
    }
    network.evaluate(
        &accumulator,
        position.side_to_move(),
        &mut Activations::default(),
    )
}

/// `position` turned through 180°, with the colours, the hands and the side to
/// move swapped: the same game, with the other side playing it.
#[cfg(test)]
pub(crate) fn mirror(position: &PartialPosition) -> PartialPosition {
    let mut mirrored = PartialPosition::empty();
    for square in Square::all() {
        if let Some(piece) = position.piece_at(square) {
            let (kind, color) = piece.to_parts();
            mirrored.piece_set(square.flip(), Some(Piece::new(kind, color.flip())));
        }
    }
    for color in Color::all() {
        *mirrored.hand_of_a_player_mut(color.flip()) = position.hand_of_a_player(color);
    }
    mirrored.side_to_move_set(position.side_to_move().flip());
    mirrored
}

/// SplitMix64: the same networks on every run, without a dependency.
#[derive(Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n`, near enough for a test.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform in `low..=high`, near enough for a test.
    pub(crate) fn between(&mut self, low: i32, high: i32) -> i32 {
        let span = u64::try_from(i64::from(high) - i64::from(low) + 1).expect("low <= high");
        low + i32::try_from(self.next() % span).expect("within the span")
    }
}

/// A network as plain arrays, every field of the file free to set, including
/// to something [`load_network`] refuses.
pub struct Raw {
    pub(crate) magic: [u8; 8],
    pub(crate) version: u32,
    pub(crate) feature_set: u32,
    pub(crate) input_dim: u32,
    pub(crate) l1: u32,
    pub(crate) l2: u32,
    pub(crate) l3: u32,
    pub(crate) scale: (i32, i32),
    pub(crate) ft_bias: Vec<i16>,
    pub(crate) ft_weights: Vec<i16>,
    pub(crate) h1_bias: Vec<i32>,
    pub(crate) h1_weights: Vec<i8>,
    pub(crate) h2_bias: Vec<i32>,
    pub(crate) h2_weights: Vec<i8>,
    pub(crate) out_bias: i32,
    pub(crate) out_weights: Vec<i8>,
}

impl fmt::Debug for Raw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Raw")
            .field("l1", &self.l1)
            .field("l2", &self.l2)
            .field("l3", &self.l3)
            .field("scale", &self.scale)
            .finish_non_exhaustive()
    }
}

impl Raw {
    /// Every weight and bias zero, at a scale of 1.
    pub(crate) fn zero(l1: usize, l2: usize, l3: usize) -> Self {
        let width = |n: usize| u32::try_from(n).expect("a test-sized layer");
        Self {
            magic: MAGIC,
            version: VERSION,
            feature_set: HALFKP,
            input_dim: width(INPUT_DIM),
            l1: width(l1),
            l2: width(l2),
            l3: width(l3),
            scale: (1, 1),
            ft_bias: vec![0; l1],
            ft_weights: vec![0; INPUT_DIM * l1],
            h1_bias: vec![0; l2],
            h1_weights: vec![0; l2 * 2 * l1],
            h2_bias: vec![0; l3],
            h2_weights: vec![0; l3 * l2],
            out_bias: 0,
            out_weights: vec![0; l3],
        }
    }

    /// Weights drawn from `rng`, far from every bound.
    pub fn random(rng: &mut Rng, l1: usize, l2: usize, l3: usize) -> Self {
        let mut raw = Self::zero(l1, l2, l3);
        fill(&mut raw.ft_bias, rng, 16, 112);
        fill(&mut raw.ft_weights, rng, -6, 6);
        raw.h1_bias.fill(64 * 64);
        fill(&mut raw.h1_weights, rng, -8, 8);
        raw.h2_bias.fill(64 * 64);
        fill(&mut raw.h2_weights, rng, -8, 8);
        fill(&mut raw.out_weights, rng, -64, 64);
        raw
    }

    /// A network that evaluates every position at `centipawns` for whichever
    /// side is to move: only the output's bias is set.
    pub fn constant(centipawns: i32) -> Self {
        let mut raw = Self::zero(1, 1, 1);
        raw.out_bias = centipawns;
        raw
    }

    /// The file this network is.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.magic.to_vec();
        let header = [
            self.version,
            self.feature_set,
            self.input_dim,
            self.l1,
            self.l2,
            self.l3,
        ];
        header.iter().for_each(|v| out.extend(v.to_le_bytes()));
        out.extend(self.scale.0.to_le_bytes());
        out.extend(self.scale.1.to_le_bytes());
        self.ft_bias
            .iter()
            .for_each(|v| out.extend(v.to_le_bytes()));
        self.ft_weights
            .iter()
            .for_each(|v| out.extend(v.to_le_bytes()));
        self.h1_bias
            .iter()
            .for_each(|v| out.extend(v.to_le_bytes()));
        self.h1_weights
            .iter()
            .for_each(|v| out.extend(v.to_le_bytes()));
        self.h2_bias
            .iter()
            .for_each(|v| out.extend(v.to_le_bytes()));
        self.h2_weights
            .iter()
            .for_each(|v| out.extend(v.to_le_bytes()));
        out.extend(self.out_bias.to_le_bytes());
        self.out_weights
            .iter()
            .for_each(|v| out.extend(v.to_le_bytes()));
        out
    }

    pub fn load(&self) -> Network {
        load_network(&self.encode()).expect("a network within every bound")
    }
}

/// Fills `values` uniformly from `low..=high`.
fn fill<T: TryFrom<i32>>(values: &mut [T], rng: &mut Rng, low: i32, high: i32) {
    for value in values {
        *value = T::try_from(rng.between(low, high))
            .unwrap_or_else(|_| unreachable!("the range fits the type"));
    }
}
