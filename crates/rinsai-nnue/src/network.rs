//! The network file, and the forward pass from an [`Accumulator`] to
//! centipawns.
//!
//! The file is this crate's own format, little-endian throughout:
//!
//! | field | type |
//! |---|---|
//! | magic, [`MAGIC`] | 8 bytes |
//! | version, [`VERSION`] | `u32` |
//! | feature set, [`HALFKP`]: HalfKP as [`board_index`] and [`hand_index`] number it | `u32` |
//! | inputs per side, [`INPUT_DIM`] | `u32` |
//! | `l1`, `l2`, `l3` | `u32` each |
//! | centipawns per output unit, as a numerator and a denominator, both positive | `i32` each |
//! | feature transformer: bias `[l1]`, then each input's column `[INPUT_DIM][l1]` | `i16` |
//! | first hidden layer: bias `[l2]`, then each output's row `[l2][2 × l1]` | `i32`, then `i8` |
//! | second hidden layer: bias `[l3]`, then `[l3][l2]` | `i32`, then `i8` |
//! | output: bias, then `[l3]` | `i32`, then `i8` |
//!
//! An activation is clipped to `0..=ACTIVATION_MAX`, which stands for 0.0 to
//! 1.0, and the feature transformer is stored at that scale. An `i8` weight is
//! stored at `1 << WEIGHT_SHIFT` times its value, and an `i32` bias at the
//! scale of the sum it joins. Each hidden layer's sum is shifted right by
//! `WEIGHT_SHIFT` before it is clipped. The output's sum is neither, and an
//! output unit is one unit of it. The first hidden layer reads the side to
//! move's half of the accumulator first.
//!
//! [`board_index`]: crate::board_index
//! [`hand_index`]: crate::hand_index

use std::fmt;

use shogi_core::Color;

use crate::accumulator::Accumulator;
use crate::backend::{Backend, Blocks, Layers};
use crate::features::{INPUT_DIM, MAX_ACTIVE};

pub(crate) const MAGIC: [u8; 8] = *b"RINSAINN";
pub(crate) const VERSION: u32 = 1;
pub(crate) const HALFKP: u32 = 1;
const HEADER_BYTES: usize = MAGIC.len() + 6 * 4 + 2 * 4;

pub(crate) const ACTIVATION_MAX: u8 = 127;
pub(crate) const WEIGHT_SHIFT: u32 = 6;

/// The widest accumulator half a file may declare. It keeps a file's length in
/// `u32`, and with [`MAX_HIDDEN`] it sizes [`Activations`].
pub(crate) const MAX_L1: usize = 2048;
/// The most outputs either hidden layer may declare.
pub(crate) const MAX_HIDDEN: usize = 128;

/// The length of a file whose layers are `l1`, `l2` and `l3` wide.
const fn file_bytes(l1: usize, l2: usize, l3: usize) -> usize {
    HEADER_BYTES
        + 2 * (l1 + INPUT_DIM * l1)
        + (4 * l2 + l2 * 2 * l1)
        + (4 * l3 + l3 * l2)
        + (4 + l3)
}

/// The longest file [`load_network`] accepts.
pub const MAX_FILE_BYTES: usize = file_bytes(MAX_L1, MAX_HIDDEN, MAX_HIDDEN);

/// The forward pass's working memory, sized for the widest network the loader
/// accepts, so that an evaluation neither allocates nor zeroes.
pub struct Activations {
    /// The clipped side to move's half, then the other side's.
    pub(crate) input: Box<[u8]>,
    pub(crate) first: Box<[u8]>,
    pub(crate) second: Box<[u8]>,
}

impl Default for Activations {
    fn default() -> Self {
        Self {
            input: vec![0; 2 * MAX_L1].into(),
            first: vec![0; MAX_HIDDEN].into(),
            second: vec![0; MAX_HIDDEN].into(),
        }
    }
}

impl fmt::Debug for Activations {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Activations").finish_non_exhaustive()
    }
}

/// A network [`load_network`] accepted, and so one whose every sum stays in
/// range on a position within one shogi set.
pub struct Network {
    l1: usize,
    l2: usize,
    l3: usize,
    scale: (i32, i32),
    ft_bias: Box<[i16]>,
    ft_weights: Box<[i16]>,
    h1_bias: Box<[i32]>,
    h1_weights: Box<[i8]>,
    h2_bias: Box<[i32]>,
    h2_weights: Box<[i8]>,
    out_bias: i32,
    out_weights: Box<[i8]>,
    h1_blocks: Blocks,
    h2_blocks: Blocks,
    backend: Backend,
}

impl fmt::Debug for Network {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Network")
            .field("l1", &self.l1)
            .field("l2", &self.l2)
            .field("l3", &self.l3)
            .field("scale", &self.scale)
            .finish_non_exhaustive()
    }
}

impl Network {
    pub(crate) fn l1(&self) -> usize {
        self.l1
    }

    pub(crate) fn ft_bias(&self) -> &[i16] {
        &self.ft_bias
    }

    pub(crate) fn backend(&self) -> Backend {
        self.backend
    }

    /// `feature`'s column of the feature transformer.
    ///
    /// ⚠️ Checked against [`INPUT_DIM`] in every build, before the multiply,
    /// which a release build can wrap onto another input's column.
    pub(crate) fn ft_column(&self, feature: usize) -> &[i16] {
        assert!(feature < INPUT_DIM, "input {feature} is past INPUT_DIM");
        &self.ft_weights[feature * self.l1..][..self.l1]
    }

    /// The evaluation in centipawns for `side_to_move`, from both halves of
    /// `accumulator`, worked in `activations`.
    ///
    /// ⚠️ Not clamped: a caller with score bands keeps it out of them itself.
    pub fn evaluate(
        &self,
        accumulator: &Accumulator,
        side_to_move: Color,
        activations: &mut Activations,
    ) -> i32 {
        let (ours, theirs) = accumulator.halves(self, side_to_move);
        let raw = self
            .backend
            .forward(&self.layers(), ours, theirs, activations);
        to_centipawns(raw, self.scale)
    }

    fn layers(&self) -> Layers<'_> {
        Layers {
            h1_bias: &self.h1_bias,
            h1_weights: &self.h1_weights,
            h2_bias: &self.h2_bias,
            h2_weights: &self.h2_weights,
            out_bias: self.out_bias,
            out_weights: &self.out_weights,
            h1_blocks: &self.h1_blocks,
            h2_blocks: &self.h2_blocks,
        }
    }

    fn check_bounds(&self) -> Result<(), LoadError> {
        let mut widest = vec![0; self.l1];
        for column in self.ft_weights.chunks_exact(self.l1) {
            for (widest, &weight) in widest.iter_mut().zip(column) {
                *widest = i64::max(*widest, i64::from(weight).abs());
            }
        }
        for (output, (&bias, &widest)) in self.ft_bias.iter().zip(&widest).enumerate() {
            if i64::from(bias).abs() + MAX_ACTIVE as i64 * widest > i64::from(i16::MAX) {
                return Err(LoadError::AccumulatorBound { output });
            }
        }

        let layers = [
            ("first hidden layer", &self.h1_bias, &self.h1_weights),
            ("second hidden layer", &self.h2_bias, &self.h2_weights),
        ];
        for (name, bias, weights) in layers {
            let rows = weights.chunks_exact(weights.len() / bias.len());
            for (output, (&bias, row)) in bias.iter().zip(rows).enumerate() {
                if reach(bias, row) > i64::from(i32::MAX) {
                    return Err(LoadError::SumBound {
                        layer: name,
                        output,
                    });
                }
            }
        }
        let raw = reach(self.out_bias, &self.out_weights);
        if raw > i64::from(i32::MAX) {
            return Err(LoadError::SumBound {
                layer: "output layer",
                output: 0,
            });
        }
        if raw * i64::from(self.scale.0) / i64::from(self.scale.1) > i64::from(i32::MAX) {
            return Err(LoadError::ScaleBound);
        }
        Ok(())
    }
}

fn reach(bias: i32, row: &[i8]) -> i64 {
    let weights: i64 = row.iter().map(|&weight| i64::from(weight).abs()).sum();
    i64::from(bias).abs() + weights * i64::from(ACTIVATION_MAX)
}

/// `raw` output units in centipawns.
///
/// ⚠️ Rounds toward zero, so `-raw` converts to the negation of what `raw`
/// does.
fn to_centipawns(raw: i32, (numerator, denominator): (i32, i32)) -> i32 {
    let centipawns = i64::from(raw) * i64::from(numerator) / i64::from(denominator);
    i32::try_from(centipawns).expect("the loader bounds every evaluation to i32")
}

/// Reads a network file, refusing a format, feature set or shape this crate
/// does not know, a length that does not match the shape, and a network past
/// one of the bounds [`LoadError`] states.
pub fn load_network(bytes: &[u8]) -> Result<Network, LoadError> {
    let mut input = Reader(bytes);
    if input.take(MAGIC.len())? != MAGIC {
        return Err(LoadError::Magic);
    }
    let version = input.u32()?;
    if version != VERSION {
        return Err(LoadError::Version(version));
    }
    let feature_set = input.u32()?;
    if feature_set != HALFKP {
        return Err(LoadError::FeatureSet(feature_set));
    }
    let inputs = input.u32()?;
    if usize::try_from(inputs) != Ok(INPUT_DIM) {
        return Err(LoadError::InputDim(inputs));
    }
    let l1 = input.size("l1", MAX_L1)?;
    let l2 = input.size("l2", MAX_HIDDEN)?;
    let l3 = input.size("l3", MAX_HIDDEN)?;
    let scale = (input.i32()?, input.i32()?);
    if scale.0 <= 0 || scale.1 <= 0 {
        return Err(LoadError::Scale {
            numerator: scale.0,
            denominator: scale.1,
        });
    }

    let expected = file_bytes(l1, l2, l3);
    if bytes.len() != expected {
        return Err(LoadError::Length {
            expected,
            found: bytes.len(),
        });
    }
    let ft_bias = input.i16s(l1)?;
    let ft_weights = input.i16s(INPUT_DIM * l1)?;
    let h1_bias = input.i32s(l2)?;
    let h1_weights = input.i8s(l2 * 2 * l1)?;
    let h2_bias = input.i32s(l3)?;
    let h2_weights = input.i8s(l3 * l2)?;
    let backend = Backend::detect();
    let network = Network {
        l1,
        l2,
        l3,
        scale,
        ft_bias,
        ft_weights,
        h1_bias,
        h1_blocks: backend.blocks(&h1_weights, l2, 2 * l1),
        h1_weights,
        h2_bias,
        h2_blocks: backend.blocks(&h2_weights, l3, l2),
        h2_weights,
        out_bias: input.i32()?,
        out_weights: input.i8s(l3)?,
        backend,
    };
    network.check_bounds()?;
    Ok(network)
}

/// What is left of a file being read.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], LoadError> {
        if self.0.len() < n {
            return Err(LoadError::Truncated);
        }
        let (taken, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], LoadError> {
        let mut array = [0; N];
        array.copy_from_slice(self.take(N)?);
        Ok(array)
    }

    fn u32(&mut self) -> Result<u32, LoadError> {
        self.array().map(u32::from_le_bytes)
    }

    fn i32(&mut self) -> Result<i32, LoadError> {
        self.array().map(i32::from_le_bytes)
    }

    /// A layer size, refused when it is zero or past `max`.
    fn size(&mut self, layer: &'static str, max: usize) -> Result<usize, LoadError> {
        let size = self.u32()?;
        match usize::try_from(size) {
            Ok(n) if (1..=max).contains(&n) => Ok(n),
            _ => Err(LoadError::LayerSize { layer, size, max }),
        }
    }

    fn i8s(&mut self, n: usize) -> Result<Box<[i8]>, LoadError> {
        Ok(self
            .take(n)?
            .iter()
            .map(|&b| i8::from_le_bytes([b]))
            .collect())
    }

    fn i16s(&mut self, n: usize) -> Result<Box<[i16]>, LoadError> {
        let (bytes, _) = self.take(2 * n)?.as_chunks();
        Ok(bytes.iter().map(|&b| i16::from_le_bytes(b)).collect())
    }

    fn i32s(&mut self, n: usize) -> Result<Box<[i32]>, LoadError> {
        let (bytes, _) = self.take(4 * n)?.as_chunks();
        Ok(bytes.iter().map(|&b| i32::from_le_bytes(b)).collect())
    }
}

/// Why [`load_network`] refused a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// The file ends inside its header.
    Truncated,
    /// The file does not start with this format's magic.
    Magic,
    /// A format version this build does not read.
    Version(u32),
    /// A feature set other than HalfKP.
    FeatureSet(u32),
    /// An input count other than [`INPUT_DIM`].
    InputDim(u32),
    /// A layer size of zero, or past what the forward pass holds.
    LayerSize {
        layer: &'static str,
        size: u32,
        max: usize,
    },
    /// A scale whose numerator or denominator is not positive.
    Scale { numerator: i32, denominator: i32 },
    /// A length that does not match the header's shape.
    Length { expected: usize, found: usize },
    /// A feature transformer output whose bias plus [`MAX_ACTIVE`] times its
    /// widest weight, in magnitude, passes `i16::MAX`.
    AccumulatorBound { output: usize },
    /// A layer output whose bias plus every weight at a full activation, in
    /// magnitude, passes `i32::MAX`.
    SumBound { layer: &'static str, output: usize },
    /// An output bound, as [`SumBound`](Self::SumBound) takes it, that passes
    /// `i32::MAX` once scaled to centipawns.
    ScaleBound,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("the file ends inside its header"),
            Self::Magic => f.write_str("not a rinsai network file"),
            Self::Version(version) => {
                write!(f, "format version {version}; this build reads {VERSION}")
            }
            Self::FeatureSet(set) => {
                write!(f, "feature set {set}; this build has HalfKP, {HALFKP}")
            }
            Self::InputDim(inputs) => {
                write!(f, "{inputs} inputs per side; HalfKP has {INPUT_DIM}")
            }
            Self::LayerSize { layer, size, max } => {
                write!(f, "{layer} is {size} wide; it must be 1 to {max}")
            }
            Self::Scale {
                numerator,
                denominator,
            } => write!(f, "scale {numerator}/{denominator}: both must be positive"),
            Self::Length { expected, found } => {
                write!(f, "{found} bytes; the header's shape needs {expected}")
            }
            Self::AccumulatorBound { output } => write!(
                f,
                "feature transformer output {output}: |bias| + {MAX_ACTIVE} × the widest |weight| passes i16"
            ),
            Self::SumBound { layer, output } => write!(
                f,
                "{layer} output {output}: |bias| + {ACTIVATION_MAX} × Σ|weight| passes i32"
            ),
            Self::ScaleBound => {
                f.write_str("the output's bound passes i32 once scaled to centipawns")
            }
        }
    }
}

impl std::error::Error for LoadError {}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use shogi_core::{Piece, PieceKind, Square};

    use super::*;
    use crate::backend::scalar::{clip, layer};
    use crate::board_index;
    use crate::testing::{MATSURI, MAX_MOVES, Raw, Rng, evaluate, mirror, position};

    /// Each block of a file lands in the field it was written for, on a file
    /// whose three widths differ and whose values are random.
    ///
    /// Sabotage: read the first hidden layer's weights before its bias, read
    /// `i16` big-endian, take the feature transformer's columns from the far
    /// end, read either hidden layer's biases back to front, read the scale's
    /// terms the wrong way round, or read the output bias as 0, and this fails.
    #[test]
    fn every_block_is_read_where_it_was_written() {
        let mut rng = Rng::new(0x5EED_0001);
        let mut raw = Raw::random(&mut rng, 2, 3, 4);
        for bias in raw.h1_bias.iter_mut().chain(raw.h2_bias.iter_mut()) {
            *bias = rng.between(-4096, 4096);
        }
        raw.out_bias = rng.between(-4096, 4096);
        raw.scale = (rng.between(1, 1000), rng.between(1001, 2000));
        let network = raw.load();
        assert_eq!((network.l1, network.l2, network.l3), (2, 3, 4));
        assert_eq!(network.scale, raw.scale);
        assert_eq!(*network.ft_bias, *raw.ft_bias);
        assert_eq!(*network.ft_weights, *raw.ft_weights);
        assert_eq!(*network.h1_bias, *raw.h1_bias);
        assert_eq!(*network.h1_weights, *raw.h1_weights);
        assert_eq!(*network.h2_bias, *raw.h2_bias);
        assert_eq!(*network.h2_weights, *raw.h2_weights);
        assert_eq!(network.out_bias, raw.out_bias);
        assert_eq!(*network.out_weights, *raw.out_weights);
        let last = INPUT_DIM - 1;
        assert_eq!(network.ft_column(last), &raw.ft_weights[2 * last..]);
    }

    /// A file written by hand, in the order and widths of this module's table,
    /// loads into the fields it was written for, and with its version or its
    /// feature set one past this build's, it is refused for that field.
    ///
    /// Sabotage: in the loader and in `Raw::encode` alike, read the feature set
    /// before the version, the scale's terms the wrong way round, `l3` before
    /// `l2`, the feature transformer's columns before its bias or its block
    /// transposed, the output's weights before its bias, or `i16` big-endian,
    /// and this fails.
    #[test]
    fn a_file_written_to_the_table_loads_field_by_field() {
        let mut file = MAGIC.to_vec();
        let inputs = u32::try_from(INPUT_DIM).expect("fits");
        for word in [VERSION, HALFKP, inputs, 2, 3, 4] {
            file.extend(word.to_le_bytes());
        }
        for term in [5_i32, 7] {
            file.extend(term.to_le_bytes());
        }
        let mut columns = vec![[0_i16; 2]; INPUT_DIM];
        columns[0] = [300, 7];
        columns[INPUT_DIM - 1] = [-2, 9];
        for value in [-3, 4].into_iter().chain(columns.into_iter().flatten()) {
            file.extend(value.to_le_bytes());
        }
        for bias in [10_i32, -20, 30] {
            file.extend(bias.to_le_bytes());
        }
        for weight in [1_i8, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12] {
            file.extend(weight.to_le_bytes());
        }
        for bias in [40_i32, -50, 60, -70] {
            file.extend(bias.to_le_bytes());
        }
        for weight in [13_i8, -14, 15, -16, 17, -18, 19, -20, 21, -22, 23, -24] {
            file.extend(weight.to_le_bytes());
        }
        file.extend((-80_i32).to_le_bytes());
        for weight in [25_i8, -26, 27, -28] {
            file.extend(weight.to_le_bytes());
        }

        let network = load_network(&file).expect("within every bound");
        assert_eq!((network.l1, network.l2, network.l3), (2, 3, 4));
        assert_eq!(network.scale, (5, 7));
        assert_eq!(*network.ft_bias, [-3, 4]);
        assert_eq!(network.ft_column(0), [300, 7]);
        assert_eq!(network.ft_column(INPUT_DIM - 1), [-2, 9]);
        assert_eq!(*network.h1_bias, [10, -20, 30]);
        assert_eq!(
            *network.h1_weights,
            [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12]
        );
        assert_eq!(*network.h2_bias, [40, -50, 60, -70]);
        assert_eq!(
            *network.h2_weights,
            [13, -14, 15, -16, 17, -18, 19, -20, 21, -22, 23, -24]
        );
        assert_eq!(network.out_bias, -80);
        assert_eq!(*network.out_weights, [25, -26, 27, -28]);

        for (at, word, error) in [
            (8, VERSION + 1, LoadError::Version(VERSION + 1)),
            (12, HALFKP + 1, LoadError::FeatureSet(HALFKP + 1)),
        ] {
            let mut wrong = file.clone();
            wrong[at..at + 4].copy_from_slice(&word.to_le_bytes());
            assert_eq!(load_network(&wrong).err(), Some(error));
        }
    }

    /// A file is refused, with what was wrong, for a wrong magic; a version,
    /// feature set or input count one off what this build reads, either way; a
    /// layer size outside its range; a scale term that is not positive; or a
    /// length one byte off. The hidden layers at their widest load, and the
    /// header's constants are pinned: changing one refuses every file written
    /// before.
    ///
    /// Sabotage: change the magic, the version or the feature set's number;
    /// compare the magic from its second byte; refuse a version, a feature set
    /// or an input count only when it is too large; accept a layer size of 0,
    /// refuse one at its limit, or accept a scale of 0; or drop the length
    /// check — and this fails.
    #[test]
    fn a_file_past_a_limit_of_its_header_or_length_is_refused() {
        assert_eq!((MAGIC, VERSION, HALFKP), (*b"RINSAINN", 1, 1));
        let load = |edit: &dyn Fn(&mut Raw)| {
            let mut raw = Raw::zero(2, 3, 4);
            edit(&mut raw);
            load_network(&raw.encode()).map(drop)
        };
        assert!(load(&|_| {}).is_ok());
        for byte in 0..MAGIC.len() {
            assert_eq!(load(&|raw| raw.magic[byte] ^= 1), Err(LoadError::Magic));
        }
        for version in [VERSION - 1, VERSION + 1] {
            assert_eq!(
                load(&|raw| raw.version = version),
                Err(LoadError::Version(version))
            );
        }
        for set in [HALFKP - 1, HALFKP + 1] {
            assert_eq!(
                load(&|raw| raw.feature_set = set),
                Err(LoadError::FeatureSet(set))
            );
        }
        for inputs in [INPUT_DIM - 1, INPUT_DIM + 1] {
            let inputs = u32::try_from(inputs).expect("fits");
            assert_eq!(
                load(&|raw| raw.input_dim = inputs),
                Err(LoadError::InputDim(inputs))
            );
        }
        for (edit, layer, size, max) in [
            (
                (|raw: &mut Raw| raw.l1 = 0) as fn(&mut Raw),
                "l1",
                0,
                MAX_L1,
            ),
            (
                |raw| raw.l1 = MAX_L1 as u32 + 1,
                "l1",
                MAX_L1 as u32 + 1,
                MAX_L1,
            ),
            (|raw| raw.l2 = 0, "l2", 0, MAX_HIDDEN),
            (
                |raw| raw.l2 = MAX_HIDDEN as u32 + 1,
                "l2",
                MAX_HIDDEN as u32 + 1,
                MAX_HIDDEN,
            ),
            (|raw| raw.l3 = 0, "l3", 0, MAX_HIDDEN),
            (
                |raw| raw.l3 = MAX_HIDDEN as u32 + 1,
                "l3",
                MAX_HIDDEN as u32 + 1,
                MAX_HIDDEN,
            ),
        ] {
            assert_eq!(load(&edit), Err(LoadError::LayerSize { layer, size, max }));
        }
        assert!(load_network(&Raw::zero(1, MAX_HIDDEN, MAX_HIDDEN).encode()).is_ok());
        for (numerator, denominator) in [(0, 1), (1, 0), (-1, 1), (1, -1), (-1, -1)] {
            assert_eq!(
                load(&|raw| raw.scale = (numerator, denominator)),
                Err(LoadError::Scale {
                    numerator,
                    denominator
                })
            );
        }

        let bytes = Raw::zero(2, 3, 4).encode();
        assert_eq!(
            load_network(&bytes[..HEADER_BYTES - 1]).err(),
            Some(LoadError::Truncated)
        );
        let length = |found| LoadError::Length {
            expected: bytes.len(),
            found,
        };
        assert_eq!(
            load_network(&bytes[..bytes.len() - 1]).err(),
            Some(length(bytes.len() - 1))
        );
        let longer = [&bytes[..], &[0]].concat();
        assert_eq!(load_network(&longer).err(), Some(length(bytes.len() + 1)));
    }

    /// [`MAX_FILE_BYTES`] is the length the loader asks of the widest header it
    /// accepts.
    ///
    /// Sabotage: subtract one from `MAX_FILE_BYTES` and this fails.
    #[test]
    fn the_longest_file_is_the_one_the_widest_header_asks_for() {
        let word = |n: usize| u32::try_from(n).expect("fits");
        let mut header = MAGIC.to_vec();
        for value in [
            VERSION,
            HALFKP,
            word(INPUT_DIM),
            word(MAX_L1),
            word(MAX_HIDDEN),
            word(MAX_HIDDEN),
        ] {
            header.extend(value.to_le_bytes());
        }
        for term in [1_i32, 1] {
            header.extend(term.to_le_bytes());
        }
        assert_eq!(
            load_network(&header).err(),
            Some(LoadError::Length {
                expected: MAX_FILE_BYTES,
                found: header.len()
            })
        );
    }

    /// A layer's bias and weights, in magnitude and at a full activation, may
    /// sum to `i32::MAX` and no further, and so may the output once scaled to
    /// centipawns: a network right at that bound evaluates to `i32::MAX`.
    ///
    /// Sabotage: leave the bias out of a layer's bound, sum its weights with
    /// their signs, or take the magnitude of that sum; chunk a hidden layer's
    /// rows by its outputs, or check its outputs from the second on, or only
    /// its first three; refuse a hidden layer's or the output's sum of exactly
    /// `i32::MAX`; leave the output's weights, or only its last weight, out of
    /// its bound, or drop that bound; drop the scaled bound, or scale by the
    /// output bias alone, by the numerator alone, or by the scale's whole part;
    /// refuse at the scaled bound itself, or admit one past it; or convert to
    /// centipawns in `i32` — and this fails.
    #[test]
    fn the_layer_bounds_admit_i32_max_and_no_more() {
        let load = |edit: &dyn Fn(&mut Raw)| {
            let mut raw = Raw::zero(2, 3, 4);
            edit(&mut raw);
            load_network(&raw.encode())
        };
        let refused = |layer, output| Some(LoadError::SumBound { layer, output });

        assert!(load(&|raw| raw.h1_bias[2] = i32::MAX).is_ok());
        assert_eq!(
            load(&|raw| raw.h1_bias[2] = i32::MIN).err(),
            refused("first hidden layer", 2)
        );
        assert_eq!(
            load(&|raw| raw.h1_bias[0] = i32::MIN).err(),
            refused("first hidden layer", 0)
        );
        let past = |raw: &mut Raw| {
            raw.h2_weights[3] = 1;
            raw.h2_weights[5] = -1;
            raw.h2_bias[1] = i32::MAX - 2 * i32::from(ACTIVATION_MAX) + 1;
        };
        assert_eq!(load(&past).err(), refused("second hidden layer", 1));
        assert_eq!(
            load(&|raw| raw.h2_bias[3] = i32::MIN).err(),
            refused("second hidden layer", 3)
        );

        assert!(load(&|raw| raw.out_bias = i32::MAX).is_ok());
        assert_eq!(
            load(&|raw| raw.out_bias = i32::MIN).err(),
            refused("output layer", 0)
        );
        let past = |raw: &mut Raw| {
            raw.out_weights[3] = 1;
            raw.out_bias = i32::MAX - i32::from(ACTIVATION_MAX) + 1;
        };
        assert_eq!(load(&past).err(), refused("output layer", 0));

        let top: i64 = 1_431_655_765;
        assert_eq!(top * 3 / 2, i64::from(i32::MAX));
        let scaled = |out_bias| {
            move |raw: &mut Raw| {
                raw.h2_bias[0] = i32::from(ACTIVATION_MAX) << WEIGHT_SHIFT;
                raw.out_weights[0] = i8::MAX;
                raw.out_bias = out_bias;
                raw.scale = (3, 2);
            }
        };
        let at = i32::try_from(top).expect("fits") - i32::from(ACTIVATION_MAX) * i32::from(i8::MAX);
        let network = load(&scaled(at)).expect("at the bound");
        let lone_kings = position("sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1");
        assert_eq!(evaluate(&network, &lone_kings), i32::MAX);
        assert_eq!(load(&scaled(at + 1)).err(), Some(LoadError::ScaleBound));
        let doubled = |raw: &mut Raw| {
            raw.out_bias = 1 << 30;
            raw.scale = (2, 1);
        };
        assert_eq!(2 * (1_i64 << 30), i64::from(i32::MAX) + 1);
        assert_eq!(load(&doubled).err(), Some(LoadError::ScaleBound));
    }

    /// A feature transformer output whose bias and weights, in magnitude, sum
    /// a full set to `i16::MAX` loads, whatever their signs, and one more on
    /// the bias is refused; and a network whose one wide weight sits in the
    /// last input's column, for the second output, is refused under that
    /// output.
    ///
    /// Sabotage: check against one input fewer than a set holds, leave the bias
    /// out, take the widest weight with its sign, read only the first input's
    /// column, read the weight matrix transposed, or check only the first
    /// output — and this fails.
    #[test]
    fn the_accumulator_bound_admits_i16_max_and_no_more() {
        let load = |bias, weight| {
            let mut raw = Raw::zero(1, 1, 1);
            raw.ft_bias.fill(bias);
            raw.ft_weights.fill(weight);
            load_network(&raw.encode()).err()
        };
        assert_eq!(11 + MAX_ACTIVE as i16 * 862, i16::MAX);
        let refused = Some(LoadError::AccumulatorBound { output: 0 });
        for weight in [862, -862] {
            for bias in [11, -11] {
                assert_eq!(load(bias, weight), None);
                assert_eq!(load(bias + bias.signum(), weight), refused);
            }
        }

        let mut raw = Raw::zero(3, 1, 1);
        raw.ft_weights[3 * (INPUT_DIM - 1) + 1] = 863;
        assert_eq!(
            load_network(&raw.encode()).err(),
            Some(LoadError::AccumulatorBound { output: 1 })
        );
    }

    /// The forward pass holds a network at the widest shape the loader takes.
    /// The network is built here rather than read, with no feature transformer
    /// columns, since no input is active.
    ///
    /// Sabotage: shorten any of [`Activations`]' buffers by one and this fails.
    #[test]
    fn the_forward_pass_holds_the_widest_network() {
        let network = Network {
            l1: MAX_L1,
            l2: MAX_HIDDEN,
            l3: MAX_HIDDEN,
            scale: (1, 1),
            ft_bias: vec![0; MAX_L1].into(),
            ft_weights: Box::new([]),
            h1_bias: vec![0; MAX_HIDDEN].into(),
            h1_weights: vec![0; MAX_HIDDEN * 2 * MAX_L1].into(),
            h2_bias: vec![0; MAX_HIDDEN].into(),
            h2_weights: vec![0; MAX_HIDDEN * MAX_HIDDEN].into(),
            out_bias: 0,
            out_weights: vec![0; MAX_HIDDEN].into(),
            h1_blocks: Blocks::default(),
            h2_blocks: Blocks::default(),
            backend: Backend::detect(),
        };
        let mut accumulator = Accumulator::new(&network);
        for perspective in Color::all() {
            accumulator.refresh(&network, perspective, []);
        }
        let mut activations = Activations::default();
        assert_eq!(
            network.evaluate(&accumulator, Color::Black, &mut activations),
            0
        );
    }

    /// A position and its mirror — turned through 180°, with colours, hands and
    /// the side to move swapped — evaluate alike.
    ///
    /// Sabotage: leave White's view unturned, for the king's block, a board
    /// square, or both; or tell a piece's side by its colour rather than by
    /// whose view it is, on the board, in hand, or both — and this fails.
    ///
    /// ⚠️ It can fail only on a network that tells the positions apart, so it
    /// asserts that their scores differ.
    #[test]
    fn a_position_and_its_mirror_evaluate_alike() {
        let network = Raw::random(&mut Rng::new(0x5EED_0002), 16, 8, 8).load();
        let sfens = [
            "startpos",
            "sfen lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P4P1/PP1PPPP1P/1B5R1/LNSGKGSNL w - 4",
            MATSURI,
            MAX_MOVES,
            "sfen 4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1",
            "sfen 8k/9/7G1/9/9/9/9/9/K8 w 2p 1",
        ];
        let mut scores = HashSet::new();
        for sfen in sfens {
            let position = position(sfen);
            let score = evaluate(&network, &position);
            assert_eq!(score, evaluate(&network, &mirror(&position)), "{sfen}");
            scores.insert(score);
        }
        assert_eq!(
            scores.len(),
            sfens.len(),
            "the network ties some of them: {scores:?}"
        );
    }

    /// The first hidden layer reads the side to move's half, then the other
    /// side's: it weighs the front half twice as heavily as the back, and only
    /// one input, Black's view of a black pawn, has a nonzero column.
    ///
    /// Sabotage: swap the halves, or read the side to move's twice, in
    /// `Accumulator::halves` or in `avx2.rs`'s `forward`, and this fails; the
    /// mirror test passes either swap. Either mutation in `scalar.rs`'s
    /// `forward` passes here on an AVX2 machine and fails the parity test.
    #[test]
    fn the_side_to_move_is_read_first() {
        let pawn = board_index(
            Color::Black,
            Square::SQ_5I,
            Piece::new(PieceKind::Pawn, Color::Black),
            Square::SQ_7G,
        )
        .expect("not a king");
        let mut raw = Raw::zero(4, 1, 1);
        raw.ft_weights[4 * pawn..][..4].fill(100);
        raw.h1_weights[..4].fill(16);
        raw.h1_weights[4..].fill(8);
        raw.h2_weights[0] = 64;
        raw.out_weights[0] = 1;
        let network = raw.load();
        let sfen = |side| format!("sfen 4k4/9/9/9/9/9/2P6/9/4K4 {side} - 1");
        assert_eq!(evaluate(&network, &position(&sfen("b"))), 100);
        assert_eq!(evaluate(&network, &position(&sfen("w"))), 50);
    }

    /// One forward pass, worked by hand. With no input active both halves are the
    /// bias, `[200, 50, -50]`, which clips to `[127, 50, 0]`:
    ///
    /// * first hidden layer: `8128 + 640 >> 6` clips to 127,
    ///   `3200 - 8128 + 6400 >> 6` is 23, and `-8128 >> 6` clips to 0;
    /// * second: `8128 + 1472 >> 6` clips to 127, and `2921 - 960 >> 6` is 30,
    ///   where rounding to nearest, or half a unit more of bias, would give 31;
    /// * output: `127 - 60 - 300` is -233, and -233 × 100 / 64 is -364 toward
    ///   zero.
    ///
    /// Sabotage: lower the hidden layers' ceiling by one, shift by 5 or by 7,
    /// or round the hidden layers' shift to nearest, in `scalar::activate`;
    /// round the output down; or on AVX2, read the hidden layers' rows as
    /// columns or drop the output bias in `avx2.rs` — and this fails. Those
    /// two in `scalar.rs` pass this test on an AVX2 machine and fail the
    /// parity test.
    #[test]
    fn a_forward_pass_matches_one_worked_by_hand() {
        let mut raw = Raw::zero(3, 3, 2);
        raw.ft_bias = vec![200, 50, -50];
        raw.h1_bias = vec![640, 6400, 0];
        #[rustfmt::skip]
        let h1 = [
            64, 0, 0, 0, 0, 0,
            0, 64, 0, -64, 0, 0,
            -64, 0, 64, 0, 0, 0,
        ];
        raw.h1_weights = h1.to_vec();
        raw.h2_bias = vec![0, -960];
        raw.h2_weights = vec![64, 64, 100, 0, 127, 50];
        raw.out_bias = -300;
        raw.out_weights = vec![1, -2];
        raw.scale = (100, 64);
        let network = raw.load();
        let lone_kings = position("sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1");
        let score = evaluate(&network, &lone_kings);
        assert_eq!(score, -364);

        raw.h2_bias[1] += 1 << (WEIGHT_SHIFT - 1);
        assert_ne!(evaluate(&raw.load(), &lone_kings), score);
    }

    /// Each clip keeps 0 and `ACTIVATION_MAX` and cuts one past either: the
    /// accumulator's, and a hidden layer's after its shift.
    ///
    /// Sabotage: drop either end of either clip, or lower the hidden layers'
    /// ceiling by one, and this fails.
    #[test]
    fn each_clip_cuts_at_both_ends() {
        let max = ACTIVATION_MAX;
        let mut clipped = [0; 4];
        clip(&mut clipped, &[-1, 0, i16::from(max), i16::from(max) + 1]);
        assert_eq!(clipped, [0, 0, max, max]);

        let sums = [-1, 0, i32::from(max), i32::from(max) + 1];
        let mut outputs = [0; 4];
        layer(
            &mut outputs,
            &sums.map(|sum| sum << WEIGHT_SHIFT),
            &[0; 4],
            &[0],
        );
        assert_eq!(outputs, [0, 0, max, max]);
    }

    /// The output reads every output of a second hidden layer wider than the
    /// first.
    ///
    /// Sabotage: on AVX2, size the second hidden layer's activations by the
    /// first's width in `avx2.rs` and this fails. The same in `scalar.rs`
    /// passes here on an AVX2 machine and fails the parity test.
    #[test]
    fn the_output_reads_all_of_a_wider_second_layer() {
        let mut raw = Raw::zero(1, 1, 2);
        raw.h2_bias.fill(i32::from(ACTIVATION_MAX) << WEIGHT_SHIFT);
        raw.out_weights.fill(1);
        let lone_kings = position("sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1");
        assert_eq!(
            evaluate(&raw.load(), &lone_kings),
            2 * i32::from(ACTIVATION_MAX)
        );
    }

    /// Converting to centipawns favours neither sign.
    ///
    /// Sabotage: divide with `div_euclid`, or shift instead of dividing, and this
    /// fails.
    #[test]
    fn the_conversion_to_centipawns_favours_neither_sign() {
        for scale in [(100, 8128), (3, 2), (1, 64)] {
            for raw in 0..10_000 {
                assert_eq!(to_centipawns(-raw, scale), -to_centipawns(raw, scale));
            }
        }
    }
}
