//! The accumulator's and the forward pass's arithmetic, on the widest
//! instruction set this machine has, every backend bit-exact with
//! [`scalar`]'s.

pub(crate) mod scalar;

use crate::network::Activations;

/// The dense layers of a network, as the forward pass reads them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layers<'a> {
    pub(crate) h1_bias: &'a [i32],
    /// `h1_bias.len()` rows of `2 × l1`.
    pub(crate) h1_weights: &'a [i8],
    pub(crate) h2_bias: &'a [i32],
    /// `h2_bias.len()` rows of `h1_bias.len()`.
    pub(crate) h2_weights: &'a [i8],
    pub(crate) out_bias: i32,
    /// One per second-layer output.
    pub(crate) out_weights: &'a [i8],
}

/// The instruction set a network's arithmetic runs on, chosen once when it is
/// loaded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Backend {
    Scalar,
}

impl Backend {
    /// The widest backend this machine runs.
    pub(crate) fn detect() -> Self {
        Self::Scalar
    }

    /// `out` as `from`, with every one of `removed` taken off and every one of
    /// `added` put on.
    pub(crate) fn update(
        self,
        out: &mut [i16],
        from: &[i16],
        removed: &[&[i16]],
        added: &[&[i16]],
    ) {
        match self {
            Self::Scalar => scalar::update(out, from, removed, added),
        }
    }

    /// `out` as `bias` plus every one of `columns`.
    pub(crate) fn refresh<'a>(
        self,
        out: &mut [i16],
        bias: &[i16],
        columns: impl Iterator<Item = &'a [i16]>,
    ) {
        match self {
            Self::Scalar => scalar::refresh(out, bias, columns),
        }
    }

    /// The raw output, before its scale, of `layers` on the side to move's
    /// half `ours` and the other side's `theirs`.
    pub(crate) fn forward(
        self,
        layers: &Layers<'_>,
        ours: &[i16],
        theirs: &[i16],
        activations: &mut Activations,
    ) -> i32 {
        match self {
            Self::Scalar => scalar::forward(layers, ours, theirs, activations),
        }
    }
}
