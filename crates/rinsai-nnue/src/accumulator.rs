//! The feature transformer's output, kept from one position to the next.

use shogi_core::Color;

use crate::network::Network;

/// The feature transformer's output for both sides' views of one position: in
/// each, the bias plus the column of every active input.
///
/// A value, not a view into anything: a search keeps one per ply and derives
/// each from its parent's with [`update`](Self::update), refreshing a side's
/// half when that side's king moves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accumulator {
    /// Black's half, then White's.
    values: Box<[i16]>,
}

impl Accumulator {
    /// An accumulator shaped for `network`, holding zeros until each half is
    /// refreshed.
    pub fn new(network: &Network) -> Self {
        Self {
            values: vec![0; 2 * network.l1()].into_boxed_slice(),
        }
    }

    /// Recomputes `perspective`'s half from nothing: the bias, plus the column
    /// of every input in `features`.
    pub fn refresh(
        &mut self,
        network: &Network,
        perspective: Color,
        features: impl IntoIterator<Item = usize>,
    ) {
        let half = self.half_mut(network, perspective);
        half.copy_from_slice(network.ft_bias());
        for feature in features {
            for (value, &weight) in half.iter_mut().zip(network.ft_column(feature)) {
                *value += weight;
            }
        }
    }

    /// Takes `perspective`'s half from one position to the next: the columns of
    /// `removed` come off, then the columns of `added` go on.
    ///
    /// ⚠️ Removals go first. Every partial sum is then over a subset of one of
    /// the two positions' inputs, which is what the network's bound covers;
    /// adding first can pass through more than [`MAX_ACTIVE`] inputs and
    /// overflow.
    ///
    /// [`MAX_ACTIVE`]: crate::MAX_ACTIVE
    pub fn update(
        &mut self,
        network: &Network,
        perspective: Color,
        removed: &[usize],
        added: &[usize],
    ) {
        let half = self.half_mut(network, perspective);
        for &feature in removed {
            for (value, &weight) in half.iter_mut().zip(network.ft_column(feature)) {
                *value -= weight;
            }
        }
        for &feature in added {
            for (value, &weight) in half.iter_mut().zip(network.ft_column(feature)) {
                *value += weight;
            }
        }
    }

    /// The side to move's half, then the other side's.
    pub(crate) fn halves(&self, network: &Network, side_to_move: Color) -> (&[i16], &[i16]) {
        let width = self.width(network);
        let half = |color: Color| &self.values[color.array_index() * width..][..width];
        (half(side_to_move), half(side_to_move.flip()))
    }

    fn half_mut(&mut self, network: &Network, perspective: Color) -> &mut [i16] {
        let width = self.width(network);
        &mut self.values[perspective.array_index() * width..][..width]
    }

    /// `network`'s half width. Panics on an accumulator shaped for another
    /// network, which would otherwise be read short without a word.
    fn width(&self, network: &Network) -> usize {
        assert_eq!(
            self.values.len(),
            2 * network.l1(),
            "an accumulator shaped for another network"
        );
        network.l1()
    }
}

#[cfg(test)]
mod tests {
    use shogi_core::{Piece, PieceKind, Square};

    use super::*;
    use crate::testing::{Raw, Rng, active, position};
    use crate::{INPUT_DIM, MAX_ACTIVE, board_index};

    /// Updating input by input lands where refreshing the new inputs does, over
    /// a long random walk of input sets within [`MAX_ACTIVE`], one view at a
    /// time. One accumulator is refreshed throughout, so a refresh that does not
    /// start again from the bias fails here too, and so do a column taken off
    /// where it should go on and an update to the other view's half.
    #[test]
    fn an_update_lands_where_a_refresh_does() {
        let mut rng = Rng::new(0x5EED_0003);
        let network = Raw::random(&mut rng, 16, 4, 4).load();
        let mut inputs: [Vec<usize>; 2] = Default::default();
        let mut updated = Accumulator::new(&network);
        let mut refreshed = Accumulator::new(&network);
        for perspective in Color::all() {
            updated.refresh(&network, perspective, []);
            refreshed.refresh(&network, perspective, []);
        }
        for _ in 0..2000 {
            let perspective = Color::all()[rng.below(2)];
            let set = &mut inputs[perspective.array_index()];
            let mut removed = Vec::new();
            for _ in 0..rng.below(3).min(set.len()) {
                removed.push(set.swap_remove(rng.below(set.len())));
            }
            let mut added = Vec::new();
            let adding = rng.below(3);
            while added.len() < adding && set.len() < MAX_ACTIVE {
                let input = rng.below(INPUT_DIM);
                if !set.contains(&input) {
                    set.push(input);
                    added.push(input);
                }
            }
            updated.update(&network, perspective, &removed, &added);
            refreshed.refresh(&network, perspective, set.iter().copied());
            assert_eq!(updated, refreshed);
        }
    }

    /// At the bound, where a bias of 11 and every weight at 862 sum a full set
    /// to exactly `i16::MAX`, a pawn's move updates without overflowing.
    /// Catches an update that adds before it removes, which passes through one
    /// input more than a set holds.
    #[test]
    fn an_update_at_the_bound_takes_off_before_it_puts_on() {
        let mut raw = Raw::zero(1, 1, 1);
        raw.ft_bias.fill(11);
        raw.ft_weights.fill(862);
        let network = raw.load();
        let mut accumulator = Accumulator::new(&network);
        let startpos = position("startpos");
        for perspective in Color::all() {
            accumulator.refresh(&network, perspective, active(&startpos, perspective));
        }
        let full = (&[i16::MAX][..], &[i16::MAX][..]);
        assert_eq!(accumulator.halves(&network, Color::Black), full);

        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let at = |square| board_index(Color::Black, Square::SQ_5I, pawn, square);
        let (from, to) = (at(Square::SQ_7G), at(Square::SQ_7F));
        accumulator.update(
            &network,
            Color::Black,
            &[from.expect("a pawn")],
            &[to.expect("a pawn")],
        );
        assert_eq!(accumulator.halves(&network, Color::Black), full);
    }
}
