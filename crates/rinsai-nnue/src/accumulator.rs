//! The feature transformer's output, kept from one position to the next.

use shogi_core::Color;

use crate::network::Network;

/// The most inputs one move turns off, or on, in a view whose own king did
/// not move: a capture turns off the piece that moved and the piece it took,
/// and turns on the piece where it arrived and the one that went into hand.
pub const MAX_CHANGED: usize = 2;

/// The feature transformer's output for both sides' views of one position: in
/// each, the bias plus the column of every active input.
///
/// ⚠️ When a side's king moves, refresh that side's half.
///
/// ⚠️ Valid only with the network that refreshed it. Another network of the
/// same width reads and updates it without a word.
#[derive(Debug, PartialEq, Eq)]
pub struct Accumulator {
    /// Black's half, then White's.
    values: Box<[i16]>,
}

impl Clone for Accumulator {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
        }
    }

    /// Reuses `self`'s buffer when the two are shaped alike, as accumulators of
    /// one network are.
    fn clone_from(&mut self, source: &Self) {
        if self.values.len() == source.values.len() {
            self.values.copy_from_slice(&source.values);
        } else {
            *self = source.clone();
        }
    }
}

impl Accumulator {
    /// An accumulator shaped for `network`, whose halves are each to be
    /// refreshed before it is read.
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
        let columns = features
            .into_iter()
            .map(|feature| network.ft_column(feature));
        network.backend().refresh(half, network.ft_bias(), columns);
    }

    /// Writes `perspective`'s half as `parent`'s, with the columns of
    /// `removed` taken off and those of `added` put on: one move on from the
    /// position `parent` holds.
    ///
    /// ⚠️ Writes that half only. The other is whatever `self` held.
    ///
    /// Panics on more than [`MAX_CHANGED`] inputs either way.
    pub fn update_from(
        &mut self,
        parent: &Accumulator,
        network: &Network,
        perspective: Color,
        removed: &[usize],
        added: &[usize],
    ) {
        assert!(
            removed.len() <= MAX_CHANGED && added.len() <= MAX_CHANGED,
            "more than MAX_CHANGED inputs changed"
        );
        let mut removed_columns = [&[][..]; MAX_CHANGED];
        for (column, &feature) in removed_columns.iter_mut().zip(removed) {
            *column = network.ft_column(feature);
        }
        let mut added_columns = [&[][..]; MAX_CHANGED];
        for (column, &feature) in added_columns.iter_mut().zip(added) {
            *column = network.ft_column(feature);
        }
        let from = parent.half(network, perspective);
        network.backend().update(
            self.half_mut(network, perspective),
            from,
            &removed_columns[..removed.len()],
            &added_columns[..added.len()],
        );
    }

    /// The side to move's half, then the other side's.
    pub(crate) fn halves(&self, network: &Network, side_to_move: Color) -> (&[i16], &[i16]) {
        (
            self.half(network, side_to_move),
            self.half(network, side_to_move.flip()),
        )
    }

    fn half(&self, network: &Network, perspective: Color) -> &[i16] {
        let width = self.width(network);
        &self.values[perspective.array_index() * width..][..width]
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
    use std::panic::{self, AssertUnwindSafe};

    use shogi_core::{Piece, PieceKind, Square};

    use super::*;
    use crate::backend::scalar;
    use crate::testing::{Raw, Rng, SIMD_SHAPE, active, position};
    use crate::{Activations, INPUT_DIM, MAX_ACTIVE, board_index};

    /// The message `run` panics with, or `None` if it returns.
    fn panic_message(run: impl FnOnce()) -> Option<String> {
        let payload = panic::catch_unwind(AssertUnwindSafe(run)).err()?;
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|m| (*m).to_owned()));
        Some(message.unwrap_or_default())
    }

    /// Updating input by input lands where refreshing the new inputs does, over
    /// a long random walk of input sets within [`MAX_ACTIVE`], one view at a
    /// time, with one accumulator refreshed throughout.
    ///
    /// Sabotage: on AVX2, have the refresh add the bias onto what was there, or
    /// the update take an added column off in its vector body or in the scalar
    /// tail; or have `refresh` or `update_from` write the other view's half —
    /// and this fails.
    #[test]
    fn an_update_lands_where_a_refresh_does() {
        let mut rng = Rng::new(0x5EED_0003);
        let (l1, l2, l3) = SIMD_SHAPE;
        let network = Raw::random(&mut rng, l1, l2, l3).load();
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
            let parent = updated.clone();
            updated.update_from(&parent, &network, perspective, &removed, &added);
            refreshed.refresh(&network, perspective, set.iter().copied());
            assert_eq!(updated, refreshed);
        }
    }

    /// At the bound, where a full set sums to exactly `i16::MAX`, a pawn's move
    /// updates without overflowing in the scalar code: the reference, and
    /// every vector backend's tail. Vector lanes wrap, so the order cannot
    /// overflow there.
    ///
    /// Sabotage: add before removing in `scalar::update` and this fails in
    /// debug, on an `i16` overflow, and passes in release.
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
        let mut out = [0];
        scalar::update(
            &mut out,
            accumulator.half(&network, Color::Black),
            &[network.ft_column(from.expect("a pawn"))],
            &[network.ft_column(to.expect("a pawn"))],
        );
        assert_eq!(out, [i16::MAX]);
    }

    /// An accumulator read with a network of another width panics rather than
    /// being read short.
    ///
    /// Sabotage: drop the width check and this fails.
    #[test]
    #[should_panic(expected = "an accumulator shaped for another network")]
    fn an_accumulator_is_read_only_with_a_network_of_its_width() {
        let accumulator = Accumulator::new(&Raw::zero(4, 1, 1).load());
        Raw::zero(2, 1, 1)
            .load()
            .evaluate(&accumulator, Color::Black, &mut Activations::default());
    }

    /// An accumulator refreshed with a network of another width panics.
    ///
    /// Sabotage: check the width only when reading, or only that the
    /// accumulator is no wider than the network, and this fails.
    #[test]
    #[should_panic(expected = "an accumulator shaped for another network")]
    fn an_accumulator_is_refreshed_only_with_a_network_of_its_width() {
        let mut accumulator = Accumulator::new(&Raw::zero(2, 1, 1).load());
        accumulator.refresh(&Raw::zero(4, 1, 1).load(), Color::Black, []);
    }

    /// An update panics when the accumulator it writes, or the parent it
    /// reads, is shaped for another network.
    ///
    /// Sabotage: have `update_from` write its own half, or read its parent's,
    /// without checking the width, or check only that the accumulator is no
    /// narrower than the network, and this fails. Checking only that it is no
    /// wider passes here and fails
    /// `an_accumulator_is_refreshed_only_with_a_network_of_its_width`.
    #[test]
    fn an_accumulator_is_updated_only_with_a_network_of_its_width() {
        let narrow = Raw::zero(2, 1, 1).load();
        let wide = Raw::zero(4, 1, 1).load();
        for (written, read) in [(&wide, &narrow), (&narrow, &wide)] {
            let parent = Accumulator::new(read);
            let mut accumulator = Accumulator::new(written);
            let message = panic_message(|| {
                accumulator.update_from(&parent, &narrow, Color::White, &[], &[0]);
            });
            assert!(
                message
                    .as_deref()
                    .is_some_and(|m| m.contains("an accumulator shaped for another network")),
                "{written:?} from {read:?}: {message:?}"
            );
        }
    }

    /// Every read of a column panics on an input past `INPUT_DIM`, saying so:
    /// a refresh's, and an update's of what it takes off and of what it puts
    /// on, each at `INPUT_DIM` and at an input whose column offset overflows
    /// to 0.
    ///
    /// Sabotage: drop the check, check with `<=`, check the column's offset in
    /// its place, move the check into `refresh` or `update_from` alone, or
    /// have any one of the three reads of a column — `refresh`'s, and
    /// `update_from`'s of what it takes off and of what it puts on — go
    /// unchecked, or checked with `<=` or by the column's offset, and this
    /// fails. Write the check as a `debug_assert!` and this passes in debug
    /// and fails in release.
    #[test]
    fn every_read_of_an_input_past_input_dim_panics() {
        type Read<'a> = (&'a str, &'a dyn Fn(&mut Accumulator));
        let network = Raw::zero(2, 1, 1).load();
        let overflowing = usize::MAX / 2 + 1;
        assert_eq!(overflowing.wrapping_mul(network.l1()), 0);
        for input in [INPUT_DIM, overflowing] {
            let reads: [Read<'_>; 3] = [
                ("a refresh", &|accumulator| {
                    accumulator.refresh(&network, Color::Black, [input]);
                }),
                ("an update's removal", &|accumulator| {
                    let parent = Accumulator::new(&network);
                    accumulator.update_from(&parent, &network, Color::Black, &[input], &[]);
                }),
                ("an update's addition", &|accumulator| {
                    let parent = Accumulator::new(&network);
                    accumulator.update_from(&parent, &network, Color::Black, &[], &[input]);
                }),
            ];
            for (read, run) in reads {
                let mut accumulator = Accumulator::new(&network);
                let message = panic_message(|| run(&mut accumulator))
                    .unwrap_or_else(|| panic!("{read} of input {input} did not panic"));
                assert!(
                    message.contains("is past INPUT_DIM"),
                    "{read} of input {input} panicked with {message:?}"
                );
            }
        }
    }

    /// An update of more inputs than one move changes, taken off or put on,
    /// panics, saying so, rather than dropping the ones past [`MAX_CHANGED`].
    ///
    /// Sabotage: drop the bound on what is taken off, the bound on what is put
    /// on, or the whole assertion, and this fails.
    #[test]
    fn an_update_of_more_than_max_changed_inputs_panics() {
        let network = Raw::zero(2, 1, 1).load();
        let parent = Accumulator::new(&network);
        let over: Vec<usize> = (0..=MAX_CHANGED).collect();
        for (removed, added) in [(&over[..], &[][..]), (&[][..], &over[..])] {
            let mut accumulator = Accumulator::new(&network);
            let message = panic_message(|| {
                accumulator.update_from(&parent, &network, Color::Black, removed, added);
            });
            assert!(
                message
                    .as_deref()
                    .is_some_and(|m| m.contains("more than MAX_CHANGED inputs changed")),
                "-{} +{}: {message:?}",
                removed.len(),
                added.len()
            );
        }
    }

    /// Copying an accumulator into one of the same network reuses that one's
    /// buffer, and copying it into one of another width still copies it.
    ///
    /// Sabotage: derive `Clone`, or copy into the buffer whatever the shapes
    /// or whenever it is no shorter than the source, and this fails.
    #[test]
    fn a_copy_into_an_accumulator_shaped_alike_reuses_its_buffer() {
        let network = Raw::random(&mut Rng::new(0x5EED_0004), 4, 1, 1).load();
        let mut parent = Accumulator::new(&network);
        for perspective in Color::all() {
            parent.refresh(&network, perspective, [0, INPUT_DIM - 1]);
        }
        let mut child = Accumulator::new(&network);
        assert_ne!(child, parent);
        let buffer = child.values.as_ptr();
        child.clone_from(&parent);
        assert_eq!(child, parent);
        assert_eq!(child.values.as_ptr(), buffer);

        let mut narrow = Accumulator::new(&Raw::zero(2, 1, 1).load());
        narrow.clone_from(&parent);
        assert_eq!(narrow, parent);
        let mut wide = Accumulator::new(&Raw::zero(8, 1, 1).load());
        wide.clone_from(&parent);
        assert_eq!(wide, parent);
    }
}
