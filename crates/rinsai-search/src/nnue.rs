//! A network's evaluation inside the search: an accumulator per ply.
//!
//! ⚠️ **What a move changes is read off the board on both sides of it**: what
//! moved and what it took before the move is made, by [`Nnue::before_move`],
//! and the rest after, by [`Nnue::enter`]. A caller that skips the first hands
//! the second another move's change.

use core::fmt;
use std::sync::Arc;

use rinsai_nnue::{
    Accumulator, Activations, MAX_CHANGED, Network, active_features, board_index, hand_index,
};
use shogi_core::{Color, Move, Piece, PieceKind};
use shunsai::Position;

use crate::score::{MAX_PLY, Score};

/// What took the position at one ply to the next.
#[derive(Clone, Copy, Debug)]
enum Change {
    Pass,
    Move {
        mv: Move,
        /// What stood on the move's origin, or what it dropped.
        moved: Piece,
        /// What stood on its destination.
        captured: Option<Piece>,
    },
}

/// One network, and the accumulators a search keeps for it.
pub(crate) struct Nnue {
    network: Arc<Network>,
    /// One per ply, the root's at 0.
    accumulators: Vec<Accumulator>,
    activations: Activations,
    /// `changes[ply]` took the position at `ply - 1` to the one at `ply`.
    changes: Vec<Change>,
    /// Whether the current search reads the network: both kings stand on its
    /// root's board. No move in the tree takes a king off it or puts one on.
    active: bool,
    #[cfg(test)]
    audit: Option<Audit>,
}

impl fmt::Debug for Nnue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Nnue")
            .field("network", &self.network)
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

impl Nnue {
    pub(crate) fn new(network: Arc<Network>) -> Self {
        Self {
            accumulators: (0..=MAX_PLY).map(|_| Accumulator::new(&network)).collect(),
            activations: Activations::default(),
            changes: vec![Change::Pass; MAX_PLY + 1],
            network,
            active: false,
            #[cfg(test)]
            audit: None,
        }
    }

    /// Readies a search from `root`: refreshes the root's accumulator, if the
    /// search reads the network at all.
    pub(crate) fn start(&mut self, root: &Position) {
        self.active = Color::all()
            .into_iter()
            .all(|color| root.king_square(color).is_some());
        if self.active {
            for perspective in Color::all() {
                refresh(&self.network, &mut self.accumulators[0], root, perspective);
            }
        }
    }

    /// Whether the current search reads the network.
    pub(crate) fn active(&self) -> bool {
        self.active
    }

    /// Records `mv`, about to be played from `board`, the position at `ply`.
    ///
    /// ⚠️ Before the move is made: it reads what stands on its squares.
    pub(crate) fn before_move(&mut self, ply: usize, board: &Position, mv: Move) {
        let (moved, captured) = match mv {
            Move::Normal { from, to, .. } => (
                board
                    .piece_at(from)
                    .expect("a move from an occupied square"),
                board.piece_at(to),
            ),
            Move::Drop { piece, .. } => (piece, None),
        };
        self.changes[ply + 1] = Change::Move {
            mv,
            moved,
            captured,
        };
    }

    /// Records a pass from the position at `ply`.
    pub(crate) fn before_pass(&mut self, ply: usize) {
        // A network reads the side to move's half first, so unlike material
        // its evaluation does not negate under a pass, and only the search's
        // refusal keeps a pass from answering one.
        debug_assert!(
            !matches!(self.changes[ply], Change::Pass),
            "a pass answered a pass"
        );
        self.changes[ply + 1] = Change::Pass;
    }

    /// Brings the accumulator at `ply` to `board`, the position the change
    /// recorded for `ply` reached, from the one at `ply - 1`.
    pub(crate) fn enter(&mut self, ply: usize, board: &Position) {
        let (parents, rest) = self.accumulators.split_at_mut(ply);
        let parent = &parents[ply - 1];
        let accumulator = &mut rest[0];
        let Change::Move {
            mv,
            moved,
            captured,
        } = self.changes[ply]
        else {
            accumulator.clone_from(parent);
            return;
        };
        let mover = moved.color();
        for perspective in Color::all() {
            // Every input of a view is placed relative to its own king.
            if moved.piece_kind() == PieceKind::King && mover == perspective {
                refresh(&self.network, accumulator, board, perspective);
                continue;
            }
            let king = board
                .king_square(perspective)
                .expect("both kings, which the root was checked for");
            let mut removed = Inputs::default();
            let mut added = Inputs::default();
            match mv {
                Move::Normal { from, to, .. } => {
                    let arrived = board.piece_at(to).expect("the piece that moved");
                    // `None` for both when the other side's king moved.
                    removed.extend(board_index(perspective, king, moved, from));
                    added.extend(board_index(perspective, king, arrived, to));
                    if let Some(captured) = captured {
                        let kind = captured.piece_kind();
                        removed.push(
                            board_index(perspective, king, captured, to)
                                .expect("a king is never captured"),
                        );
                        added.push(
                            hand_index(perspective, king, mover, kind, held(board, mover, kind))
                                .expect("a hand within one set"),
                        );
                    }
                }
                Move::Drop { piece, to } => {
                    let kind = piece.piece_kind();
                    removed.push(
                        hand_index(perspective, king, mover, kind, held(board, mover, kind) + 1)
                            .expect("a hand within one set"),
                    );
                    added.push(
                        board_index(perspective, king, piece, to).expect("a king is never dropped"),
                    );
                }
            }
            accumulator.update_from(
                parent,
                &self.network,
                perspective,
                removed.get(),
                added.get(),
            );
        }
    }

    /// The network's evaluation of `board`, the position at `ply`, for its
    /// side to move, kept inside the evaluation band.
    pub(crate) fn evaluate(&mut self, ply: usize, board: &Position) -> Score {
        let centipawns = self.network.evaluate(
            &self.accumulators[ply],
            board.side_to_move(),
            &mut self.activations,
        );
        let score = Score::cp(centipawns).clamp_to_eval();
        #[cfg(test)]
        if let Some(audit) = &self.audit {
            audit.check(self, ply, board, score);
        }
        score
    }

    /// Starts an [`Audit`] of every evaluation from here on.
    #[cfg(test)]
    pub(crate) fn start_audit(&mut self) {
        self.audit = Some(Audit::default());
    }

    #[cfg(test)]
    pub(crate) fn audit(&self) -> &Audit {
        self.audit.as_ref().expect("an audit was started")
    }
}

/// How many of `kind`, read as the kind it goes back to hand as, `color`
/// holds on `board`.
fn held(board: &Position, color: Color, kind: PieceKind) -> u8 {
    board
        .hand(color)
        .count(kind.unpromote().unwrap_or(kind))
        .expect("a kind a hand holds")
}

/// Refreshes `perspective`'s half of `accumulator` from `board`.
fn refresh(network: &Network, accumulator: &mut Accumulator, board: &Position, perspective: Color) {
    let king = board
        .king_square(perspective)
        .expect("both kings, which the root was checked for");
    let pieces = board.occupied().map(|square| {
        let piece = board.piece_at(square).expect("an occupied square");
        (square, piece)
    });
    let hands = Color::all().map(|color| board.hand(color));
    accumulator.refresh(
        network,
        perspective,
        active_features(perspective, king, pieces, hands),
    );
}

/// The inputs one move turns off, or on, in a view whose own king did not
/// move.
#[derive(Default)]
struct Inputs {
    inputs: [usize; MAX_CHANGED],
    len: usize,
}

impl Inputs {
    fn push(&mut self, input: usize) {
        self.inputs[self.len] = input;
        self.len += 1;
    }

    fn extend(&mut self, input: Option<usize>) {
        if let Some(input) = input {
            self.push(input);
        }
    }

    fn get(&self) -> &[usize] {
        &self.inputs[..self.len]
    }
}

/// Evaluations checked against an accumulator refreshed from the board and
/// read for the side to move, and counted.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct Audit {
    evaluations: core::cell::Cell<u64>,
    after_pass: core::cell::Cell<u64>,
    in_check: core::cell::Cell<u64>,
    deepest: core::cell::Cell<usize>,
}

#[cfg(test)]
impl Audit {
    fn check(&self, nnue: &Nnue, ply: usize, board: &Position, score: Score) {
        let reference = reference(&nnue.network, board);
        assert_eq!(
            nnue.accumulators[ply], reference,
            "the accumulator at ply {ply} is not its board's"
        );
        let centipawns = nnue.network.evaluate(
            &reference,
            board.side_to_move(),
            &mut Activations::default(),
        );
        assert_eq!(
            score,
            Score::cp(centipawns).clamp_to_eval(),
            "the evaluation at ply {ply} is not its side to move's"
        );
        let after_pass = matches!(nnue.changes[ply], Change::Pass);
        self.evaluations.set(self.evaluations.get() + 1);
        self.after_pass
            .set(self.after_pass.get() + u64::from(after_pass));
        self.in_check
            .set(self.in_check.get() + u64::from(board.in_check()));
        self.deepest.set(self.deepest.get().max(ply));
    }

    pub(crate) fn evaluations(&self) -> u64 {
        self.evaluations.get()
    }

    /// The evaluations at a node a pass reached.
    pub(crate) fn after_pass(&self) -> u64 {
        self.after_pass.get()
    }

    /// The evaluations at a node in check.
    pub(crate) fn in_check(&self) -> u64 {
        self.in_check.get()
    }

    /// The deepest ply evaluated at.
    pub(crate) fn deepest(&self) -> usize {
        self.deepest.get()
    }
}

/// `board`'s accumulator, refreshed from nothing by a walk of its own over
/// the squares rather than [`refresh`]'s.
#[cfg(test)]
fn reference(network: &Network, board: &Position) -> Accumulator {
    use shogi_core::Square;

    let mut accumulator = Accumulator::new(network);
    for perspective in [Color::Black, Color::White] {
        let king = board.king_square(perspective).expect("both kings");
        let pieces: Vec<_> = Square::all()
            .filter_map(|square| Some((square, board.piece_at(square)?)))
            .collect();
        let hands = [board.hand(Color::Black), board.hand(Color::White)];
        accumulator.refresh(
            network,
            perspective,
            active_features(perspective, king, pieces, hands),
        );
    }
    accumulator
}

#[cfg(test)]
mod tests {
    use core::ops::ControlFlow;

    use rinsai_nnue::testing::{Raw, Rng, SIMD_SHAPE};
    use shogi_core::PartialPosition;
    use shogi_usi_parser::FromUsi;

    use super::*;

    fn position(sfen: &str) -> Position {
        Position::new(PartialPosition::from_usi(sfen).expect("a fixture parses"))
    }

    fn legal_moves(board: &Position) -> Vec<Move> {
        let mut moves = Vec::new();
        let _ = board.generate_moves(|set| {
            moves.extend(set);
            ControlFlow::Continue(())
        });
        moves
    }

    /// How often a walk made each kind of change whose arithmetic differs
    /// from the others'.
    #[derive(Debug, Default)]
    struct Coverage {
        promoted_captures: u32,
        king_moves: [u32; 2],
        king_captures: u32,
        drops_from_several: u32,
        captures_onto_held: u32,
        promotions: u32,
        passes: u32,
    }

    impl Coverage {
        fn count(&mut self, board: &Position, mv: Move) {
            match mv {
                Move::Normal { from, to, promote } => {
                    let moved = board.piece_at(from).expect("a move from a piece");
                    let captured = board.piece_at(to);
                    if moved.piece_kind() == PieceKind::King {
                        self.king_moves[moved.color().array_index()] += 1;
                        self.king_captures += u32::from(captured.is_some());
                    }
                    if let Some(captured) = captured {
                        let kind = captured.piece_kind();
                        self.promoted_captures += u32::from(kind.unpromote().is_some());
                        self.captures_onto_held += u32::from(held(board, moved.color(), kind) > 0);
                    }
                    self.promotions += u32::from(promote);
                }
                Move::Drop { piece, .. } => {
                    self.drops_from_several +=
                        u32::from(held(board, piece.color(), piece.piece_kind()) >= 2);
                }
            }
        }

        fn assert_complete(&self) {
            let counts = [
                self.promoted_captures,
                self.king_moves[0],
                self.king_moves[1],
                self.king_captures,
                self.drops_from_several,
                self.captures_onto_held,
                self.promotions,
                self.passes,
            ];
            assert!(
                counts.iter().all(|&count| count > 0),
                "the walks left a kind of change untried: {self:?}"
            );
        }
    }

    /// Random walks of legal moves and passes that back up and branch again as
    /// the search does, with the accumulator carried by `before_move`,
    /// `before_pass` and `enter` alone and checked after every move and pass
    /// against one refreshed from the board. The coverage assertion says every
    /// kind of change with arithmetic of its own was made.
    ///
    /// Sabotage: on AVX2, have the update drop its scalar tail or take an
    /// added column off, and this fails.
    #[test]
    fn an_accumulator_carried_by_moves_is_the_one_its_board_refreshes_to() {
        const FIXTURES: [&str; 3] = [
            "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "sfen 9/9/3p1p3/4k4/3P1P3/9/9/4K4/9 b GSgs 1",
        ];
        let (l1, l2, l3) = SIMD_SHAPE;
        let network = Arc::new(Raw::random(&mut Rng::new(1), l1, l2, l3).load());
        let mut nnue = Nnue::new(Arc::clone(&network));
        let mut rng = Rng::new(2);
        let mut coverage = Coverage::default();
        for sfen in FIXTURES {
            for _ in 0..20 {
                let mut board = position(sfen);
                nnue.start(&board);
                assert!(nnue.active());
                // What took each ply to the next: a move and its undo, or a
                // pass.
                let mut line = Vec::new();
                for _ in 0..300 {
                    let ply = line.len();
                    let moves = legal_moves(&board);
                    if ply == MAX_PLY || moves.is_empty() || (ply > 0 && rng.below(8) == 0) {
                        for _ in 0..=rng.below(ply) {
                            match line.pop() {
                                Some(Some((mv, undo))) => board.undo_move(mv, undo),
                                Some(None) => board.undo_null_move(),
                                None => {}
                            }
                        }
                        continue;
                    }
                    // Never at the root and never twice running, as in the
                    // search.
                    let passed = matches!(line.last(), None | Some(None));
                    if !passed && !board.in_check() && rng.below(8) == 0 {
                        nnue.before_pass(ply);
                        board.do_null_move();
                        line.push(None);
                        coverage.passes += 1;
                    } else {
                        let mv = moves[rng.below(moves.len())];
                        coverage.count(&board, mv);
                        nnue.before_move(ply, &board, mv);
                        let undo = board.do_move(mv);
                        line.push(Some((mv, undo)));
                    }
                    nnue.enter(ply + 1, &board);
                    assert_eq!(
                        nnue.accumulators[ply + 1],
                        reference(&network, &board),
                        "{sfen}, ply {}",
                        ply + 1
                    );
                }
            }
        }
        coverage.assert_complete();
    }

    #[test]
    fn a_search_from_a_root_without_both_kings_does_not_read_the_network() {
        let mut nnue = Nnue::new(Arc::new(Raw::constant(0).load()));
        for (sfen, active) in [
            ("sfen 4k4/9/9/9/9/9/9/9/9 b R 1", false),
            ("sfen 9/9/9/9/9/9/9/9/4K4 w r 1", false),
            ("sfen 4k4/9/9/9/9/9/9/9/4K4 b R 1", true),
        ] {
            nnue.start(&position(sfen));
            assert_eq!(nnue.active(), active, "{sfen}");
        }
    }

    #[test]
    fn an_evaluation_is_kept_inside_the_evaluation_band() {
        let board = Position::startpos();
        for (centipawns, expected) in [
            (i32::MAX, Score::REPETITION - 1),
            (-i32::MAX, -(Score::REPETITION - 1)),
            (1234, Score::cp(1234)),
        ] {
            let mut nnue = Nnue::new(Arc::new(Raw::constant(centipawns).load()));
            nnue.start(&board);
            assert_eq!(nnue.evaluate(0, &board), expected, "{centipawns}");
        }
    }
}
