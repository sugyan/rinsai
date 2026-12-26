//! HalfKP: for each side's view of the board, one input per non-king piece,
//! crossed with the square that side's own king stands on.
//!
//! The numbering is this crate's own. ⚠️ A renumbering that keeps both
//! `HALFKP` and [`INPUT_DIM`] loads every earlier network with its inputs
//! reassigned.

use shogi_core::{Color, Hand, Piece, PieceKind, Square};

/// What one shogi set holds of each hand kind, indexed by
/// [`PieceKind::array_index`]: pawn, lance, knight, silver, gold, bishop, rook.
const SET: [u8; Hand::NUM_HAND_PIECES] = [18, 4, 4, 4, 4, 2, 2];

const fn set_total() -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < SET.len() {
        total += SET[i] as usize;
        i += 1;
    }
    total
}

/// The most inputs one side's view can have active: one per non-king piece of
/// a set, wherever it is.
///
/// ⚠️ A network's accumulator bound is checked against this, so a position
/// holding more than one set's pieces can overflow it.
pub const MAX_ACTIVE: usize = set_total();

/// The kinds a piece on the board is told apart by. The four promoted minor
/// pieces move as a gold does, and share its inputs.
const BOARD_KINDS: usize = 9;

/// One owner's hand inputs: an ordinal for every non-king piece a set holds.
const HAND_SLOTS: usize = set_total();

/// Where each hand kind's ordinals start among one owner's hand inputs.
const HAND_OFFSET: [usize; Hand::NUM_HAND_PIECES] = {
    let mut offset = [0; Hand::NUM_HAND_PIECES];
    let mut i = 1;
    while i < offset.len() {
        offset[i] = offset[i - 1] + SET[i - 1] as usize;
        i += 1;
    }
    offset
};

/// Where the hand inputs start within one king square's block.
const HAND_BASE: usize = 2 * BOARD_KINDS * Square::NUM;

/// The inputs one king square's block holds: both owners' pieces on every
/// square, then both owners' hands.
const PIECE_INPUTS: usize = HAND_BASE + 2 * HAND_SLOTS;

/// How many inputs one side's view has.
pub const INPUT_DIM: usize = Square::NUM * PIECE_INPUTS;

/// Which of the [`BOARD_KINDS`] `kind` is, or `None` for a king.
fn board_kind(kind: PieceKind) -> Option<usize> {
    Some(match kind {
        PieceKind::Pawn => 0,
        PieceKind::Lance => 1,
        PieceKind::Knight => 2,
        PieceKind::Silver => 3,
        PieceKind::Gold
        | PieceKind::ProPawn
        | PieceKind::ProLance
        | PieceKind::ProKnight
        | PieceKind::ProSilver => 4,
        PieceKind::Bishop => 5,
        PieceKind::ProBishop => 6,
        PieceKind::Rook => 7,
        PieceKind::ProRook => 8,
        PieceKind::King => return None,
    })
}

/// `square` as `perspective` sees it: Black's view is the board's own, and
/// White's is turned through 180°.
fn relative(perspective: Color, square: Square) -> usize {
    match perspective {
        Color::Black => square.array_index(),
        Color::White => square.flip().array_index(),
    }
}

/// 0 for `perspective`'s own pieces, 1 for the opponent's.
fn side(perspective: Color, owner: Color) -> usize {
    usize::from(owner != perspective)
}

/// Where the block of `perspective`'s king standing on `king` starts.
fn block(perspective: Color, king: Square) -> usize {
    relative(perspective, king) * PIECE_INPUTS
}

/// The input of `piece` standing on `square`, in the view of `perspective`,
/// whose king stands on `king`. `None` for a king, which is never an input.
pub fn board_index(
    perspective: Color,
    king: Square,
    piece: Piece,
    square: Square,
) -> Option<usize> {
    let kind = board_kind(piece.piece_kind())?;
    let within = (side(perspective, piece.color()) * BOARD_KINDS + kind) * Square::NUM
        + relative(perspective, square);
    Some(block(perspective, king) + within)
}

/// The input of the `ordinal`-th piece of `kind`, counting from 1, in `owner`'s
/// hand, in the view of `perspective`, whose king stands on `king`. A promoted
/// `kind` is read as the kind it goes back to hand as.
///
/// `None` for a king, for ordinal 0, and past what a set holds of `kind`.
///
/// ⚠️ A hand holding n of a kind has ordinals 1 to n active. So a capture
/// turns on ordinal `count + 1`, and a drop turns off ordinal `count`, where
/// `count` is what the hand held of the unpromoted kind before the move.
pub fn hand_index(
    perspective: Color,
    king: Square,
    owner: Color,
    kind: PieceKind,
    ordinal: u8,
) -> Option<usize> {
    let slot = kind.unpromote().unwrap_or(kind).array_index();
    let held = *SET.get(slot)?;
    if ordinal == 0 || ordinal > held {
        return None;
    }
    let within = HAND_BASE
        + side(perspective, owner) * HAND_SLOTS
        + HAND_OFFSET[slot]
        + usize::from(ordinal - 1);
    Some(block(perspective, king) + within)
}

/// Every input active in the view of `perspective`, whose king stands on
/// `king`, of a position with `board`'s pieces and `hands`, indexed by
/// [`Color::array_index`]. `board` may include the kings.
///
/// ⚠️ At most [`MAX_ACTIVE`] of them only for a position within one shogi set:
/// a hand is cut at a set's count, and the board is not.
///
/// Panics on a `board` of more pieces than there are squares.
pub fn active_features(
    perspective: Color,
    king: Square,
    board: impl IntoIterator<Item = (Square, Piece)>,
    hands: [Hand; 2],
) -> ActiveFeatures {
    let mut features = ActiveFeatures {
        inputs: [0; MAX_LISTED],
        len: 0,
        next: 0,
    };
    for (square, piece) in board {
        if let Some(input) = board_index(perspective, king, piece, square) {
            features.push(input);
        }
    }
    for owner in Color::all() {
        let hand = hands[owner.array_index()];
        for kind in Hand::all_hand_pieces() {
            let count = hand.count(kind).unwrap_or(0);
            if let Some(first) = hand_index(perspective, king, owner, kind, 1) {
                let held = count.min(SET[kind.array_index()]);
                for ordinal in 0..usize::from(held) {
                    features.push(first + ordinal);
                }
            }
        }
    }
    features
}

/// The most inputs [`active_features`] lists: a piece on every square, and
/// two full hands.
const MAX_LISTED: usize = Square::NUM + 2 * HAND_SLOTS;

/// The inputs [`active_features`] found, in the order it found them.
#[derive(Clone, Debug)]
pub struct ActiveFeatures {
    inputs: [u32; MAX_LISTED],
    len: usize,
    next: usize,
}

impl ActiveFeatures {
    fn push(&mut self, input: usize) {
        assert!(self.len < MAX_LISTED, "more pieces than squares");
        self.inputs[self.len] = u32::try_from(input).expect("an input below INPUT_DIM");
        self.len += 1;
    }
}

impl Iterator for ActiveFeatures {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let input = *self.inputs[..self.len].get(self.next)?;
        self.next += 1;
        Some(input as usize)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.len - self.next;
        (left, Some(left))
    }
}

impl ExactSizeIterator for ActiveFeatures {}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::testing::{MATSURI, active, position};

    /// One piece of each kind `board_index` tells apart.
    const BOARD_REPRESENTATIVES: [PieceKind; BOARD_KINDS] = [
        PieceKind::Pawn,
        PieceKind::Lance,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
        PieceKind::Bishop,
        PieceKind::ProBishop,
        PieceKind::Rook,
        PieceKind::ProRook,
    ];

    /// In both views, every input belongs to exactly one king square with one
    /// owner's piece of one board kind on one square, or with one owner's
    /// ordinal of one hand kind: none is shared, none unreached, none past
    /// `INPUT_DIM`.
    ///
    /// Sabotage: start the hand inputs one earlier (`HAND_BASE - 1`), or make a
    /// king's block one input wider or one narrower, and this fails.
    #[test]
    fn the_inputs_number_every_piece_placement_exactly_once() {
        for perspective in Color::all() {
            let mut hits = vec![0u8; INPUT_DIM];
            for king in Square::all() {
                for owner in Color::all() {
                    for kind in BOARD_REPRESENTATIVES {
                        for square in Square::all() {
                            let piece = Piece::new(kind, owner);
                            let index =
                                board_index(perspective, king, piece, square).expect("not a king");
                            hits[index] += 1;
                        }
                    }
                    for kind in Hand::all_hand_pieces() {
                        for ordinal in 1..=SET[kind.array_index()] {
                            let index = hand_index(perspective, king, owner, kind, ordinal)
                                .expect("within a set");
                            hits[index] += 1;
                        }
                    }
                }
            }
            let wrong = hits.iter().filter(|&&n| n != 1).count();
            assert_eq!(
                wrong, 0,
                "{perspective:?}: {wrong} inputs not hit exactly once"
            );
        }
    }

    /// One placement of each board kind and one ordinal of each hand kind,
    /// spread over both owners and both views, keep their inputs: a
    /// renumbering that moves one of them fails here even when it stays
    /// one-to-one and alike in both views.
    ///
    /// Sabotage: turn Black's view instead of White's, or White's by
    /// reflecting its ranks; number the opponent's pieces first, on the board,
    /// in hand, or both; place a king's block, or a board square, in the other
    /// view; order a board placement by kind before side; count a hand's
    /// ordinals down; or swap pawns with lances, silvers with bishops, or the
    /// silvers' ordinals with the golds' in hand — and this fails.
    #[test]
    fn the_numbering_keeps_its_pinned_inputs_where_they_were() {
        use Color::{Black, White};
        use PieceKind::{Bishop, Gold, Knight, Lance, Pawn, ProBishop, ProRook, Rook, Silver};
        let king = |perspective| match perspective {
            Black => Square::SQ_5I,
            White => Square::SQ_4B,
        };
        for (perspective, owner, kind, square, expected) in [
            (Black, Black, Pawn, Square::SQ_2G, 67_511),
            (Black, Black, Lance, Square::SQ_9C, 67_651),
            (Black, White, Knight, Square::SQ_7C, 68_443),
            (Black, White, Silver, Square::SQ_4F, 68_500),
            (White, White, Gold, Square::SQ_6D, 80_124),
            (White, White, Bishop, Square::SQ_3D, 80_232),
            (White, Black, ProBishop, Square::SQ_8B, 80_999),
            (White, Black, Rook, Square::SQ_2H, 81_128),
            (White, White, ProRook, Square::SQ_9C, 80_422),
        ] {
            let piece = Piece::new(kind, owner);
            assert_eq!(
                board_index(perspective, king(perspective), piece, square),
                Some(expected),
                "{perspective:?}: {piece:?} on {square:?}"
            );
        }
        for (perspective, owner, kind, ordinal, expected) in [
            (Black, Black, Pawn, 1, 68_954),
            (Black, Black, Lance, 1, 68_972),
            (Black, White, Knight, 1, 69_014),
            (Black, White, Silver, 2, 69_019),
            (White, White, Gold, 1, 81_256),
            (White, Black, Bishop, 1, 81_298),
            (White, White, Rook, 2, 81_263),
        ] {
            assert_eq!(
                hand_index(perspective, king(perspective), owner, kind, ordinal),
                Some(expected),
                "{perspective:?}: {owner:?}'s {kind:?} {ordinal}"
            );
        }
    }

    /// The four promoted minor pieces take a gold's input, every other kind
    /// keeps its own, and a king has none.
    ///
    /// Sabotage: read a promoted silver as a silver, which the numbering tests
    /// pass; fold a promoted bishop into gold; or give a dragon no input — and
    /// this fails.
    #[test]
    fn only_the_promoted_minor_pieces_share_a_golds_inputs() {
        let king = Square::SQ_5I;
        let square = Square::SQ_3D;
        let index = |kind| board_index(Color::Black, king, Piece::new(kind, Color::Black), square);
        let gold = index(PieceKind::Gold).expect("not a king");
        let mut own = HashSet::new();
        for kind in PieceKind::all() {
            match kind {
                PieceKind::King => assert_eq!(index(kind), None),
                PieceKind::ProPawn
                | PieceKind::ProLance
                | PieceKind::ProKnight
                | PieceKind::ProSilver => assert_eq!(index(kind), Some(gold), "{kind:?}"),
                _ => assert!(
                    own.insert(index(kind).expect("not a king")),
                    "{kind:?} shares an input"
                ),
            }
        }
        assert_eq!(own.len(), BOARD_KINDS);
    }

    /// A full set activates one input per non-king piece in each view, all of
    /// them distinct, and two lone kings activate none. The second position
    /// holds a whole set in one hand, which fills every ordinal range.
    ///
    /// Sabotage: count a hand of n as ordinals 1 to n - 1, or count Black's hand
    /// twice, and this fails.
    #[test]
    fn a_full_set_activates_one_input_per_non_king_piece() {
        for (sfen, expected) in [
            ("startpos", MAX_ACTIVE),
            ("sfen 4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1", MAX_ACTIVE),
            (MATSURI, MAX_ACTIVE),
            ("sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1", 0),
        ] {
            let position = position(sfen);
            for perspective in Color::all() {
                let inputs = active(&position, perspective);
                let distinct: HashSet<_> = inputs.iter().collect();
                assert_eq!(inputs.len(), expected, "{sfen}, {perspective:?}");
                assert_eq!(distinct.len(), expected, "{sfen}, {perspective:?}");
            }
        }
    }

    /// A hand of n activates ordinals 1 to n, and there is no ordinal 0 and none
    /// past a set's count.
    ///
    /// Sabotage: count a hand from ordinal 0, let `hand_index` take one ordinal
    /// past a set's count, or have it skip the unpromotion, and this fails.
    #[test]
    fn a_hand_of_n_activates_its_first_n_ordinals() {
        let king = Square::SQ_5I;
        let ordinal = |kind, n| hand_index(Color::Black, king, Color::Black, kind, n);
        let position = position("sfen 4k4/9/9/9/9/9/9/9/4K4 b 3P 1");
        let expected: Vec<_> = (1..=3)
            .map(|n| ordinal(PieceKind::Pawn, n).expect("within a set"))
            .collect();
        assert_eq!(active(&position, Color::Black), expected);

        assert_eq!(ordinal(PieceKind::Pawn, 0), None);
        assert!(ordinal(PieceKind::Pawn, 18).is_some());
        assert_eq!(ordinal(PieceKind::Pawn, 19), None);
        assert!(ordinal(PieceKind::Rook, 2).is_some());
        assert_eq!(ordinal(PieceKind::Rook, 3), None);
        assert_eq!(ordinal(PieceKind::ProRook, 1), ordinal(PieceKind::Rook, 1));
        assert_eq!(ordinal(PieceKind::King, 1), None);
    }

    /// A hand holding more of a kind than a set does activates what a set's
    /// count does: 20 pawns as 18, and 3 rooks as 2.
    ///
    /// Sabotage: drop the cut at a set's count in `active_features` and this
    /// fails.
    #[test]
    fn a_hand_past_a_set_is_cut_at_the_sets_count() {
        let hand = |pawns, rooks| {
            let mut hand = Hand::new();
            for (kind, n) in [(PieceKind::Pawn, pawns), (PieceKind::Rook, rooks)] {
                for _ in 0..n {
                    hand = hand.added(kind).expect("a hand kind");
                }
            }
            hand
        };
        let king = Square::SQ_5I;
        let inputs = |hand| -> Vec<usize> {
            active_features(Color::Black, king, [], [hand, Hand::new()]).collect()
        };
        assert_eq!(inputs(hand(20, 3)), inputs(hand(18, 2)));
        assert_eq!(inputs(hand(18, 2)).len(), 20);
    }
}
