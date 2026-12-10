//! Material evaluation.
//!
//! Counts pieces, weights them, and reports the difference from the side to
//! move. No piece-square tables, no king safety, no mobility.
//!
//! ⚠️ **The values are ours, and that is a licensing property.** Reusing a
//! table from a GPL engine is forbidden, so the ordering is derived from the
//! rules of shogi and everything is rounded to a multiple of five so that
//! nobody mistakes them for fitted values — `every_value_is_a_round_number` is
//! what keeps that true. They are not measured values.

use shogi_core::{Hand, PieceKind};
use shunsai::Position;

use crate::score::Score;

/// What a piece is worth standing on the board, indexed by
/// [`PieceKind::array_index`].
///
/// The king is zero: it is never captured in legal play and both sides have at
/// most one, so pricing it only invites a lone-king fixture to evaluate as a
/// forced win. A promoted minor is worth exactly a gold, because it *moves*
/// exactly as a gold and any other number would be a claim about the position
/// rather than about the material.
const BOARD: [i32; PieceKind::NUM] = [
    100,  // Pawn
    350,  // Lance
    400,  // Knight
    550,  // Silver
    600,  // Gold
    850,  // Bishop
    1000, // Rook
    0,    // King
    600,  // ProPawn      と
    600,  // ProLance     成香
    600,  // ProKnight    成桂
    600,  // ProSilver    成銀
    1150, // ProBishop    馬
    1350, // ProRook      龍
];

/// What the same piece is worth held in hand, indexed the same way. Only the
/// seven droppable kinds are non-zero.
///
/// Every entry is 10–15% above its board counterpart: a piece in hand has
/// maximal optionality and cannot be captured, against the tempo that deploying
/// it costs. Largest for the kinds whose *board* placement is most constrained.
const HAND: [i32; PieceKind::NUM] = [
    115,  // Pawn   +15%
    400,  // Lance  +14%
    450,  // Knight +13%
    610,  // Silver +11%
    660,  // Gold   +10%
    950,  // Bishop +12%
    1100, // Rook   +10%
    0, 0, 0, 0, 0, 0, 0,
];

/// Which evaluation a search reads: this module's material balance, or a
/// network's. Chosen once per search, at the root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Evaluator {
    Material,
    Network,
}

/// What `kind` is worth standing on the board.
///
/// Caller: [`crate::ordering`], which ranks a capture by what it wins and by
/// what wins it.
pub(crate) fn board_value(kind: PieceKind) -> i32 {
    BOARD[kind.array_index()]
}

/// What capturing a `kind` wins: its value on the board, plus its value in the
/// captor's hand — **a promoted piece unpromotes when it is taken**, so a と金
/// is won at a gold's board value and a pawn's hand value.
///
/// Callers: [`crate::ordering`], and [`crate::futility`]'s depth-2 margin.
pub(crate) fn capture_gain(kind: PieceKind) -> i32 {
    BOARD[kind.array_index()] + HAND[kind.unpromote().unwrap_or(kind).array_index()]
}

/// The material balance in centipawns, **from the side to move**.
///
/// Positive is good for whoever is to move; a parent negates its child. ⚠️ No
/// `clamp_to_eval` here on purpose: the largest balance a legal position can
/// hold is far below the lowest band above it, and
/// `no_material_balance_can_reach_the_bands_above_it` asserts it. A clamp would
/// turn a broken value table into a quietly plausible score.
pub(crate) fn evaluate(position: &Position) -> Score {
    let us = position.side_to_move();
    let ours = position.player_bb(us);
    let theirs = position.player_bb(us.flip());

    let mut total: i32 = 0;
    for kind in PieceKind::all() {
        let value = BOARD[kind.array_index()];
        if value == 0 {
            continue; // the king, and only the king
        }
        // `piece_kind_bb` holds both colours, hence the two intersections.
        // ⚠️ `count()` is `Bitboard`'s inherent popcount, not `Iterator::count`
        // — `Bitboard` *is* the iterator, so the two are one method call apart.
        // `expect` rather than `unwrap_or(0)`, because a silent zero is a wrong
        // evaluation nobody would notice.
        let bb = position.piece_kind_bb(kind);
        let ours = i32::try_from((bb & ours).count()).expect("a bitboard holds at most 81 squares");
        let theirs =
            i32::try_from((bb & theirs).count()).expect("a bitboard holds at most 81 squares");
        total += value * (ours - theirs);
    }

    let our_hand = position.hand(us);
    let their_hand = position.hand(us.flip());
    for kind in Hand::all_hand_pieces() {
        let ours = i32::from(our_hand.count(kind).unwrap_or(0));
        let theirs = i32::from(their_hand.count(kind).unwrap_or(0));
        total += HAND[kind.array_index()] * (ours - theirs);
    }

    let score = Score::cp(total);
    debug_assert!(
        score.get().abs() < Score::REPETITION.get(),
        "material evaluation reached a band above the evaluations: {score:?}"
    );
    score
}

#[cfg(test)]
mod tests {
    use shogi_core::{Color, Move, PartialPosition, Square};
    use shogi_usi_parser::FromUsi;

    use super::*;
    use crate::moves::is_legal;

    fn position(sfen: &str) -> Position {
        Position::new(PartialPosition::from_usi(sfen).expect("test SFEN parses"))
    }

    /// The same balance, computed the obvious slow way.
    ///
    /// ⚠️ It reads the **same tables** as [`evaluate`], deliberately: what the
    /// differential checks is the *bitboard traversal*, and duplicating the
    /// numbers would only test that two copies of a typo agree. The numbers are
    /// pinned separately, by `the_table_is_indexed_by_kind`.
    fn evaluate_naively(position: &Position) -> Score {
        let us = position.side_to_move();
        let mut total: i32 = 0;

        for square in Square::all() {
            if let Some(piece) = position.piece_at(square) {
                let (kind, color) = piece.to_parts();
                let value = BOARD[kind.array_index()];
                total += if color == us { value } else { -value };
            }
        }
        for color in Color::all() {
            let hand = position.hand(color);
            for kind in Hand::all_hand_pieces() {
                let value = HAND[kind.array_index()] * i32::from(hand.count(kind).unwrap_or(0));
                total += if color == us { value } else { -value };
            }
        }

        Score::cp(total)
    }

    #[test]
    fn the_initial_position_is_materially_equal() {
        assert_eq!(evaluate(&Position::startpos()), Score::ZERO);
    }

    /// Every value sits where `array_index()` will look for it.
    ///
    /// This is the test that lets the oracle above share the tables: a
    /// mis-ordered array is caught here, by name, rather than by two
    /// implementations agreeing on the same wrong number.
    #[test]
    fn the_table_is_indexed_by_kind() {
        let expected = [
            (PieceKind::Pawn, 100, 115),
            (PieceKind::Lance, 350, 400),
            (PieceKind::Knight, 400, 450),
            (PieceKind::Silver, 550, 610),
            (PieceKind::Gold, 600, 660),
            (PieceKind::Bishop, 850, 950),
            (PieceKind::Rook, 1000, 1100),
            (PieceKind::King, 0, 0),
            (PieceKind::ProPawn, 600, 0),
            (PieceKind::ProLance, 600, 0),
            (PieceKind::ProKnight, 600, 0),
            (PieceKind::ProSilver, 600, 0),
            (PieceKind::ProBishop, 1150, 0),
            (PieceKind::ProRook, 1350, 0),
        ];
        assert_eq!(expected.len(), PieceKind::NUM);
        for (kind, board, hand) in expected {
            assert_eq!(BOARD[kind.array_index()], board, "board value of {kind:?}");
            assert_eq!(HAND[kind.array_index()], hand, "hand value of {kind:?}");
        }
    }

    /// The ordering the rules of shogi force, plus the two modelling choices.
    #[test]
    fn the_table_is_ordered_the_way_shogi_is() {
        let v = |kind: PieceKind| BOARD[kind.array_index()];
        assert!(v(PieceKind::Rook) > v(PieceKind::Bishop));
        assert!(
            v(PieceKind::Bishop) > v(PieceKind::Gold)
                && v(PieceKind::Gold) > v(PieceKind::Silver)
                && v(PieceKind::Silver) > v(PieceKind::Knight)
                && v(PieceKind::Knight) > v(PieceKind::Lance)
                && v(PieceKind::Lance) > v(PieceKind::Pawn)
        );
        assert!(v(PieceKind::ProRook) > v(PieceKind::ProBishop));
        assert!(v(PieceKind::ProBishop) > v(PieceKind::Rook));

        // A promoted minor moves exactly as a gold, so it is worth one.
        for kind in [
            PieceKind::ProPawn,
            PieceKind::ProLance,
            PieceKind::ProKnight,
            PieceKind::ProSilver,
        ] {
            assert_eq!(v(kind), v(PieceKind::Gold), "{kind:?}");
        }

        // Held is worth more than placed, for every droppable kind.
        for kind in Hand::all_hand_pieces() {
            let (board, hand) = (BOARD[kind.array_index()], HAND[kind.array_index()]);
            assert!(
                hand > board,
                "{kind:?}: hand {hand} not above board {board}"
            );
            assert!(hand * 100 <= board * 115, "{kind:?}: premium above 15%");
        }
    }

    /// Round numbers, because they are chosen rather than fitted. A value that
    /// is not a multiple of five is a typo or a stray tuning result.
    #[test]
    fn every_value_is_a_round_number() {
        for kind in PieceKind::all() {
            assert_eq!(BOARD[kind.array_index()] % 5, 0, "board {kind:?}");
            assert_eq!(HAND[kind.array_index()] % 5, 0, "hand {kind:?}");
        }
    }

    /// The bound that makes `Score::clamp_to_eval` unnecessary here.
    ///
    /// Every piece, counted at whichever of its three prices is highest, on one
    /// side and none on the other — a balance no legal position can exceed. The
    /// comparison is against the *lowest* band above the evaluations, which is
    /// the repetition band rather than the mate band; clearing that clears both.
    #[test]
    fn no_material_balance_can_reach_the_bands_above_it() {
        let set = [
            (PieceKind::Pawn, 18),
            (PieceKind::Lance, 4),
            (PieceKind::Knight, 4),
            (PieceKind::Silver, 4),
            (PieceKind::Gold, 4),
            (PieceKind::Bishop, 2),
            (PieceKind::Rook, 2),
        ];
        let mut most = 0;
        for (kind, count) in set {
            let promoted = kind.promote().map_or(0, |p| BOARD[p.array_index()]);
            let dearest = BOARD[kind.array_index()]
                .max(HAND[kind.array_index()])
                .max(promoted);
            most += dearest * count;
        }
        assert!(
            most < Score::REPETITION.get(),
            "the largest material balance ({most} cp) reaches the repetition \
             band at {} cp",
            Score::REPETITION.get()
        );
    }

    /// Same board, opposite side to move: the balance flips sign.
    ///
    /// Sabotage: drop the `us`/`us.flip()` distinction in the **hand** loop.
    ///
    /// ⚠️ **Not "either loop"** — the fixture holds a rook in hand and nothing
    /// but the two kings on the board, so the board loop's copy of the same
    /// mistake is invisible here. What catches that one is the oracle
    /// comparison below, on positions with pieces on the board.
    #[test]
    fn evaluation_is_from_the_side_to_move() {
        let black = evaluate(&position("sfen 4k4/9/9/9/9/9/9/9/4K4 b R 1"));
        let white = evaluate(&position("sfen 4k4/9/9/9/9/9/9/9/4K4 w R 1"));
        assert_eq!(black, Score::cp(HAND[PieceKind::Rook.array_index()]));
        assert_eq!(white, -black);
    }

    /// A pass negates the evaluation exactly.
    #[test]
    fn a_pass_negates_the_evaluation() {
        for sfen in [
            "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "sfen 4k4/9/4+P4/4+r4/9/4+B4/4+n4/9/4K4 b GSgs 1",
        ] {
            let mut board = position(sfen);
            let before = evaluate(&board);
            board.do_null_move();
            assert_eq!(evaluate(&board), -before, "{sfen}");
        }
    }

    /// Capturing gains the piece's board value **and** its unpromoted value in
    /// hand — the one non-obvious consequence of the model, and what
    /// [`capture_gain`] exists to state once.
    ///
    /// Sabotage: return the difference rather than the sum from
    /// [`capture_gain`].
    #[test]
    fn a_capture_is_worth_the_board_value_plus_the_hand_value() {
        // A black rook on 5f, a white silver directly above it on 5e.
        let mut board = position("sfen 4k4/9/9/9/4s4/4R4/9/9/4K4 b - 1");
        let before = evaluate(&board);

        let mv = Move::Normal {
            from: Square::new(5, 6).expect("5f"),
            to: Square::new(5, 5).expect("5e"),
            promote: false,
        };
        assert!(is_legal(&board, mv), "the fixture's capture is legal");
        board.do_move(mv);

        // `evaluate` is from the side to move, and that has changed hands, so
        // the gain to the capturing side is the sum rather than the difference.
        let gain = (-evaluate(&board)).get() - before.get();
        assert_eq!(gain, capture_gain(PieceKind::Silver));
    }

    /// The same, for a promoted victim: it goes to the hand unpromoted, so
    /// taking a と金 wins less than taking the gold it moves like.
    #[test]
    fn a_promoted_piece_is_captured_into_the_hand_unpromoted() {
        // A black rook on 5f, a white と金 directly above it on 5e.
        let mut board = position("sfen 4k4/9/9/9/4+p4/4R4/9/9/4K4 b - 1");
        let before = evaluate(&board);

        let mv = Move::Normal {
            from: Square::new(5, 6).expect("5f"),
            to: Square::new(5, 5).expect("5e"),
            promote: false,
        };
        assert!(is_legal(&board, mv), "the fixture's capture is legal");
        board.do_move(mv);

        let gain = (-evaluate(&board)).get() - before.get();
        assert_eq!(gain, capture_gain(PieceKind::ProPawn));
        assert!(
            capture_gain(PieceKind::ProPawn) < capture_gain(PieceKind::Gold),
            "a と金 stopped being cheaper to take than a gold"
        );
    }

    /// The differential, over positions chosen to exercise each half.
    #[test]
    fn the_fast_path_agrees_with_the_oracle() {
        for sfen in [
            "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            // Both sides holding pieces, so the hand half is actually walked.
            "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            // Promoted pieces of both colours.
            "sfen 4k4/9/4+P4/4+r4/9/4+B4/4+n4/9/4K4 b GSgs 1",
            "sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1",
            "sfen 9/9/9/9/9/9/9/9/9 b - 1",
        ] {
            let board = position(sfen);
            assert_eq!(evaluate(&board), evaluate_naively(&board), "{sfen}");
        }
    }

    /// …and over a whole game, so that positions nobody thought to write down
    /// get walked too.
    ///
    /// The generator is five lines inline rather than a `rand` dependency:
    /// every dependency is provenance-scan surface.
    #[test]
    fn the_fast_path_agrees_with_the_oracle_through_a_whole_game() {
        fn next(state: &mut u64) -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        }

        let mut board = Position::startpos();
        let mut state = 0x2026_0806_5348_4f47_u64;
        for ply in 0..200 {
            assert_eq!(
                evaluate(&board),
                evaluate_naively(&board),
                "disagreed at ply {ply} of the playout: {}",
                board.key()
            );
            let moves = board.legal_moves();
            let Ok(len) = u64::try_from(moves.len()) else {
                break;
            };
            if len == 0 {
                break; // mated; there is nothing left to play
            }
            let index = usize::try_from(next(&mut state) % len).expect("index fits");
            board.do_move(moves[index]);
        }
    }
}
