//! CSA move notation: `+7776FU` is a colour, the from-square (`00` for a drop),
//! the to-square, and the piece kind **after** the move.

use std::fmt;

use rinsai_search::shunsai::Position;
use shogi_core::{Color, Move, Piece, PieceKind, Square};

/// One move as CSA writes it, before it is read against a board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CsaMove {
    pub(crate) color: Color,
    /// `None` for a drop.
    pub(crate) from: Option<Square>,
    pub(crate) to: Square,
    /// ⚠️ The kind after the move: a promotion writes the promoted kind, so
    /// whether the move promotes is read off the board.
    pub(crate) piece: PieceKind,
}

impl CsaMove {
    /// Reads one token such as `+7776FU`, with nothing after it.
    pub(crate) fn parse(token: &str) -> Option<Self> {
        let bytes = token.as_bytes();
        if bytes.len() != 7 || !bytes[1..5].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let color = match bytes[0] {
            b'+' => Color::Black,
            b'-' => Color::White,
            _ => return None,
        };
        let digit = |i: usize| bytes[i] - b'0';
        let from = match (digit(1), digit(2)) {
            (0, 0) => None,
            (file, rank) => Some(Square::new(file, rank)?),
        };
        Some(Self {
            color,
            from,
            to: Square::new(digit(3), digit(4))?,
            piece: piece_kind(token.get(5..)?)?,
        })
    }

    /// The move this names when `board`'s side to move plays it. Legality is
    /// not checked here; `Game::push_move` and `is_legal` do that.
    pub(crate) fn to_move(self, board: &Position) -> Result<Move, String> {
        if self.color != board.side_to_move() {
            return Err(format!("{self} is not the side to move's move"));
        }
        let Some(from) = self.from else {
            return match self.piece {
                PieceKind::Pawn
                | PieceKind::Lance
                | PieceKind::Knight
                | PieceKind::Silver
                | PieceKind::Gold
                | PieceKind::Bishop
                | PieceKind::Rook => Ok(Move::Drop {
                    piece: Piece::new(self.piece, self.color),
                    to: self.to,
                }),
                _ => Err(format!("{self} drops a piece that is never in hand")),
            };
        };
        let Some(moving) = board.piece_at(from) else {
            return Err(format!("{self} moves from an empty square"));
        };
        let (before, color) = moving.to_parts();
        if color != self.color {
            return Err(format!("{self} moves the other side's piece"));
        }
        let promote = if before == self.piece {
            false
        } else if before.promote() == Some(self.piece) {
            true
        } else {
            return Err(format!("{self} names a {before:?} as a {:?}", self.piece));
        };
        Ok(Move::Normal {
            from,
            to: self.to,
            promote,
        })
    }

    /// How `mv` is written when `board`'s side to move plays it, or `None` if
    /// it cannot be: no piece of that side where `mv` starts, or a promotion of
    /// a piece that cannot promote.
    pub(crate) fn from_move(mv: Move, board: &Position) -> Option<Self> {
        let color = board.side_to_move();
        Some(match mv {
            Move::Drop { piece, to } => Self {
                color,
                from: None,
                to,
                piece: piece.piece_kind(),
            },
            Move::Normal { from, to, promote } => {
                let (kind, owner) = board.piece_at(from)?.to_parts();
                if owner != color {
                    return None;
                }
                Self {
                    color,
                    from: Some(from),
                    to,
                    piece: if promote { kind.promote()? } else { kind },
                }
            }
        })
    }
}

impl fmt::Display for CsaMove {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = match self.color {
            Color::Black => '+',
            Color::White => '-',
        };
        let (file, rank) = self.from.map_or((0, 0), |s| (s.file(), s.rank()));
        write!(
            f,
            "{sign}{file}{rank}{}{}{}",
            self.to.file(),
            self.to.rank(),
            piece_code(self.piece)
        )
    }
}

/// The fourteen CSA piece codes, and the kind each names.
const CODES: [(&str, PieceKind); 14] = [
    ("FU", PieceKind::Pawn),
    ("KY", PieceKind::Lance),
    ("KE", PieceKind::Knight),
    ("GI", PieceKind::Silver),
    ("KI", PieceKind::Gold),
    ("KA", PieceKind::Bishop),
    ("HI", PieceKind::Rook),
    ("OU", PieceKind::King),
    ("TO", PieceKind::ProPawn),
    ("NY", PieceKind::ProLance),
    ("NK", PieceKind::ProKnight),
    ("NG", PieceKind::ProSilver),
    ("UM", PieceKind::ProBishop),
    ("RY", PieceKind::ProRook),
];

pub(crate) fn piece_kind(code: &str) -> Option<PieceKind> {
    CODES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, kind)| *kind)
}

pub(crate) fn piece_code(kind: PieceKind) -> &'static str {
    CODES
        .iter()
        .find(|(_, k)| *k == kind)
        .map_or("??", |(code, _)| code)
}

#[cfg(test)]
mod tests {
    use rinsai_search::Game;

    use super::*;

    fn game(sfen: &str) -> Game {
        Game::from_usi_position(sfen).unwrap()
    }

    /// Six promoted pieces, all of the side to move: their codes name a
    /// promoted kind on moves that do not promote.
    const PROMOTED: &str = "sfen 4k4/9/9/9/9/9/2+P+S+N+L3/1+B5+R1/4K4 b - 1";

    /// Every legal move of a position survives writing and reading back, and
    /// the text is the shape CSA wants. The matsuri position is drop-heavy, the
    /// 593-move one has promotions and non-promotions from the same squares,
    /// the next is the same after a capture, with White to move, and the last
    /// moves pieces that are already promoted.
    #[test]
    fn every_legal_move_round_trips() {
        for position in [
            "startpos",
            "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "sfen R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1",
            "startpos moves 7g7f 3c3d 8h2b+",
            PROMOTED,
        ] {
            let game = game(position);
            let board = game.position();
            let moves = board.legal_moves();
            assert!(!moves.is_empty(), "{position}");
            for mv in moves {
                let text = CsaMove::from_move(mv, board).unwrap().to_string();
                assert_eq!(text.len(), 7, "{text}");
                let back = CsaMove::parse(&text).unwrap().to_move(board);
                assert_eq!(back, Ok(mv), "{position}: {text}");
            }
        }
    }

    /// A promoted piece moves under its own code without promoting again, one
    /// token per promoted kind, which also ties each of the six codes to its
    /// kind.
    ///
    /// Sabotage, each failing this: `to_move` taking the promotion from the
    /// code alone, `from_move` writing the unpromoted code, and the `NK` and
    /// `NG` rows of `CODES` swapped. The first two also fail
    /// `every_legal_move_round_trips`.
    #[test]
    fn a_promoted_piece_moves_under_its_own_code() {
        let game = game(PROMOTED);
        let board = game.position();
        for (token, from, to) in [
            ("+7776TO", (7, 7), (7, 6)),
            ("+6766NG", (6, 7), (6, 6)),
            ("+5756NK", (5, 7), (5, 6)),
            ("+4746NY", (4, 7), (4, 6)),
            ("+8897UM", (8, 8), (9, 7)),
            ("+2827RY", (2, 8), (2, 7)),
        ] {
            let mv = Move::Normal {
                from: Square::new(from.0, from.1).unwrap(),
                to: Square::new(to.0, to.1).unwrap(),
                promote: false,
            };
            assert_eq!(
                CsaMove::parse(token).unwrap().to_move(board),
                Ok(mv),
                "{token}"
            );
            assert_eq!(CsaMove::from_move(mv, board).unwrap().to_string(), token);
        }
    }

    #[test]
    fn literal_tokens_read_as_the_moves_they_name() {
        let start = game("startpos");
        assert_eq!(
            CsaMove::parse("+7776FU").unwrap().to_move(start.position()),
            Ok(Move::Normal {
                from: Square::new(7, 7).unwrap(),
                to: Square::new(7, 6).unwrap(),
                promote: false,
            })
        );
        // The bishop exchange: the piece code changes, so it promotes.
        let opened = game("startpos moves 7g7f 3c3d");
        assert_eq!(
            CsaMove::parse("+8822UM")
                .unwrap()
                .to_move(opened.position()),
            Ok(Move::Normal {
                from: Square::new(8, 8).unwrap(),
                to: Square::new(2, 2).unwrap(),
                promote: true,
            })
        );
        let dropping = game("sfen 4k4/9/9/9/9/9/9/9/4K4 w b 1");
        assert_eq!(
            CsaMove::parse("-0055KA")
                .unwrap()
                .to_move(dropping.position()),
            Ok(Move::Drop {
                piece: Piece::new(PieceKind::Bishop, Color::White),
                to: Square::new(5, 5).unwrap(),
            })
        );
    }

    #[test]
    fn a_token_that_names_no_move_on_the_board_is_refused() {
        let start = game("startpos");
        let board = start.position();
        for token in [
            "-3334FU", // not the side to move
            "+5554FU", // nothing on the from-square
            "+3334FU", // the other side's piece
            "+7776KY", // a pawn named as a lance
            "+0055TO", // a promoted piece dropped
            "+0055OU", // a king dropped
        ] {
            let mv = CsaMove::parse(token).unwrap();
            assert!(mv.to_move(board).is_err(), "{token}");
        }
    }

    #[test]
    fn text_that_is_not_a_move_token_is_refused() {
        for token in [
            "", "+7776F", "+7776FUX", "*7776FU", "+7a76FU", "+7706FU", "+0776FU", "+7776XX",
            "%TORYO",
        ] {
            assert_eq!(CsaMove::parse(token), None, "{token:?}");
        }
    }
}
