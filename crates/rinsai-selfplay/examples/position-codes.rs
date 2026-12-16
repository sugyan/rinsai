//! `position-codes`: for each line of standard input, an SFEN with or without
//! its leading `sfen`, prints the side to move (0 Black, 1 White), the 81
//! squares in the order 1a, 1b, …, 9i, and the pieces in hand, Black's then
//! White's, pawn to rook; all three tab-separated, each list comma-separated.
//! A square holds its piece's `PieceKind` discriminant, plus 16 for White, or
//! 0 when empty.
//!
//! Caller: the trainer's record tests under `train/tests`, for the boards and
//! hands they expect.

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use shogi_core::{Color, Hand, PartialPosition, Piece, Square};
use shogi_usi_parser::FromUsi;

fn main() -> ExitCode {
    if std::env::args_os().len() > 1 {
        eprintln!("usage: position-codes < SFENS");
        return ExitCode::FAILURE;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("position-codes: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut out = io::stdout().lock();
    for (number, line) in io::stdin().lock().lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        let sfen = line.trim();
        let args = if sfen.starts_with("sfen ") {
            sfen.to_owned()
        } else {
            format!("sfen {sfen}")
        };
        let position =
            PartialPosition::from_usi(&args).map_err(|e| format!("line {}: {e:?}", number + 1))?;
        let side = u8::from(position.side_to_move() == Color::White);
        let board = Square::all().map(|square| position.piece_at(square).map_or(0, code));
        let hands = Color::all().into_iter().flat_map(|color| {
            let hand = position.hand_of_a_player(color);
            Hand::all_hand_pieces().map(move |kind| hand.count(kind).expect("a kind a hand holds"))
        });
        writeln!(out, "{side}\t{}\t{}", joined(board), joined(hands)).map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

fn code(piece: Piece) -> u8 {
    piece.piece_kind() as u8 | u8::from(piece.color() == Color::White) << 4
}

fn joined(values: impl Iterator<Item = u8>) -> String {
    values.map(|v| v.to_string()).collect::<Vec<_>>().join(",")
}
