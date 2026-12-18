//! Record format 1: one labelled position in [`RECORD_BYTES`] bytes.
//!
//! This module doc is the format's only specification.
//!
//! | Bytes | Field |
//! |---|---|
//! | 0–1 | score, `i16` little-endian, from the side to move |
//! | 2–3 | best move, `u16` little-endian |
//! | 4–39 | a 288-bit stream; bit `k` is `(byte[4 + k / 8] >> (k % 8)) & 1` |
//!
//! The stream, in order, each field of several bits least significant bit
//! first:
//!
//! * bit 0: side to move, 1 for White;
//! * bits 1–2: the game's result for the side to move — 0 loss, 1 draw,
//!   2 win; 3 is refused;
//! * bit 3: the side to move is in check;
//! * bit 4: the best move captures;
//! * bits 5–85: occupancy. Square code `c = 9 * (file - 1) + rank`, in
//!   `1..=81`, sits at bit `5 + (c - 1)`;
//! * 5 bits per occupied square, in ascending square code: the kind code
//!   (Pawn, Lance, Knight, Silver, Gold, Bishop, Rook 1–7, King 8, the
//!   promoted Pawn, Lance, Knight, Silver, Bishop, Rook 9–14) OR'd with
//!   `colour << 4`, colour 0 for Black;
//! * one owner bit per piece not on the board, 0 for Black. Kinds run Pawn to
//!   Rook in the order above, and within a kind Black's pieces come first, so
//!   a position has exactly one encoding;
//! * zeros to the end.
//!
//! With `N` pieces on the board the stream uses `126 + 4N` bits.
//!
//! **Move code**: bits 0–6 the origin — a square code, or 81 plus the kind
//! code 1–7 for a drop — bits 7–13 the destination's square code, bit 14
//! promotion, bit 15 zero.
//!
//! **Score**: `|v| <= 29999` is centipawns; `±30000` is a 連続王手の千日手
//! won or lost in the tree; `30000 < |v| < 32000` is mate in `32000 - |v|`
//! plies, positive when the side to move mates. Every other value is refused.
//!
//! **Representable positions** hold exactly one king per colour and exactly
//! one full set — 18 pawns, 4 each of lances, knights, silvers and golds,
//! 2 bishops, 2 rooks, a promoted piece counted as its base kind — across
//! the board and both hands.

use std::fmt;

use rinsai_search::Score;
use shogi_core::{Color, Hand, Move, PartialPosition, Piece, PieceKind, Square};

/// Bytes per record.
pub const RECORD_BYTES: usize = 40;

/// The format version a manifest names.
pub const FORMAT: u32 = 1;

const STREAM_BYTES: usize = RECORD_BYTES - 4;
const MAX_ON_BOARD: usize = 40;

/// The hand kinds in stream order, with a full set's count of each.
const SET: [(PieceKind, u32); 7] = [
    (PieceKind::Pawn, 18),
    (PieceKind::Lance, 4),
    (PieceKind::Knight, 4),
    (PieceKind::Silver, 4),
    (PieceKind::Gold, 4),
    (PieceKind::Bishop, 2),
    (PieceKind::Rook, 2),
];

const MATE: i32 = Score::MATE.get();
const REPETITION: i32 = Score::REPETITION.get();

/// The game's result, from the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameResult {
    Loss,
    Draw,
    Win,
}

impl GameResult {
    fn code(self) -> u32 {
        match self {
            Self::Loss => 0,
            Self::Draw => 1,
            Self::Win => 2,
        }
    }
}

impl fmt::Display for GameResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Loss => "loss",
            Self::Draw => "draw",
            Self::Win => "win",
        })
    }
}

/// A stored score, by band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Cp(i16),
    /// A 連続王手の千日手, won when `true`.
    Repetition(bool),
    /// Mate in this many plies, positive when the side to move mates.
    Mate(i32),
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Cp(cp) => write!(f, "cp {cp}"),
            Self::Repetition(true) => f.write_str("repetition win"),
            Self::Repetition(false) => f.write_str("repetition loss"),
            Self::Mate(plies) => write!(f, "mate {plies}"),
        }
    }
}

/// A decoded record.
#[derive(Clone, Debug)]
pub struct Record {
    /// Move number 1 and no last move: neither is stored.
    pub position: PartialPosition,
    pub label: Label,
    pub mv: Move,
    pub result: GameResult,
    pub in_check: bool,
    pub capture: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// Not one king per colour and one full set.
    Unrepresentable(String),
    /// A score in no band: between the evaluations and the mates, or past
    /// them.
    Score(i32),
    /// A drop of the other colour's piece, which the move code cannot carry.
    ForeignDrop,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unrepresentable(why) => write!(f, "unrepresentable position: {why}"),
            Self::Score(v) => write!(f, "score {v} is in no band"),
            Self::ForeignDrop => f.write_str("a drop of the other colour's piece"),
        }
    }
}

impl std::error::Error for EncodeError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    TooManyPieces(usize),
    KindCode(u32),
    /// Not one king per colour and one full set.
    Census(String),
    /// Owner bits not in Black-first order within a kind.
    OwnerOrder,
    Tail,
    Result,
    Move(u16),
    Score(i16),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyPieces(n) => write!(f, "{n} pieces on the board"),
            Self::Score(v) => write!(f, "score {v} is in no band"),
            Self::KindCode(code) => write!(f, "piece code {code:#x}"),
            Self::Census(why) => write!(f, "census: {why}"),
            Self::OwnerOrder => f.write_str("owner bits not in canonical order"),
            Self::Tail => f.write_str("non-zero bits after the stream"),
            Self::Result => f.write_str("result code 3"),
            Self::Move(code) => write!(f, "move code {code:#06x}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Encodes `position` with its label, the move played from it, and the game's
/// result for its side to move. The two flags are computed here.
pub fn encode(
    position: &PartialPosition,
    score: Score,
    mv: Move,
    result: GameResult,
) -> Result<[u8; RECORD_BYTES], EncodeError> {
    let stored = score_code(score)?;
    let stm = position.side_to_move();
    if let Move::Drop { piece, .. } = mv
        && piece.color() != stm
    {
        return Err(EncodeError::ForeignDrop);
    }
    let off_board = census(position).map_err(EncodeError::Unrepresentable)?;

    let mut w = Writer {
        bytes: [0; STREAM_BYTES],
        at: 0,
    };
    w.put(u32::from(stm == Color::White), 1);
    w.put(result.code(), 2);
    w.put(u32::from(rinsai_game::in_check(position, stm)), 1);
    let capture = matches!(mv, Move::Normal { to, .. } if position.piece_at(to).is_some());
    w.put(u32::from(capture), 1);
    for square in Square::all() {
        w.put(u32::from(position.piece_at(square).is_some()), 1);
    }
    for square in Square::all() {
        if let Some(piece) = position.piece_at(square) {
            w.put(piece_code(piece), 5);
        }
    }
    for [black, white] in off_board {
        for _ in 0..black {
            w.put(0, 1);
        }
        for _ in 0..white {
            w.put(1, 1);
        }
    }

    let mut out = [0; RECORD_BYTES];
    out[0..2].copy_from_slice(&stored.to_le_bytes());
    out[2..4].copy_from_slice(&move_code(mv).to_le_bytes());
    out[4..].copy_from_slice(&w.bytes);
    Ok(out)
}

/// Decodes a record, refusing every byte string the format does not allow
/// except an illegal move or a wrong flag, which need a position to check.
pub fn decode(bytes: &[u8; RECORD_BYTES]) -> Result<Record, DecodeError> {
    let stored = i16::from_le_bytes([bytes[0], bytes[1]]);
    let code = u16::from_le_bytes([bytes[2], bytes[3]]);
    let mut stream = [0; STREAM_BYTES];
    stream.copy_from_slice(&bytes[4..]);
    let mut r = Reader {
        bytes: stream,
        at: 0,
    };

    let stm = if r.take(1) == 1 {
        Color::White
    } else {
        Color::Black
    };
    let result = match r.take(2) {
        0 => GameResult::Loss,
        1 => GameResult::Draw,
        2 => GameResult::Win,
        _ => return Err(DecodeError::Result),
    };
    let in_check = r.take(1) == 1;
    let capture = r.take(1) == 1;

    let occupied: Vec<Square> = Square::all().filter(|_| r.take(1) == 1).collect();
    if occupied.len() > MAX_ON_BOARD {
        return Err(DecodeError::TooManyPieces(occupied.len()));
    }
    let mut position = PartialPosition::empty();
    position.side_to_move_set(stm);
    for &square in &occupied {
        let code = r.take(5);
        let piece = piece_of(code).ok_or(DecodeError::KindCode(code))?;
        position.piece_set(square, Some(piece));
    }
    let mut missing = board_census(&position).map_err(DecodeError::Census)?;
    for (count, &(kind, total)) in missing.iter_mut().zip(&SET) {
        *count = total
            .checked_sub(*count)
            .ok_or_else(|| DecodeError::Census(format!("too many {kind:?} on the board")))?;
    }
    for (&(kind, _), &count) in SET.iter().zip(&missing) {
        let mut seen_white = false;
        for _ in 0..count {
            let color = if r.take(1) == 1 {
                seen_white = true;
                Color::White
            } else if seen_white {
                return Err(DecodeError::OwnerOrder);
            } else {
                Color::Black
            };
            let hand = position.hand_of_a_player_mut(color);
            *hand = hand.added(kind).expect("a hand kind");
        }
    }
    if !r.rest_is_zero() {
        return Err(DecodeError::Tail);
    }

    Ok(Record {
        label: label_of(stored)?,
        mv: move_of(code, stm).ok_or(DecodeError::Move(code))?,
        position,
        result,
        in_check,
        capture,
    })
}

/// A move's code: bits 0–6 the origin, 7–13 the destination, 14 promotion.
///
/// It is also the order random openings sort legal moves into, so it must
/// stay injective on the moves of one position.
pub(crate) fn move_code(mv: Move) -> u16 {
    let (from, to, promote) = match mv {
        Move::Normal { from, to, promote } => (u16::from(from.index()), to, promote),
        Move::Drop { piece, to } => (81 + kind_code(piece.piece_kind()), to, false),
    };
    from | u16::from(to.index()) << 7 | u16::from(promote) << 14
}

fn move_of(code: u16, stm: Color) -> Option<Move> {
    if code >> 15 != 0 {
        return None;
    }
    let origin = (code & 0x7f) as u8;
    let to = Square::from_u8(((code >> 7) & 0x7f) as u8)?;
    let promote = code >> 14 & 1 == 1;
    match origin {
        1..=81 => Some(Move::Normal {
            from: Square::from_u8(origin)?,
            to,
            promote,
        }),
        82..=88 if !promote => {
            let kind = SET[usize::from(origin - 82)].0;
            Some(Move::Drop {
                piece: Piece::new(kind, stm),
                to,
            })
        }
        _ => None,
    }
}

fn score_code(score: Score) -> Result<i16, EncodeError> {
    let v = score.get();
    let stored = if v.abs() >= MATE {
        return Err(EncodeError::Score(v));
    } else if let Some(plies) = score.mate_plies() {
        let distance = MATE - plies.abs();
        if plies >= 0 { distance } else { -distance }
    } else if score == Score::REPETITION {
        REPETITION
    } else if score == -Score::REPETITION {
        -REPETITION
    } else if v.abs() < REPETITION {
        v
    } else {
        return Err(EncodeError::Score(v));
    };
    Ok(i16::try_from(stored).expect("every band fits in an i16"))
}

fn label_of(stored: i16) -> Result<Label, DecodeError> {
    let v = i32::from(stored);
    Ok(if v.abs() < REPETITION {
        Label::Cp(stored)
    } else if v.abs() == REPETITION {
        Label::Repetition(v > 0)
    } else if v.abs() < MATE {
        let plies = MATE - v.abs();
        Label::Mate(if v > 0 { plies } else { -plies })
    } else {
        return Err(DecodeError::Score(stored));
    })
}

/// The off-board count of each hand kind, Black's then White's, or why the
/// position is not representable.
fn census(position: &PartialPosition) -> Result<[[u32; 2]; 7], String> {
    let on_board = board_census(position)?;
    let mut off = [[0; 2]; 7];
    for (index, &(kind, total)) in SET.iter().enumerate() {
        let black = hand_count(position.hand_of_a_player(Color::Black), kind);
        let white = hand_count(position.hand_of_a_player(Color::White), kind);
        if on_board[index] + black + white != total {
            return Err(format!(
                "{kind:?}: {} on the board and {black} + {white} in hand, not {total}",
                on_board[index]
            ));
        }
        off[index] = [black, white];
    }
    Ok(off)
}

/// Pieces on the board per hand kind, promoted counted as base, after
/// checking one king per colour.
fn board_census(position: &PartialPosition) -> Result<[u32; 7], String> {
    let mut counts = [0; 7];
    let mut kings = [0; 2];
    for square in Square::all() {
        let Some(piece) = position.piece_at(square) else {
            continue;
        };
        let kind = piece.piece_kind();
        if kind == PieceKind::King {
            kings[piece.color().array_index()] += 1;
            continue;
        }
        let base = kind.unpromote().unwrap_or(kind);
        let index = SET
            .iter()
            .position(|&(k, _)| k == base)
            .expect("every non-king kind demotes to a hand kind");
        counts[index] += 1;
    }
    if kings != [1, 1] {
        return Err(format!("kings per colour {kings:?}, not one each"));
    }
    Ok(counts)
}

fn hand_count(hand: Hand, kind: PieceKind) -> u32 {
    u32::from(hand.count(kind).expect("a hand kind"))
}

fn kind_code(kind: PieceKind) -> u16 {
    match kind {
        PieceKind::Pawn => 1,
        PieceKind::Lance => 2,
        PieceKind::Knight => 3,
        PieceKind::Silver => 4,
        PieceKind::Gold => 5,
        PieceKind::Bishop => 6,
        PieceKind::Rook => 7,
        PieceKind::King => 8,
        PieceKind::ProPawn => 9,
        PieceKind::ProLance => 10,
        PieceKind::ProKnight => 11,
        PieceKind::ProSilver => 12,
        PieceKind::ProBishop => 13,
        PieceKind::ProRook => 14,
    }
}

const KINDS: [PieceKind; 14] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
    PieceKind::King,
    PieceKind::ProPawn,
    PieceKind::ProLance,
    PieceKind::ProKnight,
    PieceKind::ProSilver,
    PieceKind::ProBishop,
    PieceKind::ProRook,
];

fn piece_code(piece: Piece) -> u32 {
    u32::from(kind_code(piece.piece_kind())) | u32::from(piece.color() == Color::White) << 4
}

fn piece_of(code: u32) -> Option<Piece> {
    let kind = *KINDS.get((code & 0xf).checked_sub(1)? as usize)?;
    let color = if code >> 4 == 1 {
        Color::White
    } else {
        Color::Black
    };
    Some(Piece::new(kind, color))
}

struct Writer {
    bytes: [u8; STREAM_BYTES],
    at: usize,
}

impl Writer {
    fn put(&mut self, value: u32, bits: usize) {
        for i in 0..bits {
            if value >> i & 1 == 1 {
                self.bytes[self.at / 8] |= 1 << (self.at % 8);
            }
            self.at += 1;
        }
    }
}

struct Reader {
    bytes: [u8; STREAM_BYTES],
    at: usize,
}

impl Reader {
    /// The caller keeps the read inside the stream.
    fn take(&mut self, bits: usize) -> u32 {
        let mut value = 0;
        for i in 0..bits {
            value |= u32::from(self.bytes[self.at / 8] >> (self.at % 8) & 1) << i;
            self.at += 1;
        }
        value
    }

    fn rest_is_zero(&self) -> bool {
        (self.at..STREAM_BYTES * 8).all(|k| self.bytes[k / 8] >> (k % 8) & 1 == 0)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rinsai_game::position_key;
    use rinsai_search::MAX_PLY;
    use shogi_core::ToUsi;

    use super::*;
    use crate::rng::game_stream;

    const MATSURI: &str =
        "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";

    fn partial(args: &str) -> PartialPosition {
        rinsai_game::Game::from_usi_position(args)
            .expect("the fixture parses")
            .position()
            .clone()
    }

    fn sq(file: u8, rank: u8) -> Square {
        Square::new(file, rank).expect("on the board")
    }

    fn bit(record: &[u8; RECORD_BYTES], k: usize) -> bool {
        record[4 + k / 8] >> (k % 8) & 1 == 1
    }

    fn flip(record: &mut [u8; RECORD_BYTES], k: usize) {
        record[4 + k / 8] ^= 1 << (k % 8);
    }

    fn pawn_push() -> Move {
        Move::Normal {
            from: sq(7, 7),
            to: sq(7, 6),
            promote: false,
        }
    }

    fn startpos_record() -> [u8; RECORD_BYTES] {
        encode(
            &PartialPosition::startpos(),
            Score::cp(37),
            pawn_push(),
            GameResult::Win,
        )
        .expect("startpos is a full set")
    }

    /// The first bit of piece `i`'s code, `n` pieces on the board.
    fn piece_bit(i: usize) -> usize {
        5 + 81 + 5 * i
    }

    /// Catches any asymmetry between the two directions, on the positions
    /// random play reaches — promotions, captures, hands of both colours at
    /// once, checks, each asserted reached — and every legal move's code in
    /// each.
    #[test]
    fn random_play_round_trips_every_position_and_move() {
        let mut records = 0;
        // Promotions, captures, both hands held, checks.
        let mut reached = [0; 4];
        for game in 0..12 {
            let mut stream = game_stream(0xC0DE, game);
            let mut referee = rinsai_game::Game::startpos();
            let mut search = rinsai_search::Game::from_startpos();
            while referee.outcome().is_none() && referee.ply() < 300 {
                let position = referee.position().clone();
                let mut moves = search.position().legal_moves();
                moves.sort_by_key(|&mv| move_code(mv));
                let codes: HashSet<u16> = moves.iter().map(|&mv| move_code(mv)).collect();
                assert_eq!(codes.len(), moves.len(), "two moves share a code");
                for &mv in &moves {
                    assert_eq!(move_of(move_code(mv), position.side_to_move()), Some(mv));
                }

                let mv = moves[stream.below(moves.len())];
                let score = Score::cp(i32::try_from(stream.below(4001)).expect("small") - 2000);
                let result = [GameResult::Loss, GameResult::Draw, GameResult::Win][stream.below(3)];
                let bytes = encode(&position, score, mv, result).expect("a full set");
                let decoded = decode(&bytes).expect("encoded bytes decode");
                assert_eq!(position_key(&decoded.position), position_key(&position));
                assert_eq!(decoded.mv, mv);
                assert_eq!(decoded.result, result);
                assert_eq!(
                    decoded.label,
                    Label::Cp(i16::try_from(score.get()).expect("small"))
                );
                assert_eq!(decoded.in_check, search.in_check());
                assert_eq!(
                    decoded.capture,
                    position.piece_at(mv.to()).is_some() && !mv.is_drop()
                );
                assert_eq!(
                    encode(&decoded.position, score, mv, result),
                    Ok(bytes),
                    "re-encoding moved a byte"
                );
                records += 1;
                let held = Color::all().map(|c| position.hand_of_a_player(c) != Hand::new());
                for (count, seen) in reached.iter_mut().zip([
                    matches!(mv, Move::Normal { promote: true, .. }),
                    decoded.capture,
                    held == [true, true],
                    decoded.in_check,
                ]) {
                    *count += usize::from(seen);
                }

                referee.play(mv).expect("shunsai's move is legal");
                search.push_move(mv).expect("its own move is legal");
            }
        }
        assert!(
            records > 1000,
            "too few positions to mean anything: {records}"
        );
        assert!(reached.iter().all(|&n| n > 0), "{reached:?}");
    }

    /// Frozen bytes: any change to the layout moves them. The structural
    /// asserts say what the literal holds, so it is not only checked against
    /// itself.
    #[test]
    fn startpos_encodes_to_its_frozen_bytes() {
        let record = startpos_record();
        assert_eq!(&record[0..2], &37i16.to_le_bytes());
        assert_eq!(u16::from_le_bytes([record[2], record[3]]), 61 | 60 << 7);
        assert!(!bit(&record, 0), "Black to move");
        assert_eq!(
            (bit(&record, 1), bit(&record, 2)),
            (false, true),
            "result code 2, a win"
        );
        assert!(!bit(&record, 3) && !bit(&record, 4), "no check, no capture");
        assert!(bit(&record, 5), "1a is occupied");
        assert!(!bit(&record, 5 + 3), "1d is empty");
        let first: u32 = (0..5)
            .map(|i| u32::from(bit(&record, piece_bit(0) + i)) << i)
            .sum();
        assert_eq!(first, 2 | 1 << 4, "1a holds White's lance");
        assert_eq!(
            record,
            [
                0x25, 0x00, 0x3d, 0x1e, 0xa4, 0xe8, 0xf1, 0xa2, 0x45, 0x8b, 0x16, 0x2d, 0x7a, 0xbc,
                0xa8, 0x8c, 0x41, 0x4c, 0x1b, 0xc3, 0x19, 0x34, 0x06, 0x52, 0x63, 0x28, 0x38, 0x06,
                0x54, 0x63, 0x28, 0x34, 0x06, 0x32, 0x6f, 0x0c, 0x66, 0xc8, 0x18, 0x04,
            ]
        );
    }

    /// The matsuri position: a full set with a promoted pawn, both hands and
    /// White to move, with a drop the test chose and checked.
    #[test]
    fn the_matsuri_position_encodes_to_its_frozen_bytes() {
        let position = partial(MATSURI);
        let drop = Move::Drop {
            piece: Piece::new(PieceKind::Knight, Color::White),
            to: sq(3, 2),
        };
        let search = rinsai_search::Game::from_usi_position(MATSURI).expect("parses");
        assert!(rinsai_search::is_legal(search.position(), drop));
        let record =
            encode(&position, Score::cp(-123), drop, GameResult::Loss).expect("a full set");
        assert_eq!(
            u16::from_le_bytes([record[2], record[3]]),
            (81 + 3) | 20 << 7,
            "a knight drop on 3b"
        );
        assert!(bit(&record, 0), "White to move");
        assert_eq!((bit(&record, 1), bit(&record, 2)), (false, false), "a loss");
        assert_eq!(
            record,
            [
                0x85, 0xff, 0x54, 0x0a, 0x61, 0xe5, 0x56, 0xb8, 0x06, 0x00, 0xd0, 0x60, 0x01, 0x32,
                0xb9, 0xc4, 0x31, 0x88, 0x59, 0x43, 0x24, 0x88, 0x84, 0x62, 0x13, 0x89, 0xc1, 0xce,
                0x18, 0xc2, 0x90, 0x31, 0x1c, 0xf1, 0x17, 0x00, 0x00, 0x00, 0x00, 0x00,
            ]
        );
        assert_eq!(drop.to_usi_owned(), "N*3b");
    }

    fn label_of_score(score: Score) -> Result<(i16, Label), EncodeError> {
        let bytes = encode(
            &PartialPosition::startpos(),
            score,
            pawn_push(),
            GameResult::Draw,
        )?;
        let stored = i16::from_le_bytes([bytes[0], bytes[1]]);
        Ok((stored, decode(&bytes).expect("decodes").label))
    }

    /// Each band's edges, through the search's own constructors.
    #[test]
    fn every_score_lands_in_its_band() {
        assert_eq!(
            label_of_score(Score::cp(29_999)),
            Ok((29_999, Label::Cp(29_999)))
        );
        assert_eq!(
            label_of_score(Score::cp(-29_999)),
            Ok((-29_999, Label::Cp(-29_999)))
        );
        assert_eq!(label_of_score(Score::ZERO), Ok((0, Label::Cp(0))));
        assert_eq!(
            label_of_score(Score::REPETITION),
            Ok((30_000, Label::Repetition(true)))
        );
        assert_eq!(
            label_of_score(-Score::REPETITION),
            Ok((-30_000, Label::Repetition(false)))
        );
        assert_eq!(
            label_of_score(Score::mate_in(5)),
            Ok((31_995, Label::Mate(5)))
        );
        assert_eq!(
            label_of_score(Score::mated_in(4)),
            Ok((-31_996, Label::Mate(-4)))
        );
        assert_eq!(
            label_of_score(Score::mate_in(1)),
            Ok((31_999, Label::Mate(1)))
        );
        assert_eq!(
            label_of_score(Score::mated_in(1)),
            Ok((-31_999, Label::Mate(-1)))
        );
        assert_eq!(
            label_of_score(Score::mate_in(MAX_PLY)),
            Ok((31_872, Label::Mate(128)))
        );
        assert_eq!(
            label_of_score(Score::mated_in(MAX_PLY)),
            Ok((-31_872, Label::Mate(-128)))
        );
    }

    /// Between the bands, and past them, is refused rather than clamped. A
    /// mate in 0 is past them: its sign is lost, and no record carries one.
    ///
    /// Sabotage: letting `score_code` take `±MATE` again turned this red.
    #[test]
    fn a_score_in_no_band_is_refused() {
        for v in [
            30_001,
            -30_001,
            31_000,
            -31_871,
            Score::MATE.get(),
            -Score::MATE.get(),
            Score::INFINITE.get(),
            -Score::INFINITE.get(),
        ] {
            assert_eq!(
                label_of_score(Score::cp(v)),
                Err(EncodeError::Score(v)),
                "{v}"
            );
        }
    }

    /// Every stored value from 32000 out is refused rather than read as a mate
    /// of the wrong sign, and the mate band's edges decode to their plies.
    ///
    /// Sabotage: stretching `label_of`'s mate band over every value turned
    /// this red at -32768.
    #[test]
    fn a_stored_score_past_the_mates_is_refused() {
        let label = |v: i16| {
            let mut bytes = startpos_record();
            bytes[0..2].copy_from_slice(&v.to_le_bytes());
            decode(&bytes).map(|r| r.label)
        };
        for v in i16::MIN..=i16::MAX {
            assert_eq!(label(v).is_err(), i32::from(v).abs() >= 32_000, "{v}");
        }
        assert_eq!(label(32_767), Err(DecodeError::Score(32_767)));
        assert_eq!(label(31_999), Ok(Label::Mate(1)));
        assert_eq!(label(-31_999), Ok(Label::Mate(-1)));
        assert_eq!(label(30_001), Ok(Label::Mate(1_999)));
        assert_eq!(label(-30_001), Ok(Label::Mate(-1_999)));
    }

    #[test]
    fn a_position_that_is_not_one_full_set_is_refused() {
        let sparse = partial("sfen 8k/9/6N2/6NN1/9/8p/9/9/K7L b - 1");
        assert!(matches!(
            encode(&sparse, Score::ZERO, pawn_push(), GameResult::Draw),
            Err(EncodeError::Unrepresentable(_))
        ));
        let mut two_kings = PartialPosition::startpos();
        two_kings.piece_set(sq(5, 9), Some(Piece::new(PieceKind::Gold, Color::Black)));
        two_kings.piece_set(sq(4, 9), Some(Piece::new(PieceKind::King, Color::Black)));
        two_kings.piece_set(sq(6, 9), Some(Piece::new(PieceKind::King, Color::Black)));
        assert!(matches!(
            encode(&two_kings, Score::ZERO, pawn_push(), GameResult::Draw),
            Err(EncodeError::Unrepresentable(_))
        ));
    }

    #[test]
    fn a_drop_of_the_other_colours_piece_is_refused() {
        let drop = Move::Drop {
            piece: Piece::new(PieceKind::Gold, Color::Black),
            to: sq(5, 5),
        };
        assert_eq!(
            encode(&partial(MATSURI), Score::ZERO, drop, GameResult::Draw),
            Err(EncodeError::ForeignDrop)
        );
    }

    fn with_move(code: u16) -> [u8; RECORD_BYTES] {
        let mut record = startpos_record();
        record[2..4].copy_from_slice(&code.to_le_bytes());
        record
    }

    /// Each malformed move code, on an otherwise valid record.
    #[test]
    fn a_malformed_move_is_refused() {
        let to = 60 << 7;
        for code in [
            61 | to | 1 << 15,
            82 | to | 1 << 14,
            61,
            61 | 82 << 7,
            to,
            89 | to,
        ] {
            assert_eq!(
                decode(&with_move(code)).map(|_| ()),
                Err(DecodeError::Move(code))
            );
        }
        assert!(
            decode(&with_move(82 | to)).is_ok(),
            "a pawn drop's code is well formed"
        );
    }

    #[test]
    fn result_code_three_is_refused() {
        let mut record = startpos_record();
        flip(&mut record, 1);
        assert_eq!(decode(&record).map(|_| ()), Err(DecodeError::Result));
    }

    #[test]
    fn a_bad_piece_code_is_refused() {
        let mut record = startpos_record();
        // White's lance on 1a, 0b10010, becomes 0b10000 and then 0b11111.
        flip(&mut record, piece_bit(0) + 1);
        assert_eq!(
            decode(&record).map(|_| ()),
            Err(DecodeError::KindCode(0x10))
        );
        let mut record = startpos_record();
        for i in [0, 2, 3] {
            flip(&mut record, piece_bit(0) + i);
        }
        assert_eq!(
            decode(&record).map(|_| ()),
            Err(DecodeError::KindCode(0x1f))
        );
    }

    #[test]
    fn a_census_mismatch_is_refused() {
        let mut record = startpos_record();
        // The lance on 1a, code 2, becomes a gold, code 5: five golds.
        flip(&mut record, piece_bit(0));
        flip(&mut record, piece_bit(0) + 1);
        flip(&mut record, piece_bit(0) + 2);
        assert!(matches!(decode(&record), Err(DecodeError::Census(_))));
    }

    /// Catches an owner bit read before every count is checked: with every
    /// piece of startpos but the kings a rook of its colour, the pawns' owner
    /// bits would run past the stream.
    ///
    /// Sabotage: checking each kind's count just before reading that kind's
    /// owner bits turned this red, with a panic.
    #[test]
    fn a_surplus_is_refused_before_any_owner_bit_is_read() {
        let position = PartialPosition::startpos();
        let mut record = startpos_record();
        let pieces = Square::all().filter_map(|s| position.piece_at(s));
        for (i, piece) in pieces.enumerate() {
            if piece.piece_kind() != PieceKind::King {
                let rook = Piece::new(PieceKind::Rook, piece.color());
                let change = piece_code(piece) ^ piece_code(rook);
                for b in (0..5).filter(|&b| change >> b & 1 == 1) {
                    flip(&mut record, piece_bit(i) + b);
                }
            }
        }
        let on_board = Square::all()
            .filter(|&s| position.piece_at(s).is_some())
            .count();
        let code = |i: usize| {
            (0..5).fold(0, |code, b| {
                code | u32::from(bit(&record, piece_bit(i) + b)) << b
            })
        };
        let pawn = piece_code(Piece::new(PieceKind::Pawn, Color::Black));
        assert!(
            (0..on_board).all(|i| code(i) & 15 != pawn),
            "a pawn is left"
        );
        assert!(
            piece_bit(on_board) + SET[0].1 as usize > STREAM_BYTES * 8,
            "the pawns' owner bits fit in the stream"
        );
        assert_eq!(
            decode(&record).map(|_| ()),
            Err(DecodeError::Census("too many Rook on the board".to_owned()))
        );
    }

    #[test]
    fn more_than_forty_pieces_on_the_board_is_refused() {
        let mut record = startpos_record();
        // 1d is empty at startpos.
        flip(&mut record, 5 + 3);
        assert_eq!(
            decode(&record).map(|_| ()),
            Err(DecodeError::TooManyPieces(41))
        );
    }

    /// The matsuri position holds one gold in each hand, so its gold owner
    /// bits are `0 1`; swapped, they spell the same hands in the other order.
    ///
    /// Sabotage: deleting the `seen_white` refusal in `decode` turned this red.
    /// Writing Black's owner bits as 1 and White's as 0 in `encode` turned
    /// this, the matsuri golden bytes and the random-play round trip red.
    #[test]
    fn owner_bits_out_of_order_are_refused() {
        let position = partial(MATSURI);
        let drop = Move::Drop {
            piece: Piece::new(PieceKind::Knight, Color::White),
            to: sq(3, 2),
        };
        let mut record =
            encode(&position, Score::ZERO, drop, GameResult::Draw).expect("a full set");
        let on_board = Square::all()
            .filter(|&s| position.piece_at(s).is_some())
            .count();
        let before_gold: u32 = SET[..4]
            .iter()
            .map(|&(kind, _)| {
                hand_count(position.hand_of_a_player(Color::Black), kind)
                    + hand_count(position.hand_of_a_player(Color::White), kind)
            })
            .sum();
        let gold = piece_bit(on_board) + before_gold as usize;
        assert_eq!((bit(&record, gold), bit(&record, gold + 1)), (false, true));
        flip(&mut record, gold);
        flip(&mut record, gold + 1);
        assert_eq!(decode(&record).map(|_| ()), Err(DecodeError::OwnerOrder));
    }

    #[test]
    fn a_non_zero_tail_is_refused() {
        let mut record = startpos_record();
        flip(&mut record, 287);
        assert_eq!(decode(&record).map(|_| ()), Err(DecodeError::Tail));
    }
}
