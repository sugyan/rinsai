//! The position block of a `Game_Summary`: the board as `P1`–`P9` rows or `PI`,
//! pieces placed with `P+`/`P-`, the side to move, and any moves already
//! played from it.

use shogi_core::{Color, PartialPosition, Piece, PieceKind, Square};

use super::notation::piece_kind;

/// What the block says, before the moves are played on a board.
#[derive(Debug)]
pub(crate) struct PositionBlock {
    pub(crate) root: PartialPosition,
    /// Each already-played move's token, and its time if the block gave one.
    pub(crate) moves: Vec<(String, Option<u64>)>,
    /// `Key:Value` lines the block also carried, such as a declaration rule.
    pub(crate) notes: Vec<String>,
}

/// Reads the lines between `BEGIN Position` and `END Position`.
pub(crate) fn parse(lines: &[String]) -> Result<PositionBlock, String> {
    let mut root: Option<PartialPosition> = None;
    let mut side: Option<Color> = None;
    let mut moves: Vec<(String, Option<u64>)> = Vec::new();
    let mut notes = Vec::new();
    for line in lines {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('\'') {
            continue;
        }
        // No row, piece list or move has a colon in it.
        if line.contains(':') {
            notes.push(line.to_owned());
            continue;
        }
        if let Some(rest) = line.strip_prefix("PI") {
            if root.is_some() {
                return Err("`PI` after the board was already given".to_owned());
            }
            root = Some(handicap(rest)?);
        } else if let Some(rest) = line.strip_prefix("P+") {
            place(
                root.get_or_insert_with(PartialPosition::empty),
                Color::Black,
                rest,
            )?;
        } else if let Some(rest) = line.strip_prefix("P-") {
            place(
                root.get_or_insert_with(PartialPosition::empty),
                Color::White,
                rest,
            )?;
        } else if let Some(rank) = line.strip_prefix('P').and_then(|r| r.chars().next()) {
            let rank = rank
                .to_digit(10)
                .filter(|r| (1..=9).contains(r))
                .ok_or_else(|| format!("`{line}` is not a board row"))?;
            row(
                root.get_or_insert_with(PartialPosition::empty),
                rank as u8,
                &line[2..],
            )?;
        } else if line == "+" || line == "-" {
            side = Some(if line == "+" {
                Color::Black
            } else {
                Color::White
            });
        } else if line.starts_with('+') || line.starts_with('-') {
            let mut fields = line.split(',');
            let token = fields.next().unwrap_or_default().to_owned();
            let time = fields.find_map(|f| f.strip_prefix('T')?.parse().ok());
            moves.push((token, time));
        } else if let Some(time) = line.strip_prefix('T').and_then(|t| t.parse().ok()) {
            // A record writes each move's time on a line of its own.
            match moves.last_mut() {
                Some((_, slot)) if slot.is_none() => *slot = Some(time),
                _ => return Err(format!("`{line}` follows no move")),
            }
        } else {
            return Err(format!("`{line}` is not part of a position"));
        }
    }
    let mut root = root.ok_or("the block gives no board")?;
    root.side_to_move_set(side.ok_or("the block gives no side to move")?);
    Ok(PositionBlock { root, moves, notes })
}

/// `PI`, then any squares emptied for a handicap, as `82HI` per piece.
fn handicap(rest: &str) -> Result<PartialPosition, String> {
    let mut root = PartialPosition::startpos();
    for chunk in chunks(rest)? {
        let (square, kind) = square_and_kind(chunk)?;
        let square = square.ok_or_else(|| format!("`{chunk}` removes a piece from no square"))?;
        match root.piece_at(square) {
            Some(piece) if piece.piece_kind() == kind => root.piece_set(square, None),
            _ => return Err(format!("`PI{rest}` removes a piece that is not there")),
        }
    }
    Ok(root)
}

/// `P+`/`P-`: pieces of one side, on a square or with `00` in hand.
fn place(root: &mut PartialPosition, color: Color, rest: &str) -> Result<(), String> {
    for chunk in chunks(rest)? {
        if chunk.ends_with("AL") {
            return Err("`AL`, every remaining piece, is not supported".to_owned());
        }
        match square_and_kind(chunk)? {
            (Some(square), kind) => root.piece_set(square, Some(Piece::new(kind, color))),
            (None, kind) => {
                let hand = root.hand_of_a_player_mut(color);
                *hand = hand
                    .added(kind)
                    .ok_or_else(|| format!("`{chunk}` cannot go in a hand"))?;
            }
        }
    }
    Ok(())
}

/// One board row, files 9 to 1 left to right, three characters a cell. A row
/// may be cut short where its last cells are empty.
fn row(root: &mut PartialPosition, rank: u8, cells: &str) -> Result<(), String> {
    let bytes = cells.as_bytes();
    if !cells.is_ascii() || bytes.len() > 27 {
        return Err(format!("`P{rank}{cells}` is not a board row"));
    }
    for (index, cell) in bytes.chunks(3).enumerate() {
        let square = Square::new(9 - index as u8, rank).ok_or("a row of more than nine cells")?;
        let color = match cell[0] {
            b'+' => Color::Black,
            b'-' => Color::White,
            b' ' if cell[1..].iter().all(|&b| b == b'*' || b == b' ') => continue,
            _ => return Err(format!("`P{rank}{cells}` is not a board row")),
        };
        let kind = std::str::from_utf8(&cell[1..])
            .ok()
            .and_then(piece_kind)
            .ok_or_else(|| format!("`P{rank}{cells}` is not a board row"))?;
        root.piece_set(square, Some(Piece::new(kind, color)));
    }
    Ok(())
}

fn chunks(text: &str) -> Result<Vec<&str>, String> {
    if !text.is_ascii() || !text.len().is_multiple_of(4) {
        return Err(format!("`{text}` is not a list of four-character pieces"));
    }
    Ok((0..text.len())
        .step_by(4)
        .map(|i| &text[i..i + 4])
        .collect())
}

/// `82HI`, or `00KI` for a piece in hand.
fn square_and_kind(chunk: &str) -> Result<(Option<Square>, PieceKind), String> {
    let digits: Vec<u8> = chunk
        .bytes()
        .take(2)
        .map(|b| b.wrapping_sub(b'0'))
        .collect();
    let square = match digits[..] {
        [0, 0] => None,
        [file, rank] => {
            Some(Square::new(file, rank).ok_or_else(|| format!("`{chunk}` names no square"))?)
        }
        _ => return Err(format!("`{chunk}` names no square")),
    };
    let kind = piece_kind(&chunk[2..]).ok_or_else(|| format!("`{chunk}` names no piece"))?;
    Ok((square, kind))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(text: &str) -> Result<PositionBlock, String> {
        parse(&text.lines().map(str::to_owned).collect::<Vec<_>>())
    }

    const HIRATE: &str = "\
P1-KY-KE-GI-KI-OU-KI-GI-KE-KY
P2 * -HI *  *  *  *  * -KA *
P3-FU-FU-FU-FU-FU-FU-FU-FU-FU
P4 *  *  *  *  *  *  *  *  *
P5 *  *  *  *  *  *  *  *  *
P6 *  *  *  *  *  *  *  *  *
P7+FU+FU+FU+FU+FU+FU+FU+FU+FU
P8 * +KA *  *  *  *  * +HI *
P9+KY+KE+GI+KI+OU+KI+GI+KE+KY
+
";

    /// The board rows and the `PI` shorthand name the same initial position,
    /// including when a server trims the empty cells off a row's end.
    #[test]
    fn rows_and_pi_both_give_the_initial_position() {
        let rows = block(HIRATE).unwrap();
        let trimmed = block(
            "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY\nP2 * -HI *  *  *  *  * -KA\n\
             P3-FU-FU-FU-FU-FU-FU-FU-FU-FU\nP4\nP5\nP6\nP7+FU+FU+FU+FU+FU+FU+FU+FU+FU\n\
             P8 * +KA *  *  *  *  * +HI\nP9+KY+KE+GI+KI+OU+KI+GI+KE+KY\n+\n",
        )
        .unwrap();
        let pi = block("PI\n+\n").unwrap();
        for found in [&rows, &trimmed, &pi] {
            assert_eq!(found.root, PartialPosition::startpos());
            assert!(found.moves.is_empty());
        }
    }

    /// Hands, a side to move, notes, and moves with their times — inline as the
    /// protocol sends them, or on a line of their own as a record writes them.
    /// The note is where a server may state its declaration rule.
    #[test]
    fn hands_moves_and_notes_are_read() {
        let text = "Jishogi_Declaration:1.1\nP1 *  *  *  *  *  *  *  * -OU\nP9 *  *  *  * +OU\n\
                    P+00KI00FU\nP-00FU\n-\n-1112OU,T3\n+5958OU\nT4\n";
        let found = block(text).unwrap();
        assert_eq!(found.notes, ["Jishogi_Declaration:1.1"]);
        assert_eq!(found.root.side_to_move(), Color::White);
        let black = found.root.hand_of_a_player(Color::Black);
        assert_eq!(black.count(PieceKind::Gold), Some(1));
        assert_eq!(black.count(PieceKind::Pawn), Some(1));
        assert_eq!(
            found.moves,
            [
                ("-1112OU".to_owned(), Some(3)),
                ("+5958OU".to_owned(), Some(4))
            ]
        );
    }

    #[test]
    fn a_handicap_removes_its_pieces() {
        let found = block("PI82HI22KA\n-\n").unwrap();
        assert_eq!(found.root.piece_at(Square::new(8, 2).unwrap()), None);
        assert_eq!(found.root.piece_at(Square::new(2, 2).unwrap()), None);
        assert!(block("PI55KA\n-\n").is_err(), "nothing stands on 55");
    }

    #[test]
    fn a_block_that_describes_no_position_is_refused() {
        for text in [
            "+\n",                                   // no board
            "PI\n",                                  // no side to move
            "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY-FU\n+\n", // ten cells
            "P1-XX\n+\n",                            // no such piece
            "P+00AL\nPI\n+\n",                       // every remaining piece
            "PI\n+\nT5\n",                           // a time with no move
            "something else\nPI\n+\n",               // not part of a position
        ] {
            assert!(block(text).is_err(), "{text:?}");
        }
    }
}
