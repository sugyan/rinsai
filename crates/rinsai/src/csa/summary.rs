//! The `Game_Summary` a server sends before a game: who plays which side,
//! the time control, and the position, read into a game ready to play on.

use rinsai_search::Game;
use shogi_core::Color;

use super::notation::CsaMove;
use super::position;
use super::time::{Clocks, TimeRule};

/// A game the client can agree to.
#[derive(Debug)]
pub(crate) struct Summary {
    pub(crate) game_id: String,
    pub(crate) us: Color,
    /// `Name+` and `Name-`, for the log.
    pub(crate) names: [String; 2],
    /// The position with every move the block listed already played on it.
    pub(crate) game: Game,
    /// Already charged for those moves.
    pub(crate) clocks: Clocks,
    /// Every line not needed to play, such as `Max_Moves` or a declaration
    /// rule, kept for the log.
    pub(crate) notes: Vec<String>,
}

/// A summary the client cannot play from. `game_id` is what a `REJECT` names.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) game_id: Option<String>,
    pub(crate) reason: String,
}

/// The time fields a side has been given so far.
#[derive(Clone, Copy, Default)]
struct TimeFields {
    unit_ms: Option<u64>,
    total: Option<u64>,
    byoyomi: Option<u64>,
    increment: Option<u64>,
}

enum Section {
    Top,
    /// Inside `BEGIN Time`, which sets both sides, or `Time+` / `Time-`.
    Time(&'static [usize]),
    Position,
}

/// Reads the lines between `BEGIN Game_Summary` and `END Game_Summary`.
pub(crate) fn parse(lines: &[String]) -> Result<Summary, Refusal> {
    let mut game_id: Option<String> = None;
    let mut us = None;
    let mut names = [String::new(), String::new()];
    let mut notes = Vec::new();
    let mut time = [TimeFields::default(); 2];
    let mut position: Option<Vec<String>> = None;
    let mut problem: Option<String> = None;
    let mut section = Section::Top;

    for line in lines {
        let line = line.trim_end();
        match (&section, line) {
            (Section::Position, "END Position") => section = Section::Top,
            (Section::Position, _) => {
                if let Some(block) = position.as_mut() {
                    block.push(line.to_owned());
                }
            }
            (_, "BEGIN Position") => {
                section = Section::Position;
                position = Some(Vec::new());
            }
            (_, "BEGIN Time") => section = Section::Time(&[0, 1]),
            (_, "BEGIN Time+") => section = Section::Time(&[0]),
            (_, "BEGIN Time-") => section = Section::Time(&[1]),
            (Section::Time(_), "END Time" | "END Time+" | "END Time-") => section = Section::Top,
            (Section::Time(sides), _) => match line.split_once(':') {
                Some((key, value)) if TIME_KEYS.contains(&key) => {
                    for &side in *sides {
                        if let Err(e) = set_time(&mut time[side], key, value) {
                            problem.get_or_insert(e);
                        }
                    }
                }
                _ => notes.push(line.to_owned()),
            },
            (Section::Top, _) => match line.split_once(':') {
                Some(("Game_ID", value)) => game_id = Some(value.to_owned()),
                Some(("Your_Turn", value)) => us = color(value),
                Some(("Name+", value)) => names[0] = value.to_owned(),
                Some(("Name-", value)) => names[1] = value.to_owned(),
                _ => notes.push(line.to_owned()),
            },
        }
    }

    let refuse = |reason: String| Refusal {
        game_id: game_id.clone(),
        reason,
    };
    if let Some(problem) = problem {
        return Err(refuse(problem));
    }
    let Some(id) = game_id.clone() else {
        return Err(refuse("the summary names no Game_ID".to_owned()));
    };
    let us = us.ok_or_else(|| refuse("the summary gives no Your_Turn".to_owned()))?;
    let [Some(black), Some(white)] = [rule(time[0]), rule(time[1])] else {
        return Err(refuse("the summary gives a side no Total_Time".to_owned()));
    };
    let block = position.ok_or_else(|| refuse("the summary gives no position".to_owned()))?;
    let block = position::parse(&block).map_err(refuse)?;

    let mut game = Game::from_partial(block.root).map_err(|e| refuse(e.to_string()))?;
    let mut clocks = Clocks::new([black, white]);
    for (token, units) in &block.moves {
        let side = game.side_to_move();
        CsaMove::parse(token)
            .ok_or_else(|| "not a move".to_owned())
            .and_then(|mv| mv.to_move(game.position()))
            .and_then(|mv| game.push_move(mv).map_err(|e| e.to_string()))
            .map_err(|e| refuse(format!("the listed move `{token}`: {e}")))?;
        if clocks.charge(side, units.unwrap_or(0)).is_err() {
            notes.push(format!(
                "`{token}` overran its clock before this client joined"
            ));
        }
    }
    notes.extend(block.notes);
    Ok(Summary {
        game_id: id,
        us,
        names,
        game,
        clocks,
        notes,
    })
}

const TIME_KEYS: [&str; 4] = ["Time_Unit", "Total_Time", "Byoyomi", "Increment"];

fn set_time(fields: &mut TimeFields, key: &str, value: &str) -> Result<(), String> {
    let number = || {
        value
            .parse::<u64>()
            .map_err(|_| format!("`{key}:{value}` is not a whole number"))
    };
    match key {
        "Time_Unit" => {
            fields.unit_ms =
                Some(unit_ms(value).ok_or_else(|| format!("`Time_Unit:{value}` is no unit"))?);
        }
        "Total_Time" => fields.total = Some(number()?),
        "Byoyomi" => fields.byoyomi = Some(number()?),
        _ => fields.increment = Some(number()?),
    }
    Ok(())
}

/// `1sec`, `1min` or `1msec`, or a whole multiple of one, as milliseconds.
fn unit_ms(value: &str) -> Option<u64> {
    let split = value.find(|c: char| !c.is_ascii_digit())?;
    let (count, name) = value.split_at(split);
    let count: u64 = if count.is_empty() {
        1
    } else {
        count.parse().ok()?
    };
    let per = match name {
        "msec" => 1,
        "sec" => 1000,
        "min" => 60_000,
        _ => return None,
    };
    count.checked_mul(per).filter(|&ms| ms > 0)
}

/// A side's rule, once its total is known. ⚠️ Without a `Time_Unit` the
/// summary is read in seconds.
fn rule(fields: TimeFields) -> Option<TimeRule> {
    Some(TimeRule {
        unit_ms: fields.unit_ms.unwrap_or(1000),
        total: fields.total?,
        byoyomi: fields.byoyomi.unwrap_or(0),
        increment: fields.increment.unwrap_or(0),
    })
}

fn color(value: &str) -> Option<Color> {
    match value {
        "+" => Some(Color::Black),
        "-" => Some(Color::White),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// A summary of the shape floodgate's game records describe, written here
    /// rather than copied: 300 s plus 10 s a move, and the initial position.
    const SUMMARY: &str = "\
Protocol_Version:1.2
Protocol_Mode:Server
Format:Shogi 1.0
Declaration:Jishogi 1.1
Game_ID:wdoor+floodgate-300-10F+alpha+beta+20261202120000
Name+:alpha
Name-:beta
Your_Turn:-
Rematch_On_Draw:NO
To_Move:+
Max_Moves:512
BEGIN Time
Time_Unit:1sec
Total_Time:300
Byoyomi:0
Least_Time_Per_Move:0
Increment:10
END Time
BEGIN Position
PI
+
END Position
";

    const ID: &str = "wdoor+floodgate-300-10F+alpha+beta+20261202120000";

    fn summary(text: &str) -> Result<Summary, Refusal> {
        parse(&text.lines().map(str::to_owned).collect::<Vec<_>>())
    }

    #[test]
    fn a_floodgate_shaped_summary_is_read() {
        let found = summary(SUMMARY).unwrap();
        assert_eq!(found.game_id, ID);
        assert_eq!(found.us, Color::White);
        assert_eq!(found.names, ["alpha", "beta"]);
        assert_eq!(found.game.side_to_move(), Color::Black);
        assert_eq!(found.clocks.left(Color::Black), Duration::from_secs(300));
        let limits = found.clocks.limits(Color::White);
        assert_eq!(limits.wtime, Some(Duration::from_secs(310)));
        assert_eq!(limits.winc, Some(Duration::from_secs(10)));
        // What is not needed to play is kept for the log, not dropped.
        assert!(found.notes.iter().any(|n| n == "Declaration:Jishogi 1.1"));
        assert!(found.notes.iter().any(|n| n == "Least_Time_Per_Move:0"));
    }

    /// A game resumed mid-way lists the moves so far, with their times, and
    /// the clocks start already charged for them.
    #[test]
    fn moves_already_played_are_played_and_charged() {
        let text = SUMMARY.replace("PI\n+\n", "PI\n+\n+7776FU,T12\n-3334FU,T3\n");
        let found = summary(&text).unwrap();
        assert_eq!(found.game.moves().len(), 2);
        assert_eq!(
            found.clocks.left(Color::Black),
            Duration::from_secs(300 + 10 - 12)
        );
        assert_eq!(
            found.clocks.left(Color::White),
            Duration::from_secs(300 + 10 - 3)
        );
    }

    #[test]
    fn separate_time_blocks_set_one_side_each() {
        let text = SUMMARY.replace(
            "BEGIN Time\nTime_Unit:1sec\nTotal_Time:300\nByoyomi:0\n\
             Least_Time_Per_Move:0\nIncrement:10\nEND Time\n",
            "BEGIN Time+\nTotal_Time:600\nEND Time+\n\
             BEGIN Time-\nTime_Unit:1min\nTotal_Time:5\nByoyomi:1\nEND Time-\n",
        );
        let found = summary(&text).unwrap();
        assert_eq!(found.clocks.left(Color::Black), Duration::from_secs(600));
        assert_eq!(found.clocks.left(Color::White), Duration::from_secs(300));
        assert_eq!(
            found.clocks.limits(Color::White).byoyomi,
            Some(Duration::from_secs(60))
        );
    }

    /// A refusal still names the game when the summary did, so the client
    /// can answer `REJECT` for it.
    #[test]
    fn a_summary_the_client_cannot_play_is_refused() {
        for (from, to) in [
            ("Your_Turn:-\n", ""),
            ("Total_Time:300\n", ""),
            ("Time_Unit:1sec\n", "Time_Unit:1fortnight\n"),
            ("Increment:10\n", "Increment:ten\n"),
            ("PI\n", "PI55KA\n"),
            ("+\nEND Position", "+\n+5554FU\nEND Position"),
            ("BEGIN Position\nPI\n+\nEND Position\n", ""),
        ] {
            let text = SUMMARY.replace(from, to);
            assert_ne!(text, SUMMARY, "{from:?} is not in the fixture");
            let refusal = summary(&text).unwrap_err();
            assert_eq!(refusal.game_id.as_deref(), Some(ID), "{from:?}");
        }
        let refusal = summary(&SUMMARY.replace("Game_ID:", "Game_Name:")).unwrap_err();
        assert_eq!(refusal.game_id, None);
    }
}
