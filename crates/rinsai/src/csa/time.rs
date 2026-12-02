//! Both players' clocks, kept in the server's own unit and charged only from
//! the time the server says each move took.

use std::time::Duration;

use rinsai_search::Limits;
use shogi_core::Color;

/// One side's time control, in the server's unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TimeRule {
    /// How long one unit is, in milliseconds.
    pub(crate) unit_ms: u64,
    pub(crate) total: u64,
    pub(crate) byoyomi: u64,
    pub(crate) increment: u64,
}

impl TimeRule {
    fn duration(&self, units: u64) -> Duration {
        Duration::from_millis(units.saturating_mul(self.unit_ms))
    }
}

/// A move took longer than the clock it was charged to allowed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Overrun;

#[derive(Clone, Debug)]
pub(crate) struct Clocks {
    rules: [TimeRule; 2],
    /// Main time left, in units.
    left: [u64; 2],
}

impl Clocks {
    pub(crate) fn new(rules: [TimeRule; 2]) -> Self {
        Self {
            left: [rules[0].total, rules[1].total],
            rules,
        }
    }

    /// Charges `side` for a move the server timed at `units`.
    ///
    /// ⚠️ **The increment is credited before the move**, as floodgate does:
    /// a clock that credits it afterwards declares a flag fall the server never
    /// did. An `Overrun` therefore means this model and the server disagree,
    /// since the server accepted the move.
    pub(crate) fn charge(&mut self, side: Color, units: u64) -> Result<(), Overrun> {
        let i = side.array_index();
        let rule = self.rules[i];
        let main = self.left[i].saturating_add(rule.increment);
        if units <= main {
            self.left[i] = main - units;
            return Ok(());
        }
        self.left[i] = 0;
        if units - main <= rule.byoyomi {
            Ok(())
        } else {
            Err(Overrun)
        }
    }

    /// The limits a search for `mover` runs under. The mover's clock field
    /// carries the increment it is about to be credited, so the engine's cap on
    /// what it may spend is the server's own.
    pub(crate) fn limits(&self, mover: Color) -> Limits {
        let field = |side: Color| {
            let i = side.array_index();
            let credit = if side == mover {
                self.rules[i].increment
            } else {
                0
            };
            Some(self.rules[i].duration(self.left[i].saturating_add(credit)))
        };
        let increment = |side: Color| {
            let rule = self.rules[side.array_index()];
            Some(rule.duration(rule.increment))
        };
        let rule = self.rules[mover.array_index()];
        Limits {
            btime: field(Color::Black),
            wtime: field(Color::White),
            binc: increment(Color::Black),
            winc: increment(Color::White),
            byoyomi: (rule.byoyomi > 0).then(|| rule.duration(rule.byoyomi)),
            ..Limits::default()
        }
    }

    /// `elapsed` in `side`'s units, rounded up: what to charge for a move the
    /// server gave no time for.
    pub(crate) fn units_up(&self, side: Color, elapsed: Duration) -> u64 {
        let unit = self.rules[side.array_index()].unit_ms.max(1);
        u64::try_from(elapsed.as_millis())
            .unwrap_or(u64::MAX)
            .div_ceil(unit)
    }

    /// Main time `side` has left, for the log.
    pub(crate) fn left(&self, side: Color) -> Duration {
        let i = side.array_index();
        self.rules[i].duration(self.left[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLOODGATE: TimeRule = TimeRule {
        unit_ms: 1000,
        total: 300,
        byoyomi: 0,
        increment: 10,
    };

    /// The committed floodgate record whose clock says when the increment is
    /// credited.
    const RECORD: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../xtask/tests/fixtures/floodgate/2026-06-01/\
         wdoor+floodgate-300-10F+62KIN_Suisho11_4c+kahm768+20260601080001.csa"
    ));

    /// Each move's side and the `T` the server charged it, in order.
    fn charges() -> Vec<(Color, u64)> {
        let mut out = Vec::new();
        let mut side = None;
        for line in RECORD.lines() {
            if line.starts_with('+') && line.len() == 7 {
                side = Some(Color::Black);
            } else if line.starts_with('-') && line.len() == 7 {
                side = Some(Color::White);
            } else if let Some(t) = line.strip_prefix('T').and_then(|t| t.parse().ok()) {
                out.push((side.take().unwrap(), t));
            }
        }
        out
    }

    /// Replaying a whole floodgate game's times flags nobody, because the
    /// server flagged nobody. The record is chosen for White's 45th and 46th
    /// moves, where it had used more than 300 s plus an increment for every
    /// *earlier* move, so crediting the increment after the move flags it.
    /// That property is asserted first, so that the day the fixture stops
    /// having it this test says so instead of passing on nothing.
    ///
    /// Sabotage: crediting the increment after the move in `Clocks::charge`
    /// fails this at ply 90, White's 45th move.
    #[test]
    fn a_real_game_replays_without_a_flag_fall() {
        let charges = charges();
        let white: Vec<u64> = charges
            .iter()
            .filter(|(side, _)| *side == Color::White)
            .map(|(_, t)| *t)
            .collect();
        let used_by = |n: usize| white[..n].iter().sum::<u64>();
        assert!(used_by(45) > 300 + 44 * 10 && used_by(45) <= 300 + 45 * 10);
        assert!(used_by(46) > 300 + 45 * 10 && used_by(46) <= 300 + 46 * 10);

        let mut clocks = Clocks::new([FLOODGATE; 2]);
        for (ply, (side, t)) in charges.iter().enumerate() {
            assert_eq!(clocks.charge(*side, *t), Ok(()), "ply {}", ply + 1);
        }
    }

    /// The engine caps its spend at the clock field of the side to move, so
    /// that field has to be the mover's, carrying the credit it is owed.
    #[test]
    fn the_movers_field_carries_its_credit_for_either_colour() {
        let mut clocks = Clocks::new([FLOODGATE; 2]);
        clocks.charge(Color::Black, 50).unwrap();
        let black = clocks.limits(Color::Black);
        assert_eq!(black.btime, Some(Duration::from_secs(260 + 10)));
        assert_eq!(black.wtime, Some(Duration::from_secs(300)));
        let white = clocks.limits(Color::White);
        assert_eq!(white.btime, Some(Duration::from_secs(260)));
        assert_eq!(white.wtime, Some(Duration::from_secs(300 + 10)));
        for limits in [black, white] {
            assert_eq!(limits.binc, Some(Duration::from_secs(10)));
            assert_eq!(limits.winc, Some(Duration::from_secs(10)));
            assert_eq!(limits.byoyomi, None);
        }
    }

    #[test]
    fn byoyomi_is_spent_only_once_main_time_is_gone() {
        let rule = TimeRule {
            unit_ms: 1000,
            total: 60,
            byoyomi: 10,
            increment: 0,
        };
        let mut clocks = Clocks::new([rule; 2]);
        assert_eq!(clocks.charge(Color::Black, 55), Ok(()));
        assert_eq!(clocks.left(Color::Black), Duration::from_secs(5));
        // Five seconds of main time, then nine of the ten-second period.
        assert_eq!(clocks.charge(Color::Black, 14), Ok(()));
        assert_eq!(clocks.left(Color::Black), Duration::ZERO);
        assert_eq!(clocks.charge(Color::Black, 10), Ok(()));
        assert_eq!(clocks.charge(Color::Black, 11), Err(Overrun));
        assert_eq!(
            clocks.limits(Color::Black).byoyomi,
            Some(Duration::from_secs(10))
        );
    }
}
