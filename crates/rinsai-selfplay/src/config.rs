//! What a dataset is generated with.

use std::ops::{Range, RangeInclusive};

/// Everything that decides a dataset's bytes besides the rev and the shard
/// range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenConfig {
    /// The constructor's name, written into the manifest. One token.
    pub name: String,
    /// The deepest iteration of every labelling search.
    pub label_depth: u32,
    /// The node budget of every labelling search, if it has one. A position
    /// whose search the budget stops inside depth 1 is played but not
    /// recorded.
    pub label_nodes: Option<u64>,
    /// The transposition table, in MiB.
    pub hash_mb: usize,
    /// A game reaching this many plies from the initial position is a draw.
    pub max_plies: usize,
    /// The random opening's length, drawn uniformly per game.
    pub random_plies: RangeInclusive<u32>,
    /// Games per shard file.
    pub games_per_shard: u64,
    /// The run's seed; `generate --seed` overrides it.
    pub seed: u64,
}

impl GenConfig {
    /// Refuses a config whose manifest would not parse or would misstate the
    /// run: a name that is not one token, a label depth the searcher would
    /// not search at, an empty random-ply range, a shard of no games.
    pub(crate) fn check(&self) -> Result<(), String> {
        if self.name.is_empty() || !self.name.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(format!(
                "config name {:?} is not one token of printable ASCII",
                self.name
            ));
        }
        let deepest = rinsai_search::MAX_DEPTH.unsigned_abs();
        if !(1..=deepest).contains(&self.label_depth) {
            return Err(format!(
                "label depth {} is not in 1..={deepest}, the depths the searcher keeps",
                self.label_depth
            ));
        }
        if self.random_plies.start() > self.random_plies.end() {
            return Err(format!(
                "random plies {}..={} is an empty range",
                self.random_plies.start(),
                self.random_plies.end()
            ));
        }
        if self.games_per_shard == 0 {
            return Err("a shard must hold at least one game".to_owned());
        }
        Ok(())
    }

    /// The indices of shard `shard`'s games, or `None` past what a `u64`
    /// numbers.
    pub(crate) fn games(&self, shard: u64) -> Option<Range<u64>> {
        let first = shard.checked_mul(self.games_per_shard)?;
        Some(first..first.checked_add(self.games_per_shard)?)
    }

    /// Generation 0: self-play by the material evaluation.
    ///
    /// ⚠️ Provisional until the first manifest is committed; after that a
    /// change is a new constructor, because a manifest names this one.
    #[must_use]
    pub fn gen0() -> Self {
        Self {
            name: "gen0".to_owned(),
            label_depth: 6,
            label_nodes: Some(100_000),
            hash_mb: 16,
            max_plies: 512,
            random_plies: 8..=16,
            games_per_shard: 256,
            seed: 0x7273_6730_0000_0001,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each edit breaks one rule `check` holds, and each is refused; the
    /// edges are kept.
    ///
    /// Sabotage: dropping the name's rule, the random plies' or the games',
    /// each alone, turned this red; so did dropping either bound of the label
    /// depth's.
    #[test]
    fn check_refuses_what_a_manifest_cannot_state() {
        assert_eq!(GenConfig::gen0().check(), Ok(()));
        let deepest = rinsai_search::MAX_DEPTH.unsigned_abs();
        for kept in [
            GenConfig {
                label_depth: 1,
                ..GenConfig::gen0()
            },
            GenConfig {
                label_depth: deepest,
                ..GenConfig::gen0()
            },
            GenConfig {
                random_plies: 9..=9,
                ..GenConfig::gen0()
            },
        ] {
            assert_eq!(kept.check(), Ok(()), "{kept:?}");
        }
        for refused in [
            GenConfig {
                name: String::new(),
                ..GenConfig::gen0()
            },
            GenConfig {
                name: "gen 0".to_owned(),
                ..GenConfig::gen0()
            },
            GenConfig {
                name: "gen0\n".to_owned(),
                ..GenConfig::gen0()
            },
            GenConfig {
                label_depth: 0,
                ..GenConfig::gen0()
            },
            GenConfig {
                label_depth: deepest + 1,
                ..GenConfig::gen0()
            },
            GenConfig {
                random_plies: RangeInclusive::new(16, 8),
                ..GenConfig::gen0()
            },
            GenConfig {
                games_per_shard: 0,
                ..GenConfig::gen0()
            },
        ] {
            assert!(refused.check().is_err(), "{refused:?}");
        }
    }
}
