//! What a dataset is generated with.

use std::ops::RangeInclusive;

/// Everything that decides a dataset's bytes besides the rev and the shard
/// range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenConfig {
    /// The constructor's name, written into the manifest. One token.
    pub name: String,
    /// The depth of every labelling search.
    pub label_depth: u32,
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
    /// Generation 0: self-play by the material evaluation.
    ///
    /// ⚠️ Provisional until the first manifest is committed; after that a
    /// change is a new constructor, because a manifest names this one.
    #[must_use]
    pub fn gen0() -> Self {
        Self {
            name: "gen0".to_owned(),
            label_depth: 8,
            hash_mb: 16,
            max_plies: 512,
            random_plies: 8..=16,
            games_per_shard: 256,
            seed: 0x7273_6730_0000_0001,
        }
    }
}
