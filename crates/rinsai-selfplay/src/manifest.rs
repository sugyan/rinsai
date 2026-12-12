//! A run's manifest: the config, the rev, and each shard's record count and
//! SHA-256.
//!
//! Line-oriented text with one spelling: [`Manifest::parse`] renders what it
//! parsed and requires the input to match it byte for byte.

use std::ops::Range;

use crate::config::GenConfig;
use crate::record::{FORMAT, RECORD_BYTES};

const MAGIC: &str = "rinsai-selfplay manifest";

/// Shard indices are written in six digits.
pub const MAX_SHARDS: u64 = 1_000_000;

/// One shard file's entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardEntry {
    pub index: u64,
    pub records: u64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub config: GenConfig,
    /// The commit the generator was built from, in full hex.
    pub rev: String,
    /// Contiguous and ascending, never empty.
    pub shards: Vec<ShardEntry>,
}

/// The file shard `index` is written to.
#[must_use]
pub fn shard_file(index: u64) -> String {
    format!("shard-{index:06}.bin")
}

/// Whether `rev` spells a full commit hash, SHA-1 or SHA-256, in lower case.
#[must_use]
pub fn is_full_rev(rev: &str) -> bool {
    matches!(rev.len(), 40 | 64) && rev.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl Manifest {
    /// The shard indices it covers.
    #[must_use]
    pub fn range(&self) -> Range<u64> {
        let first = self.shards.first().map_or(0, |s| s.index);
        first..first + self.shards.len() as u64
    }

    /// The file it is written to: `manifest-AAAAAA-BBBBBB.txt`, end exclusive.
    #[must_use]
    pub fn file_name(&self) -> String {
        let range = self.range();
        format!("manifest-{:06}-{:06}.txt", range.start, range.end)
    }

    /// Whether `other` describes the same dataset: everything but the shards.
    #[must_use]
    pub fn same_dataset(&self, other: &Self) -> bool {
        self.config == other.config && self.rev == other.rev
    }

    #[must_use]
    pub fn render(&self) -> String {
        let c = &self.config;
        let mut out = String::new();
        let mut line = |s: String| {
            out.push_str(&s);
            out.push('\n');
        };
        line(MAGIC.to_owned());
        line(format!("format {FORMAT}"));
        line(format!("record-bytes {RECORD_BYTES}"));
        line(format!("config {}", c.name));
        line(format!("rev {}", self.rev));
        line(format!("seed {:#018x}", c.seed));
        line(format!("label-depth {}", c.label_depth));
        line(format!("hash-mb {}", c.hash_mb));
        line(format!("max-plies {}", c.max_plies));
        line(format!(
            "random-plies {} {}",
            c.random_plies.start(),
            c.random_plies.end()
        ));
        line(format!("games-per-shard {}", c.games_per_shard));
        let mut total = 0;
        for shard in &self.shards {
            line(format!(
                "shard {} records {} sha256 {}",
                shard.index,
                shard.records,
                crate::sha256::hex(&shard.sha256)
            ));
            total += shard.records;
        }
        line(format!("records {total}"));
        out
    }

    /// Parses a manifest, refusing any text [`Self::render`] would not write.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        let mut next = |key: &str| -> Result<Vec<&str>, String> {
            let line = lines.next().ok_or_else(|| format!("missing `{key}`"))?;
            let mut words = line.split(' ');
            if words.next() != Some(key) {
                return Err(format!("expected `{key}`, found {line:?}"));
            }
            Ok(words.collect())
        };
        let one = |words: Vec<&str>, key: &str| -> Result<String, String> {
            match words.as_slice() {
                [word] => Ok((*word).to_owned()),
                _ => Err(format!("`{key}` takes one value")),
            }
        };
        let number = |s: &str| s.parse::<u64>().map_err(|e| format!("{s:?}: {e}"));

        if text.lines().next() != Some(MAGIC) {
            return Err("not a rinsai-selfplay manifest".to_owned());
        }
        next("rinsai-selfplay")?;
        let format = one(next("format")?, "format")?;
        if format != FORMAT.to_string() {
            return Err(format!("format {format}, not {FORMAT}"));
        }
        let bytes = one(next("record-bytes")?, "record-bytes")?;
        if bytes != RECORD_BYTES.to_string() {
            return Err(format!("record-bytes {bytes}, not {RECORD_BYTES}"));
        }
        let name = one(next("config")?, "config")?;
        let rev = one(next("rev")?, "rev")?;
        if !is_full_rev(&rev) {
            return Err(format!("rev {rev:?} is not a full lower-case commit hash"));
        }
        let seed = one(next("seed")?, "seed")?;
        let seed = seed
            .strip_prefix("0x")
            .and_then(|hex| u64::from_str_radix(hex, 16).ok())
            .ok_or_else(|| format!("seed {seed:?}"))?;
        let label_depth = number(&one(next("label-depth")?, "label-depth")?)?;
        let hash_mb = number(&one(next("hash-mb")?, "hash-mb")?)?;
        let max_plies = number(&one(next("max-plies")?, "max-plies")?)?;
        let plies = next("random-plies")?;
        let [low, high] = plies.as_slice() else {
            return Err("`random-plies` takes two values".to_owned());
        };
        let (low, high) = (number(low)?, number(high)?);
        let games_per_shard = number(&one(next("games-per-shard")?, "games-per-shard")?)?;

        let small = |v: u64| u32::try_from(v).map_err(|e| e.to_string());
        let config = GenConfig {
            name,
            label_depth: small(label_depth)?,
            hash_mb: usize::try_from(hash_mb).map_err(|e| e.to_string())?,
            max_plies: usize::try_from(max_plies).map_err(|e| e.to_string())?,
            random_plies: small(low)?..=small(high)?,
            games_per_shard,
            seed,
        };

        let mut shards = Vec::new();
        let mut total = None;
        for line in lines {
            let words: Vec<&str> = line.split(' ').collect();
            match words.as_slice() {
                ["shard", index, "records", records, "sha256", hex] if total.is_none() => {
                    if hex.len() != 64 {
                        return Err(format!("sha256 {hex:?}"));
                    }
                    let mut sha256 = [0; 32];
                    for (i, byte) in sha256.iter_mut().enumerate() {
                        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
                            .map_err(|e| format!("sha256 {hex:?}: {e}"))?;
                    }
                    shards.push(ShardEntry {
                        index: number(index)?,
                        records: number(records)?,
                        sha256,
                    });
                }
                ["records", n] if total.is_none() => total = Some(number(n)?),
                _ => return Err(format!("unexpected line {line:?}")),
            }
        }
        let total = total.ok_or("missing `records`")?;
        if total != shards.iter().map(|s| s.records).sum::<u64>() {
            return Err(format!("records {total} is not the shards' sum"));
        }
        let Some(first) = shards.first() else {
            return Err("no shards".to_owned());
        };
        if shards
            .iter()
            .enumerate()
            .any(|(i, s)| s.index != first.index + i as u64)
            || first.index + shards.len() as u64 > MAX_SHARDS
        {
            return Err("shards are not one ascending, contiguous range".to_owned());
        }

        let manifest = Self {
            config,
            rev,
            shards,
        };
        if manifest.render() != text {
            return Err("not in its one spelling".to_owned());
        }
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Manifest {
        Manifest {
            config: GenConfig::gen0(),
            rev: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            shards: vec![
                ShardEntry {
                    index: 3,
                    records: 10,
                    sha256: [0xab; 32],
                },
                ShardEntry {
                    index: 4,
                    records: 7,
                    sha256: [0x01; 32],
                },
            ],
        }
    }

    #[test]
    fn a_manifest_round_trips_through_its_text() {
        let manifest = sample();
        let text = manifest.render();
        assert!(text.ends_with("records 17\n"), "{text}");
        assert_eq!(Manifest::parse(&text), Ok(manifest.clone()));
        assert_eq!(manifest.file_name(), "manifest-000003-000005.txt");
    }

    /// Each edit is one a hand or another writer could make, and each is
    /// refused.
    #[test]
    fn any_other_spelling_is_refused() {
        let text = sample().render();
        for (from, to) in [
            ("seed 0x", "seed 0X"),
            ("label-depth 8", "label-depth 08"),
            ("records 17\n", "records 17"),
            ("records 17\n", "records 18\n"),
            ("hash-mb 16\n", "hash-mb  16\n"),
            ("shard 4 ", "shard 5 "),
            ("format 1", "format 2"),
            ("rev 0123", "rev 0A23"),
            ("abab\n", "ABAB\n"),
            ("\n", "\r\n"),
        ] {
            let edited = text.replacen(from, to, 1);
            assert_ne!(edited, text, "{from:?} is not in the text");
            assert!(Manifest::parse(&edited).is_err(), "{from:?} -> {to:?}");
        }
    }
}
