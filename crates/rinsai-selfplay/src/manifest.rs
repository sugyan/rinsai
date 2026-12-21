//! A run's manifest: the config, the rev, and each shard's record count and
//! SHA-256. And the run file, which names an unfinished run's dataset and
//! records the shards it finished.
//!
//! Line-oriented text with one spelling: [`Manifest::parse`] renders what it
//! parsed and requires the input to match it byte for byte.

use std::ops::Range;

use crate::config::GenConfig;
use crate::record::{FORMAT, RECORD_BYTES};

const MAGIC: &str = "rinsai-selfplay manifest";
const RUN_MAGIC: &str = "rinsai-selfplay run";

/// One past the largest shard index, so that an index has six digits.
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

/// The file a run of `range` names its dataset in until its manifest is
/// written: `run-<start>-<end>.txt`, as a manifest's name.
pub(crate) fn run_file(range: &Range<u64>) -> String {
    format!("run-{:06}-{:06}.txt", range.start, range.end)
}

/// The range a [`run_file`] name names, or `None` for any other name.
pub(crate) fn run_file_range(name: &str) -> Option<Range<u64>> {
    let (start, end) = name
        .strip_prefix("run-")?
        .strip_suffix(".txt")?
        .split_once('-')?;
    let range = start.parse().ok()?..end.parse().ok()?;
    (run_file(&range) == name && range.start < range.end && range.end <= MAX_SHARDS)
        .then_some(range)
}

/// What the run file of `range` starts with: everything a manifest of the
/// run would say but its shards. An [`entry_line`] follows for each shard the
/// run finishes, in the order it finishes them.
pub(crate) fn run_header(config: &GenConfig, rev: &str, range: &Range<u64>) -> String {
    format!(
        "{RUN_MAGIC}\n{}shards {} {}\n",
        header(config, rev),
        range.start,
        range.end
    )
}

/// The shards the [`entry_line`]s after a run file's header record, sorted,
/// and the length of those lines up to the last whole one: a run stopped
/// mid-line leaves the rest. Refuses a line outside `range`, one in another
/// spelling, and a shard recorded twice differently.
pub(crate) fn run_entries(
    lines: &[u8],
    range: &Range<u64>,
) -> Result<(Vec<ShardEntry>, usize), String> {
    let whole = lines
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |end| end + 1);
    let text = std::str::from_utf8(&lines[..whole]).map_err(|e| e.to_string())?;
    let mut shards = Vec::new();
    for line in text.split_terminator('\n') {
        let words: Vec<&str> = line.split(' ').collect();
        let shard = match words.as_slice() {
            ["shard", index, "records", records, "sha256", hex] => {
                parse_entry(index, records, hex)?
            }
            _ => return Err(format!("unexpected line {line:?}")),
        };
        if !range.contains(&shard.index) || entry_line(&shard) != format!("{line}\n") {
            return Err(format!("unexpected line {line:?}"));
        }
        shards.push(shard);
    }
    shards.sort_by_key(|shard| shard.index);
    shards.dedup();
    if let Some(pair) = shards
        .windows(2)
        .find(|pair| pair[0].index == pair[1].index)
    {
        return Err(format!(
            "shard {} is recorded twice, differently",
            pair[0].index
        ));
    }
    Ok((shards, whole))
}

/// A shard's line, as a manifest and a run file write it.
pub(crate) fn entry_line(shard: &ShardEntry) -> String {
    format!(
        "shard {} records {} sha256 {}\n",
        shard.index,
        shard.records,
        crate::sha256::hex(&shard.sha256)
    )
}

/// An [`entry_line`]'s fields, parsed.
fn parse_entry(index: &str, records: &str, hex: &str) -> Result<ShardEntry, String> {
    let records = number(records)?;
    if records.checked_mul(RECORD_BYTES as u64).is_none() {
        return Err(format!("records {records} is more than a file holds"));
    }
    Ok(ShardEntry {
        index: number(index)?,
        records,
        sha256: crate::sha256::from_hex(hex).ok_or_else(|| format!("sha256 {hex:?}"))?,
    })
}

fn number(s: &str) -> Result<u64, String> {
    s.parse::<u64>().map_err(|e| format!("{s:?}: {e}"))
}

/// The lines naming a dataset, which follow a manifest's or a run file's
/// first.
fn header(config: &GenConfig, rev: &str) -> String {
    let c = config;
    [
        format!("format {FORMAT}"),
        format!("record-bytes {RECORD_BYTES}"),
        format!("config {}", c.name),
        format!("rev {rev}"),
        format!("seed {:#018x}", c.seed),
        format!("label-depth {}", c.label_depth),
        match c.label_nodes {
            Some(n) => format!("label-nodes {n}"),
            None => "label-nodes none".to_owned(),
        },
        format!("hash-mb {}", c.hash_mb),
        format!("max-plies {}", c.max_plies),
        format!(
            "random-plies {} {}",
            c.random_plies.start(),
            c.random_plies.end()
        ),
        format!("games-per-shard {}", c.games_per_shard),
    ]
    .map(|line| line + "\n")
    .concat()
}

impl Manifest {
    /// The shard indices it covers.
    #[must_use]
    pub fn range(&self) -> Range<u64> {
        let first = self.shards.first().map_or(0, |s| s.index);
        first..first.saturating_add(self.shards.len() as u64)
    }

    /// The file it is written to: `manifest-<start>-<end>.txt`, end
    /// exclusive, each at least six digits.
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
        let mut out = format!("{MAGIC}\n{}", header(&self.config, &self.rev));
        let mut total: u64 = 0;
        for shard in &self.shards {
            out.push_str(&entry_line(shard));
            total = total.saturating_add(shard.records);
        }
        out.push_str(&format!("records {total}\n"));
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
        let label_nodes = match one(next("label-nodes")?, "label-nodes")?.as_str() {
            "none" => None,
            n => Some(number(n)?),
        };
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
            label_nodes,
            hash_mb: usize::try_from(hash_mb).map_err(|e| e.to_string())?,
            max_plies: usize::try_from(max_plies).map_err(|e| e.to_string())?,
            random_plies: small(low)?..=small(high)?,
            games_per_shard,
            seed,
        };
        config.check()?;

        let mut shards = Vec::new();
        let mut total = None;
        for line in lines {
            let words: Vec<&str> = line.split(' ').collect();
            match words.as_slice() {
                ["shard", index, "records", records, "sha256", hex] if total.is_none() => {
                    shards.push(parse_entry(index, records, hex)?);
                }
                ["records", n] if total.is_none() => total = Some(number(n)?),
                _ => return Err(format!("unexpected line {line:?}")),
            }
        }
        let total = total.ok_or("missing `records`")?;
        let sum = shards
            .iter()
            .try_fold(0u64, |sum, s| sum.checked_add(s.records));
        if sum != Some(total) {
            return Err(format!("records {total} is not the shards' sum"));
        }
        let Some(first) = shards.first() else {
            return Err("no shards".to_owned());
        };
        if first.index >= MAX_SHARDS
            || shards.len() as u64 > MAX_SHARDS - first.index
            || shards.iter().zip(first.index..).any(|(s, i)| s.index != i)
        {
            return Err(format!(
                "shards are not one ascending, contiguous range below {MAX_SHARDS}"
            ));
        }
        let last = first.index + shards.len() as u64 - 1;
        if config.games(last).is_none() {
            return Err(format!(
                "shard {last} of {} games numbers its games past a u64",
                config.games_per_shard
            ));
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

        let mut unbudgeted = sample();
        unbudgeted.config.label_nodes = None;
        let text = unbudgeted.render();
        assert!(text.contains("\nlabel-nodes none\n"), "{text}");
        assert_eq!(Manifest::parse(&text), Ok(unbudgeted));
    }

    /// Each edit is one a hand or another writer could make, and each is
    /// refused.
    #[test]
    fn any_other_spelling_is_refused() {
        let text = sample().render();
        for (from, to) in [
            ("seed 0x", "seed 0X"),
            ("label-depth 6", "label-depth 06"),
            ("label-nodes 100000", "label-nodes 0100000"),
            ("label-nodes 100000", "label-nodes None"),
            ("label-nodes 100000\n", ""),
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

    /// Each edit is spelled as `render` spells it, so only the rule it breaks
    /// can refuse it: a config `GenConfig::check` refuses, a count or an
    /// index past what its arithmetic holds, and a digest field of 64 bytes
    /// that is not 64 digits.
    ///
    /// Sabotage, each alone and each red at its own edit: dropping either
    /// bound of `check`'s label depth, its random-ply rule or its games
    /// rule, the shard's byte-count check, or the last shard's game-index
    /// check. Dropping the index bounds turned it red at `MAX_SHARDS`;
    /// summing the records unchecked, with an overflow panic; reading the
    /// digest through `&str` slices, with a panic at the multi-byte case.
    #[test]
    fn a_manifest_no_run_could_write_is_refused() {
        let text = sample().render();
        let two_61 = 1u64 << 61;
        for (from, to) in [
            ("label-depth 6", "label-depth 0".to_owned()),
            (
                "label-depth 6",
                format!("label-depth {}", rinsai_search::MAX_DEPTH + 1),
            ),
            ("random-plies 8 16", "random-plies 16 8".to_owned()),
            ("games-per-shard 256", "games-per-shard 0".to_owned()),
            (
                "games-per-shard 256",
                format!("games-per-shard {}", 1u64 << 63),
            ),
            ("records 10 ", format!("records {two_61} ")),
            (&"ab".repeat(32), format!("a\u{e9}{}", "a".repeat(61))),
        ] {
            let mut edited = text.replacen(from, &to, 1);
            if to.starts_with("records") {
                edited = edited.replace("records 17\n", &format!("records {}\n", two_61 + 7));
            }
            assert_ne!(edited, text, "{from:?} is not in the text");
            assert!(Manifest::parse(&edited).is_err(), "{from:?} -> {to:?}");
        }

        let at = |index: u64| Manifest {
            shards: vec![ShardEntry {
                index,
                records: 1,
                sha256: [0; 32],
            }],
            ..sample()
        };
        assert!(Manifest::parse(&at(MAX_SHARDS - 1).render()).is_ok());
        for index in [MAX_SHARDS, u64::MAX] {
            assert!(Manifest::parse(&at(index).render()).is_err(), "{index}");
        }

        let full = u64::MAX / RECORD_BYTES as u64;
        let mut many = sample();
        many.shards = (0..41)
            .map(|index| ShardEntry {
                index,
                records: full,
                sha256: [0; 32],
            })
            .collect();
        assert!(
            Manifest::parse(&many.render()).is_err(),
            "the shards' sum is past a u64"
        );
    }

    /// The lines after a run file's header give the shards they record,
    /// sorted and once each, up to the last whole line; a line the run would
    /// not write is refused.
    ///
    /// Sabotage, each alone: dropping the range check, the check for a shard
    /// recorded twice differently, or the spelling check turned this red, each
    /// at its own line; reading the torn line as a whole one, and not taking
    /// identical lines once, at the first assertion.
    #[test]
    fn a_run_file_records_its_whole_lines() {
        let [a, b] = [3, 4].map(|index| ShardEntry {
            index,
            records: index,
            sha256: [index as u8; 32],
        });
        let lines = [&b, &a, &b].map(entry_line).concat();
        let torn = format!("{lines}shard 5 rec");
        assert_eq!(
            run_entries(torn.as_bytes(), &(3..6)),
            Ok((vec![a.clone(), b.clone()], lines.len()))
        );
        for line in [
            entry_line(&ShardEntry {
                index: 6,
                ..a.clone()
            }),
            entry_line(&ShardEntry {
                records: 9,
                ..b.clone()
            }),
            entry_line(&a).replacen("records 3", "records 03", 1),
            "\n".to_owned(),
        ] {
            let text = format!("{lines}{line}");
            assert!(run_entries(text.as_bytes(), &(3..6)).is_err(), "{line:?}");
        }
    }
}
