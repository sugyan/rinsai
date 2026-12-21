//! The command line: argument parsing, and running what it asked for.

use std::ffi::OsString;
use std::io::{self, Write};
use std::ops::Range;
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;

use crate::config::GenConfig;
use crate::run::{self, GenerateOptions, RunError};

const USAGE: &str = "\
usage:
  rinsai-selfplay generate --shards A..B [--out DIR] [--seed N|0xHEX] [--rev SHA] [--concurrency N] [--resume]
  rinsai-selfplay verify DIR [--shards A..B] [--replay]
  rinsai-selfplay dump SHARD.bin [--skip N] [--count N]

generate writes shards A to B-1 and their manifest into DIR (default
data/selfplay/gen0). --rev defaults to the commit this binary was built
from, which a build from modified sources does not have. Each worker keeps
one core busy; --concurrency defaults to 1. --resume continues an unfinished
run of exactly A..B in DIR, keeping the shards it finished.

verify --replay generates each selected shard again and compares it, and
needs a binary built from the commit the manifests name.";

const DEFAULT_OUT: &str = "data/selfplay/gen0";

/// The commit this binary was built from, or empty when the build found
/// none, with the reason in [`NO_REV`].
const BUILT_REV: &str = env!("RINSAI_SELFPLAY_REV");
const NO_REV: &str = env!("RINSAI_SELFPLAY_NO_REV");

/// A parsed command line.
#[derive(Debug, PartialEq, Eq)]
enum Command {
    Generate {
        shards: Range<u64>,
        out: PathBuf,
        seed: Option<u64>,
        rev: Option<String>,
        concurrency: usize,
        resume: bool,
    },
    Verify {
        dir: PathBuf,
        shards: Option<Range<u64>>,
        replay: bool,
    },
    Dump {
        path: PathBuf,
        skip: usize,
        count: Option<usize>,
    },
}

/// Runs the command line `args`, the program name excluded: 0 on success,
/// 1 on a failure, 2 on a usage error or a refusal.
pub fn main(args: Vec<OsString>) -> ExitCode {
    let command = match parse(args) {
        Ok(command) => command,
        Err(e) => {
            eprintln!("rinsai-selfplay: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match command {
        Command::Generate {
            shards,
            out,
            seed,
            rev,
            concurrency,
            resume,
        } => generate(shards, out, seed, rev, concurrency, resume),
        Command::Verify {
            dir,
            shards,
            replay,
        } => {
            let rev = match replay.then(|| built_rev(BUILT_REV, NO_REV)).transpose() {
                Ok(rev) => rev,
                Err(e) => {
                    eprintln!("rinsai-selfplay: refused: {e}; --replay needs one");
                    return ExitCode::from(2);
                }
            };
            match run::verify(&dir, shards, rev.as_deref()) {
                Ok(summary) => {
                    eprintln!("rinsai-selfplay: {summary}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("rinsai-selfplay: verify failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Command::Dump { path, skip, count } => {
            let mut stdout = io::stdout().lock();
            let dumped = run::dump(&path, skip, count, &mut stdout);
            let flushed = match stdout.flush() {
                Err(e) if e.kind() != io::ErrorKind::BrokenPipe => Err(e.to_string()),
                _ => Ok(()),
            };
            match dumped.and(flushed) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("rinsai-selfplay: dump failed: {e}");
                    ExitCode::from(1)
                }
            }
        }
    }
}

fn generate(
    shards: Range<u64>,
    out: PathBuf,
    seed: Option<u64>,
    rev: Option<String>,
    concurrency: usize,
    resume: bool,
) -> ExitCode {
    let refuse = |why: String| {
        eprintln!("rinsai-selfplay: refused: {why}");
        ExitCode::from(2)
    };
    let rev = match rev.map_or_else(
        || {
            built_rev(BUILT_REV, NO_REV)
                .map_err(|e| format!("{e}; commit and rebuild, or pass --rev"))
        },
        Ok,
    ) {
        Ok(rev) => rev,
        Err(e) => return refuse(e),
    };
    let mut config = GenConfig::gen0();
    if let Some(seed) = seed {
        config.seed = seed;
    }
    let count = shards.end.saturating_sub(shards.start);
    let cores = thread::available_parallelism().map_or(1, usize::from);
    let workers = concurrency
        .min(usize::try_from(count).unwrap_or(usize::MAX).max(1))
        .min(cores);
    if workers < concurrency {
        eprintln!(
            "rinsai-selfplay: note: --concurrency {concurrency} reduced to {workers} \
             ({count} shards, {cores} cores)"
        );
    }
    eprintln!(
        "rinsai-selfplay: {workers} workers, shards {}..{} ({} games), depth {}{}, rev {rev}, \
         seed {:#018x}",
        shards.start,
        shards.end,
        count.saturating_mul(config.games_per_shard),
        config.label_depth,
        config
            .label_nodes
            .map_or(String::new(), |n| format!(" within {n} nodes")),
        config.seed
    );
    let options = GenerateOptions {
        out,
        shards,
        rev,
        concurrency: workers,
        resume,
    };
    match run::generate(&config, &options, &|line| {
        eprintln!("rinsai-selfplay: {line}")
    }) {
        Ok(_) => ExitCode::SUCCESS,
        Err(RunError::Refused(why)) => refuse(why),
        Err(e @ RunError::Failed(_)) => {
            eprintln!("rinsai-selfplay: {e}");
            ExitCode::from(1)
        }
    }
}

/// The commit the build found, or the reason it found none: `--rev`'s
/// default, and the rev a replay compares.
fn built_rev(built: &str, why: &str) -> Result<String, String> {
    if built.is_empty() {
        return Err(format!("no commit describes this binary: {why}"));
    }
    Ok(built.to_owned())
}

fn parse(args: Vec<OsString>) -> Result<Command, String> {
    let args: Vec<String> = args
        .into_iter()
        .map(|a| {
            a.into_string()
                .map_err(|a| format!("{} is not UTF-8", a.to_string_lossy()))
        })
        .collect::<Result<_, _>>()?;
    let (subcommand, rest) = args.split_first().ok_or("no command")?;
    let mut flags = Flags::new(rest);
    let command = match subcommand.as_str() {
        "generate" => Command::Generate {
            shards: range(&flags.take("--shards")?.ok_or("--shards is required")?)?,
            out: flags
                .take("--out")?
                .map_or_else(|| PathBuf::from(DEFAULT_OUT), PathBuf::from),
            seed: flags.take("--seed")?.map(|s| seed(&s)).transpose()?,
            rev: flags.take("--rev")?,
            concurrency: match flags.take("--concurrency")? {
                None => 1,
                Some(n) => match number(&n)? {
                    0 => return Err("--concurrency must be at least 1".to_owned()),
                    n => n,
                },
            },
            resume: flags.switch("--resume")?,
        },
        "verify" => Command::Verify {
            shards: flags.take("--shards")?.map(|s| range(&s)).transpose()?,
            replay: flags.switch("--replay")?,
            dir: PathBuf::from(flags.positional("DIR")?),
        },
        "dump" => Command::Dump {
            skip: flags.take("--skip")?.map_or(Ok(0), |n| number(&n))?,
            count: flags.take("--count")?.map(|n| number(&n)).transpose()?,
            path: PathBuf::from(flags.positional("SHARD.bin")?),
        },
        other => return Err(format!("unknown command {other:?}")),
    };
    flags.finish()?;
    Ok(command)
}

/// The arguments after the command, consumed flag by flag.
struct Flags {
    args: Vec<Option<String>>,
}

impl Flags {
    fn new(args: &[String]) -> Self {
        Self {
            args: args.iter().cloned().map(Some).collect(),
        }
    }

    /// The value of `--name`, once at most.
    fn take(&mut self, name: &str) -> Result<Option<String>, String> {
        let mut found = None;
        let mut i = 0;
        while i < self.args.len() {
            if self.args[i].as_deref() == Some(name) {
                if found.is_some() {
                    return Err(format!("{name} given twice"));
                }
                let value = self
                    .args
                    .get_mut(i + 1)
                    .and_then(Option::take)
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| format!("{name} needs a value"))?;
                self.args[i] = None;
                found = Some(value);
                i += 1;
            }
            i += 1;
        }
        Ok(found)
    }

    /// Whether `--name`, which takes no value, is present, once at most.
    fn switch(&mut self, name: &str) -> Result<bool, String> {
        let mut found = false;
        for arg in &mut self.args {
            if arg.as_deref() == Some(name) {
                if found {
                    return Err(format!("{name} given twice"));
                }
                *arg = None;
                found = true;
            }
        }
        Ok(found)
    }

    /// The one argument that is not a flag.
    fn positional(&mut self, what: &str) -> Result<String, String> {
        let index = self
            .args
            .iter()
            .position(|a| a.as_deref().is_some_and(|a| !a.starts_with("--")))
            .ok_or_else(|| format!("{what} is required"))?;
        Ok(self.args[index].take().expect("found above"))
    }

    fn finish(self) -> Result<(), String> {
        match self.args.into_iter().flatten().next() {
            None => Ok(()),
            Some(extra) => Err(format!("unexpected argument {extra:?}")),
        }
    }
}

fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("{s:?} is not a number"))
}

fn seed(s: &str) -> Result<u64, String> {
    match s.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).map_err(|_| format!("{s:?} is not a seed")),
        None => number(s),
    }
}

/// `A..B`, end exclusive and non-empty.
fn range(s: &str) -> Result<Range<u64>, String> {
    let (a, b) = s
        .split_once("..")
        .ok_or_else(|| format!("{s:?} is not A..B"))?;
    let (a, b): (u64, u64) = (number(a)?, number(b)?);
    if a >= b {
        return Err(format!("{s:?} is empty"));
    }
    Ok(a..b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_str(args: &[&str]) -> Result<Command, String> {
        parse(args.iter().map(OsString::from).collect())
    }

    #[test]
    fn generate_parses_its_flags_and_defaults() {
        assert_eq!(
            parse_str(&["generate", "--shards", "3..5"]),
            Ok(Command::Generate {
                shards: 3..5,
                out: PathBuf::from(DEFAULT_OUT),
                seed: None,
                rev: None,
                concurrency: 1,
                resume: false,
            })
        );
        assert_eq!(
            parse_str(&[
                "generate",
                "--concurrency",
                "3",
                "--seed",
                "0xff",
                "--shards",
                "0..1",
                "--out",
                "x",
                "--rev",
                "abc",
                "--resume",
            ]),
            Ok(Command::Generate {
                shards: 0..1,
                out: PathBuf::from("x"),
                seed: Some(255),
                rev: Some("abc".to_owned()),
                concurrency: 3,
                resume: true,
            })
        );
        assert_eq!(
            parse_str(&["generate", "--shards", "0..1", "--seed", "42"]).map(|c| match c {
                Command::Generate { seed, .. } => seed,
                _ => None,
            }),
            Ok(Some(42))
        );
    }

    /// The flags come both before and after the directory.
    #[test]
    fn verify_and_dump_parse() {
        assert_eq!(
            parse_str(&["verify", "d", "--shards", "1..2"]),
            Ok(Command::Verify {
                dir: PathBuf::from("d"),
                shards: Some(1..2),
                replay: false,
            })
        );
        assert_eq!(
            parse_str(&["verify", "--shards", "1..2", "--replay", "d"]),
            Ok(Command::Verify {
                dir: PathBuf::from("d"),
                shards: Some(1..2),
                replay: true,
            })
        );
        assert_eq!(
            parse_str(&["dump", "--count", "5", "s.bin"]),
            Ok(Command::Dump {
                path: PathBuf::from("s.bin"),
                skip: 0,
                count: Some(5),
            })
        );
    }

    /// Each is a usage error, refused before anything runs.
    ///
    /// Sabotage: letting a switch be given twice turned this red.
    #[test]
    fn a_malformed_command_line_is_refused() {
        for args in [
            &[][..],
            &["frobnicate"],
            &["generate"],
            &["generate", "--shards"],
            &["generate", "--shards", "--out", "x"],
            &["generate", "--shards", "2..2"],
            &["generate", "--shards", "3..2"],
            &["generate", "--shards", "1-2"],
            &["generate", "--shards", "0..1", "--concurrency", "0"],
            &["generate", "--shards", "0..1", "--seed", "0xzz"],
            &["generate", "--shards", "0..1", "--shards", "1..2"],
            &["generate", "--shards", "0..1", "--bogus", "1"],
            &["generate", "--shards", "0..1", "stray"],
            &["generate", "--shards", "0..1", "--resume", "--resume"],
            &["generate", "--shards", "0..1", "--resume=1"],
            &["verify"],
            &["verify", "a", "b"],
            &["verify", "d", "--replay", "x"],
            &["dump", "s.bin", "--skip", "-1"],
        ] {
            assert!(parse_str(args).is_err(), "{args:?}");
        }
    }

    /// The build script hands over a full rev or the reason there is none,
    /// never both and never neither; `built_rev` takes the rev, or refuses
    /// with the reason.
    ///
    /// Sabotage: negating `built_rev`'s emptiness test turned this red; so
    /// did the build script writing its rev where the reason goes.
    #[test]
    fn the_built_rev_is_the_builds_or_refused_with_its_reason() {
        assert_ne!(
            BUILT_REV.is_empty(),
            NO_REV.is_empty(),
            "{BUILT_REV:?} {NO_REV:?}"
        );
        assert!(
            BUILT_REV.is_empty() || crate::manifest::is_full_rev(BUILT_REV),
            "{BUILT_REV:?}"
        );
        let rev = "0123456789abcdef0123456789abcdef01234567";
        assert_eq!(built_rev(rev, ""), Ok(rev.to_owned()));
        let refused = built_rev("", "its sources have uncommitted changes");
        assert!(
            refused.as_ref().is_err_and(|e| e.contains("uncommitted")),
            "{refused:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_argument_is_refused() {
        use std::os::unix::ffi::OsStringExt;
        let bad = OsString::from_vec(vec![0x66, 0xff]);
        assert!(parse(vec![OsString::from("verify"), bad]).is_err());
    }
}
