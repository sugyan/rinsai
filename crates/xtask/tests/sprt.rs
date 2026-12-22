//! `sprt` run from its command line, between engines that resign their first
//! move: what it records of the networks its seats name, and what it refuses.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Reports an error unless both of the options its roster sets came.
const ENGINE: &str = r#"options=0
while read -r line; do
    case "$line" in
        usi) echo "option name EvalFile type filename"; echo usiok ;;
        setoption*) options=$((options + 1)) ;;
        isready) [ $options = 2 ] || echo "info string error: $options options"; echo readyok ;;
        go*) echo "bestmove resign" ;;
        quit) exit 0 ;;
    esac
done
"#;

/// A network's first bytes and some more, and what `sha256sum` prints of them.
const NETWORK: &[u8] = b"RINSAINN and the rest";
const DIGEST: &str = "5933c57ff7ce71497606d678ccf6149953f3e5f63ed5c12925cc033a037981e7";

/// Stands in for the repository a match is run from.
struct Repository(PathBuf);

impl Repository {
    /// One whose roster holds `net`, with a network, and `other`, with a file
    /// in another format, on the same engine. The space after `net`'s path is
    /// one the engine would trim.
    fn new(name: &str) -> Self {
        let dir =
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("nets")).expect("creatable");
        let repository = Self(dir);
        let dir = repository.0.display();
        repository.write("a.nnue", NETWORK);
        repository.write("b.nnue", b"RINSAIN? of another format");
        repository.write("engine.sh", ENGINE.as_bytes());
        let engine = |id: &str, file: &str| {
            format!(
                "[engines.{id}]\nname = \"{id}\"\npath = \"/bin/sh\"\nargs = \"engine.sh\"\n\
                 [engines.{id}.options]\nUSI_Hash = \"1\"\nEvalFile = \"{dir}/{file}\"\n"
            )
        };
        let roster = engine("net", "a.nnue ") + &engine("other", "b.nnue");
        repository.write("roster.toml", roster.as_bytes());
        repository.write("openings.sfen", b"startpos\n");
        repository
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(self.0.join(name), bytes).expect("writable");
    }

    /// A run of one pair, `length` saying of which kind.
    fn sprt(&self, seats: [&str; 2], length: &str) -> Output {
        let xtask = Command::new(env!("CARGO_BIN_EXE_xtask"));
        self.run(xtask, seats, [length, "1"])
    }

    /// `sprt` as `xtask` starts it, `length` a flag and its value.
    fn run(&self, mut xtask: Command, seats: [&str; 2], length: [&str; 2]) -> Output {
        xtask
            .current_dir(&self.0)
            .args(["sprt", "--candidate", seats[0], "--baseline", seats[1]])
            .args(["--config", "roster.toml", "--openings", "openings.sfen"])
            .args(["--gain", "--nodes", "1"])
            .args(length)
            .output()
            .expect("xtask runs")
    }

    /// The first line of the log the one run here left, if one has run.
    fn params(&self) -> Option<String> {
        let runs: Vec<_> = fs::read_dir(self.0.join("logs")).ok()?.collect();
        let [run] = &runs[..] else {
            panic!("{} runs", runs.len());
        };
        let run = run.as_ref().expect("readable").path();
        let log = fs::read_to_string(run.join("run.jsonl")).expect("a log");
        Some(log.lines().next().expect("a line").to_owned())
    }
}

impl Drop for Repository {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Catches a match that cannot say which network a seat had, or names one its
/// engine was not sent: the log holds each seat's options as they were set and
/// the digest of the one file among them that is a network, and the terminal
/// says which seat has it.
///
/// Sabotage: leaving the options out of the log turned this red; so did taking
/// a file for a network however it starts, hashing all but a network's first
/// byte, swapping the seats, showing none on the terminal, asking the registry
/// in a match of a fixed length, not trimming a path, sending no option, and
/// sending none that is not declared.
#[test]
fn a_log_holds_each_seats_options_and_its_networks_digest() {
    let repository = Repository::new("sprt-log");
    let done = repository.sprt(["net", "other"], "--pairs");
    assert!(done.status.success(), "{done:?}");
    let shown = String::from_utf8(done.stdout).expect("UTF-8");
    for line in [
        format!("candidate net: network {DIGEST}\n"),
        "baseline other: no rinsai network\n".to_owned(),
    ] {
        assert!(shown.contains(&line), "{line} is not in {shown}");
    }
    let params = repository.params().expect("a run");
    let dir = repository.0.display();
    for fields in [
        format!(
            r#""candidate_options":["USI_Hash=1","EvalFile={dir}/a.nnue "],"candidate_networks":["{DIGEST}"]"#
        ),
        format!(
            r#""baseline_options":["USI_Hash=1","EvalFile={dir}/b.nnue"],"baseline_networks":[]"#
        ),
    ] {
        assert!(params.contains(&fields), "{fields} is not in {params}");
    }
}

/// Catches an SPRT playing a network, in either seat, before the registry and
/// a training log both hold its digest, or refusing one they do.
///
/// Sabotage: never asking the registry turned this red; so did asking it of
/// the candidate alone or of the baseline alone, reading `NETS.md` alone or
/// the log alone, and asking of the two only that they are not empty.
#[test]
fn an_sprt_plays_a_network_only_once_it_is_registered() {
    for seats in [["net", "other"], ["other", "net"]] {
        let repository = Repository::new(&format!("sprt-{}", seats[0]));
        let refused = |what: &str| {
            let done = repository.sprt(seats, "--max-pairs");
            let why = String::from_utf8(done.stderr).expect("UTF-8");
            assert!(!done.status.success() && why.contains(what), "{why}");
            assert_eq!(repository.params(), None, "a match was played");
        };
        let log = format!("nets/{DIGEST}.jsonl");
        refused("NETS.md: ");
        repository.write("NETS.md", b"another network's entry\n");
        refused("NETS.md: does not hold");
        repository.write("NETS.md", format!("`{DIGEST}`\n").as_bytes());
        refused(&format!("{log}: "));
        repository.write(&log, b"another network's log\n");
        refused(&format!("{log}: does not hold"));
        repository.write(&log, format!("{{\"sha256\": \"{DIGEST}\"}}\n").as_bytes());
        let done = repository.sprt(seats, "--max-pairs");
        assert!(done.status.success(), "{done:?}");
        assert!(repository.params().is_some());
    }
}

/// Catches a run reaching a verdict whose log is lost: one that cannot write its
/// settings ends before a game, and one that cannot write a game ends there.
/// Both fail.
///
/// ⚠️ Which write fails is the file size limit's to decide, so the run past the
/// settings is asserted to have played.
///
/// Sabotage: passing over the failure to write the settings turned this red; so
/// did passing over the failure to write a game.
#[test]
fn a_run_that_cannot_write_its_log_fails() {
    let repository = Repository::new("sprt-full");
    let openings: String = (0..81)
        .map(|n| (n / 9 + 1, n % 9 + 1))
        .map(|(black, white)| format!("startpos moves {black}g{black}f {white}c{white}d\n"))
        .collect();
    repository.write("openings.sfen", openings.as_bytes());
    for (blocks, played) in [("0", false), ("8", true)] {
        let mut limited = Command::new("sh");
        limited
            .args(["-c", r#"trap '' XFSZ; ulimit -f "$0"; exec "$@""#, blocks])
            .arg(env!("CARGO_BIN_EXE_xtask"));
        let done = repository.run(limited, ["net", "other"], ["--pairs", "81"]);
        let (shown, why) = (
            String::from_utf8(done.stdout).expect("UTF-8"),
            String::from_utf8(done.stderr).expect("UTF-8"),
        );
        assert!(!done.status.success() && why.contains("run.jsonl"), "{why}");
        assert_eq!(shown.contains("\npair "), played, "{shown}");
    }
}
