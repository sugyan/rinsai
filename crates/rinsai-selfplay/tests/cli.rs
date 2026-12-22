//! The binary's exit codes, through a real process.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use rinsai_selfplay::config::GenConfig;
use rinsai_selfplay::run::{GenerateOptions, dump, generate};

const BIN: &str = env!("CARGO_BIN_EXE_rinsai-selfplay");

/// The binary's exit code and standard error.
fn run(args: &[&str]) -> (i32, String) {
    let output = Command::new(BIN)
        .args(args)
        .output()
        .expect("the binary runs");
    (
        output.status.code().expect("exited"),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn selfplay(args: &[&str]) -> i32 {
    run(args).0
}

/// A directory under the system's temporary one, removed on drop, so a
/// failing test leaves nothing behind.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A fresh directory holding one small shard and its manifest, made by the
/// library.
fn generated(name: &str) -> Scratch {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("rinsai-selfplay-cli-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let config = GenConfig {
        name: "tiny".to_owned(),
        label_depth: 2,
        label_nodes: None,
        hash_mb: 1,
        max_plies: 24,
        random_plies: 8..=16,
        games_per_shard: 2,
        seed: 1,
    };
    let options = GenerateOptions {
        out: dir.clone(),
        shards: 0..1,
        rev: "0123456789abcdef0123456789abcdef01234567".to_owned(),
        concurrency: 1,
        resume: false,
    };
    let dir = Scratch(dir);
    generate(&config, &options, &|_| {}).expect("generates");
    dir
}

/// The last case is refused by the library, whose reason is printed once
/// behind one `refused:`.
///
/// Sabotage: handing the refusal the whole error, its own `refused:`
/// included, turned this red.
#[test]
fn a_bad_command_line_exits_2() {
    assert_eq!(selfplay(&[]), 2);
    assert_eq!(selfplay(&["generate"]), 2);
    assert_eq!(selfplay(&["generate", "--shards", "0..1", "--bogus"]), 2);
    let (code, stderr) = run(&[
        "generate",
        "--shards",
        "0..1",
        "--rev",
        "not-a-rev",
        "--out",
        "/nonexistent/x",
    ]);
    assert_eq!(code, 2);
    assert_eq!(stderr.matches("refused:").count(), 1, "{stderr}");
    assert!(stderr.contains("not-a-rev"), "{stderr}");
}

/// A directory the library generated verifies, and stops verifying once a
/// shard byte changes.
#[test]
fn verify_exits_0_on_a_fresh_run_and_1_once_corrupted() {
    let dir = generated("verify");
    let arg = dir.0.to_str().expect("UTF-8");
    assert_eq!(selfplay(&["verify", arg]), 0);

    let shard = dir.0.join("shard-000000.bin");
    let mut bytes = fs::read(&shard).expect("written");
    bytes[0] ^= 1;
    fs::write(&shard, bytes).expect("writable");
    assert_eq!(selfplay(&["verify", arg]), 1);
}

/// `dump | head` is a success: a reader that stops early is not a failure.
/// The shard is grown until its dump outruns the largest default pipe buffer,
/// so the dump meets the closed pipe however the two processes are scheduled.
///
/// Sabotage: reporting the final flush's broken pipe turned this red, the
/// binary exiting 1.
#[test]
fn dump_into_a_closed_pipe_exits_0() {
    let dir = generated("dump");
    let record = fs::read(dir.0.join("shard-000000.bin")).expect("written")[..40].to_vec();
    let big = dir.0.join("big.bin");
    fs::write(&big, record.repeat(30_000)).expect("writable");
    let mut lines = Vec::new();
    dump(&big, 0, None, &mut lines).expect("dumps");
    assert!(lines.len() > 1 << 20, "{} bytes fit in a pipe", lines.len());
    let mut child = Command::new(BIN)
        .args(["dump", big.to_str().expect("UTF-8")])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary runs");
    drop(child.stdout.take());
    let output = child.wait_with_output().expect("exits");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
