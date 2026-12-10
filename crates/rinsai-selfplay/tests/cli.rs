//! The binary's exit codes, through a real process.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rinsai_selfplay::config::GenConfig;
use rinsai_selfplay::run::{GenerateOptions, generate};

fn selfplay(args: &[&str]) -> i32 {
    Command::new(env!("CARGO_BIN_EXE_rinsai-selfplay"))
        .args(args)
        .output()
        .expect("the binary runs")
        .status
        .code()
        .expect("exited")
}

#[test]
fn a_bad_command_line_exits_2() {
    assert_eq!(selfplay(&[]), 2);
    assert_eq!(selfplay(&["generate"]), 2);
    assert_eq!(selfplay(&["generate", "--shards", "0..1", "--bogus"]), 2);
    assert_eq!(
        selfplay(&[
            "generate",
            "--shards",
            "0..1",
            "--rev",
            "not-a-rev",
            "--out",
            "/nonexistent/x"
        ]),
        2
    );
}

/// A directory the library generated verifies, and stops verifying once a
/// shard byte changes.
#[test]
fn verify_exits_0_on_a_fresh_run_and_1_once_corrupted() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("rinsai-selfplay-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let config = GenConfig {
        name: "tiny".to_owned(),
        label_depth: 2,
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
    };
    generate(&config, &options, &|_| {}).expect("generates");
    let arg = dir.to_str().expect("UTF-8");
    assert_eq!(selfplay(&["verify", arg]), 0);

    let shard = dir.join("shard-000000.bin");
    let mut bytes = fs::read(&shard).expect("written");
    bytes[0] ^= 1;
    fs::write(&shard, bytes).expect("writable");
    assert_eq!(selfplay(&["verify", arg]), 1);
    let _ = fs::remove_dir_all(&dir);
}
