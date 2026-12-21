//! `small-dataset --out DIR`: writes one shard of a few short, shallow games,
//! and its manifest, into DIR.
//!
//! Caller: the trainer's parity tests under `train/tests`, which decode the
//! shard beside `rinsai-selfplay dump`. Its labels are too shallow to train
//! on, and its manifest names a placeholder rev rather than a commit.

use std::path::PathBuf;
use std::process::ExitCode;

use rinsai_selfplay::config::GenConfig;
use rinsai_selfplay::run::{GenerateOptions, generate};

const PLACEHOLDER_REV: &str = "0000000000000000000000000000000000000000";

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let out = match (args.next(), args.next(), args.next()) {
        (Some(flag), Some(dir), None) if flag == "--out" => PathBuf::from(dir),
        _ => {
            eprintln!("usage: small-dataset --out DIR");
            return ExitCode::FAILURE;
        }
    };
    let config = GenConfig {
        name: "small".to_owned(),
        label_depth: 2,
        label_nodes: None,
        hash_mb: 1,
        max_plies: 160,
        random_plies: 8..=16,
        games_per_shard: 8,
        seed: 1,
    };
    let options = GenerateOptions {
        out,
        shards: 0..1,
        rev: PLACEHOLDER_REV.to_owned(),
        concurrency: 1,
        resume: false,
    };
    match generate(&config, &options, &|line| {
        eprintln!("small-dataset: {line}")
    }) {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("small-dataset: {e}");
            ExitCode::FAILURE
        }
    }
}
