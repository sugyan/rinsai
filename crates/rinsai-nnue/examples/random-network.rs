//! `random-network --seed N --out PATH`: writes a network of `SHAPE`, with
//! weights drawn from `Rng::new(N)`, for `rinsai bench --eval-file` to measure
//! inference throughput on. Its evaluations mean nothing.

use std::path::PathBuf;
use std::process::ExitCode;

use rinsai_nnue::testing::{Raw, Rng};

/// The `(l1, l2, l3)` inference throughput is measured at.
const SHAPE: (usize, usize, usize) = (256, 32, 32);

fn main() -> ExitCode {
    let mut seed = None;
    let mut out = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next();
        match (arg.to_str(), value) {
            (Some("--seed"), Some(value)) => seed = value.to_str().and_then(|v| v.parse().ok()),
            (Some("--out"), Some(value)) => out = Some(PathBuf::from(value)),
            _ => {
                eprintln!("usage: random-network --seed N --out PATH");
                return ExitCode::FAILURE;
            }
        }
    }
    let (Some(seed), Some(out)) = (seed, out) else {
        eprintln!("usage: random-network --seed N --out PATH");
        return ExitCode::FAILURE;
    };
    let (l1, l2, l3) = SHAPE;
    let bytes = Raw::random(&mut Rng::new(seed), l1, l2, l3).encode();
    if let Err(e) = std::fs::write(&out, bytes) {
        eprintln!("random-network: {}: {e}", out.display());
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
