//! `random-network --seed N --out PATH`: writes a 256x2-32-32 network with
//! weights drawn from `Rng::new(N)`, the shape inference throughput is
//! measured on. Its evaluations mean nothing.

use std::path::PathBuf;
use std::process::ExitCode;

use rinsai_nnue::testing::{Raw, Rng};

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
    let bytes = Raw::random(&mut Rng::new(seed), 256, 32, 32).encode();
    if let Err(e) = std::fs::write(&out, bytes) {
        eprintln!("random-network: {}: {e}", out.display());
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
