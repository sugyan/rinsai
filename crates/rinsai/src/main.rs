use std::ffi::OsString;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use rinsai_search::NegamaxSearcher;

fn main() -> ExitCode {
    // Anything unrecognised is a warning, not a refusal: an engine that will
    // not start is useless to an operator halfway through a tournament.
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--version" | "-V") => {
                // A direct write to stdout, legitimate for the same reason
                // `bench` is: no protocol is running and the process exits when
                // this returns. Everything a *session* writes goes through
                // `Output`, because stdout is the USI channel and a stray
                // `println!` corrupts a live game.
                #[allow(clippy::print_stdout)]
                {
                    println!("rinsai {}", env!("CARGO_PKG_VERSION"));
                }
                return ExitCode::SUCCESS;
            }
            // `bench [depth] [--eval-file path]`, the search analogue of
            // perft. It ends the process, so it can never overlap a session.
            Some("bench") => {
                let mut depth = None;
                let mut eval_file = None;
                while let Some(value) = args.next() {
                    if value == "--eval-file" {
                        let Some(path) = args.next() else {
                            eprintln!("rinsai: bench: --eval-file needs a path");
                            return ExitCode::FAILURE;
                        };
                        if eval_file.replace(PathBuf::from(path)).is_some() {
                            eprintln!("rinsai: bench: more than one --eval-file");
                            return ExitCode::FAILURE;
                        }
                        continue;
                    }
                    match value.to_str().and_then(|v| v.parse().ok()) {
                        Some(_) if depth.is_some() => {
                            eprintln!("rinsai: bench: more than one depth");
                            return ExitCode::FAILURE;
                        }
                        Some(d) => depth = Some(d),
                        None => {
                            let value = value.to_string_lossy();
                            eprintln!("rinsai: bench: `{value}` is not a depth");
                            return ExitCode::FAILURE;
                        }
                    }
                }
                let depth = depth.unwrap_or(rinsai::bench::BENCH_DEPTH);
                return if rinsai::bench::run(depth, eval_file.as_deref()) {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            // A CSA client instead of USI on stdio. Strict where USI is lenient:
            // a client left running on a mistyped setting plays games nobody
            // meant, so every argument after this one must be understood.
            Some("--csa") => {
                let rest: Vec<String> = match args.map(OsString::into_string).collect() {
                    Ok(rest) => rest,
                    Err(arg) => {
                        let arg = arg.to_string_lossy();
                        eprintln!("rinsai: csa: `{arg}` is not UTF-8");
                        return ExitCode::from(rinsai::csa::CONFIG_ERROR_STATUS);
                    }
                };
                let password = std::env::var(rinsai::csa::PASSWORD_ENV).ok();
                return match rinsai::csa::Config::from_args(&rest, password) {
                    Ok(config) => {
                        rinsai::csa::run(&config, NegamaxSearcher::with_hash_mb(config.hash_mb()))
                    }
                    Err(e) => {
                        eprintln!("rinsai: csa: {e}");
                        ExitCode::from(rinsai::csa::CONFIG_ERROR_STATUS)
                    }
                };
            }
            _ => {
                let arg = arg.to_string_lossy();
                eprintln!("rinsai: ignoring unrecognised argument `{arg}`");
            }
        }
    }

    // `stdout()` rather than `stdout().lock()`: the lock guard is not `Send`,
    // and the handle has to reach the search thread. `Output` serialises writes
    // itself, so the extra internal lock costs nothing at USI's line volume.
    rinsai::usi::run(io::stdin().lock(), io::stdout(), NegamaxSearcher::new());
    ExitCode::SUCCESS
}
