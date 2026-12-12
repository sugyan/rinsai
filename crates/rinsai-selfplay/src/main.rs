use std::process::ExitCode;

fn main() -> ExitCode {
    rinsai_selfplay::cli::main(std::env::args_os().skip(1).collect())
}
