//! `evaluate NET`: for each line of standard input, an SFEN with or without
//! its leading `sfen`, prints the evaluation in centipawns for the side to
//! move, then the inputs active in Black's view and in White's, each ascending
//! and comma-separated, all three tab-separated.
//!
//! Caller: the trainer's parity tests under `train/tests`, which hold their
//! own HalfKP and their own forward pass to these lines.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use rinsai_nnue::{Accumulator, Activations, MAX_ACTIVE, Network, active_features, load_network};
use shogi_core::{Color, Hand, PartialPosition, Square};
use shogi_usi_parser::FromUsi;

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let (Some(path), None) = (args.next().map(PathBuf::from), args.next()) else {
        eprintln!("usage: evaluate NET < SFENS");
        return ExitCode::FAILURE;
    };
    let loaded = std::fs::read(&path)
        .map_err(|e| e.to_string())
        .and_then(|bytes| load_network(&bytes).map_err(|e| e.to_string()));
    let network = match loaded {
        Ok(network) => network,
        Err(e) => {
            eprintln!("evaluate: {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    };
    match run(&network) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("evaluate: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(network: &Network) -> Result<(), String> {
    let mut accumulator = Accumulator::new(network);
    let mut activations = Activations::default();
    let mut out = io::stdout().lock();
    for (number, line) in io::stdin().lock().lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        let at = |why: String| format!("line {}: {why}", number + 1);
        let sfen = line.trim();
        let args = if sfen.starts_with("sfen ") {
            sfen.to_owned()
        } else {
            format!("sfen {sfen}")
        };
        let position = PartialPosition::from_usi(&args).map_err(|e| at(format!("{e:?}")))?;
        let [black, white] = Color::all().map(|perspective| inputs(&position, perspective));
        let (black, white) = (black.map_err(at)?, white.map_err(at)?);
        accumulator.refresh(network, Color::Black, black.iter().copied());
        accumulator.refresh(network, Color::White, white.iter().copied());
        let centipawns = network.evaluate(&accumulator, position.side_to_move(), &mut activations);
        writeln!(out, "{centipawns}\t{}\t{}", joined(&black), joined(&white))
            .map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

/// `perspective`'s active inputs, ascending, refused past [`MAX_ACTIVE`],
/// where the network's bound no longer keeps the accumulator in range.
fn inputs(position: &PartialPosition, perspective: Color) -> Result<Vec<usize>, String> {
    let king = position
        .king_position(perspective)
        .ok_or_else(|| format!("no {perspective:?} king"))?;
    let board = Square::all().filter_map(|square| Some((square, position.piece_at(square)?)));
    let hands: [Hand; 2] = Color::all().map(|color| position.hand_of_a_player(color));
    let mut inputs: Vec<usize> = active_features(perspective, king, board, hands).collect();
    if inputs.len() > MAX_ACTIVE {
        return Err(format!(
            "{} inputs in {perspective:?}'s view, past {MAX_ACTIVE}",
            inputs.len()
        ));
    }
    inputs.sort_unstable();
    Ok(inputs)
}

fn joined(inputs: &[usize]) -> String {
    inputs
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}
