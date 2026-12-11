//! `rinsai bench` — fixed positions at a fixed depth, reporting node counts.
//!
//! The search analogue of perft: **a patch that moves a count without meaning
//! to is a bug rather than an improvement**. The times beside them are for the
//! operator; nothing depends on them.
//!
//! **Everything that could move a count is fixed here, not inherited** — the
//! position set, the depth, and the table size.

// No protocol is running and the process exits when this returns — the same
// standing as `main`'s `--version`.
#![allow(clippy::print_stdout)]

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rinsai_nnue::Network;
use rinsai_search::{
    Game, Limits, NegamaxSearcher, SearchJob, SearchSignals, Searcher, SilentSink,
};

/// Compiled in rather than read at runtime, so a count cannot depend on the
/// working directory the engine was launched from.
const POSITIONS: &str = include_str!("../../../positions/bench-v1.sfen");

/// The depth the frozen counts were taken at, and what `rinsai bench` with no
/// argument runs.
pub const BENCH_DEPTH: u32 = 4;

/// The table `bench` runs with, whatever `USI_Hash` says. ⚠️ Table size changes
/// node counts on its own, so a baseline at the operator's setting is one
/// nobody else can reproduce.
const BENCH_HASH_MB: usize = 16;

/// What every position is expected to cost at [`BENCH_DEPTH`], in order.
///
/// ⚠️ **A mismatch here is a finding, not a maintenance chore**: updating this
/// table is the last step of answering "which patch moved it", not the first.
/// The counts are at `BENCH_HASH_MB` and at no other table size.
const EXPECTED: &[u64] = &[
    1_775,   // startpos
    1_843,   // startpos moves 7g7f 3c3d
    2_186,   // startpos moves 2g2f 8c8d 2f2e 8d8e
    5_813,   // startpos moves 7g7f 3c3d 2g2f 4c4d 2f2e 2b3c
    188_581, // matsuri, the drop-heavy middlegame
    104,     // two lone kings
    99,      // 頭金
];

/// One position's result.
struct Row {
    args: String,
    nodes: u64,
    elapsed: Duration,
}

/// The position arguments in the committed set, comments and blanks dropped.
fn positions() -> Vec<&'static str> {
    POSITIONS
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect()
}

/// Runs the set at `depth`, evaluating with `network` or by material, and
/// returns a row per position.
///
/// ⚠️ **`new_game` between positions, and it is not tidiness**: the table
/// survives a search by design, so without it the counts would depend on the
/// order of the file.
fn measure(depth: u32, network: Option<Arc<Network>>) -> Result<Vec<Row>, String> {
    let mut searcher = NegamaxSearcher::with_hash_mb(BENCH_HASH_MB);
    searcher.set_network(network);
    let mut rows = Vec::new();

    for args in positions() {
        let game = Game::from_usi_position(args).map_err(|e| format!("`{args}`: {e}"))?;
        searcher.new_game();

        let job = SearchJob {
            id: rows.len() as u64,
            game,
            limits: Limits {
                depth: Some(depth),
                ..Limits::default()
            },
            signals: std::sync::Arc::new(SearchSignals::new()),
        };
        let started = Instant::now();
        let _ = searcher.search(&job, &SilentSink);
        rows.push(Row {
            args: args.to_owned(),
            nodes: searcher.nodes(),
            elapsed: started.elapsed(),
        });
    }
    Ok(rows)
}

/// Runs the bench and prints it, evaluating with the network in `eval_file`
/// or by material. `true` if everything a baseline exists for matched —
/// including at a depth or with a network that has no baseline, where there
/// is nothing to disagree with.
#[must_use]
pub fn run(depth: u32, eval_file: Option<&Path>) -> bool {
    let network = match eval_file.map(crate::eval_file::load).transpose() {
        Ok(network) => network.map(Arc::new),
        Err(e) => {
            let path = eval_file.unwrap_or(Path::new("")).display();
            eprintln!("rinsai: bench: {path}: {e}");
            return false;
        }
    };
    let evaluating = match &network {
        Some(network) => format!("{network:?}"),
        None => "material".to_owned(),
    };
    let verifying = depth == BENCH_DEPTH && network.is_none();
    let rows = match measure(depth, network) {
        Ok(rows) => rows,
        Err(e) => {
            eprintln!("rinsai: bench: the committed position set does not parse: {e}");
            return false;
        }
    };

    println!(
        "rinsai bench — depth {depth}, hash {BENCH_HASH_MB} MiB, {} positions, {evaluating}",
        rows.len()
    );
    if !verifying {
        println!("(no frozen counts here; the baseline is depth {BENCH_DEPTH} by material)");
    }
    println!();

    let mut ok = true;
    for (i, row) in rows.iter().enumerate() {
        let verdict = match (verifying, EXPECTED.get(i)) {
            (true, Some(&want)) if want == row.nodes => "ok".to_owned(),
            (true, Some(&want)) => {
                ok = false;
                format!("MISMATCH, expected {want}")
            }
            // A position with no baseline beside it means the set and the table
            // have drifted apart, which is itself the failure.
            (true, None) => {
                ok = false;
                "MISSING BASELINE".to_owned()
            }
            (false, _) => String::new(),
        };
        println!(
            "{:>2}  {:>12} nodes  {:>7} ms  {}  {}",
            i + 1,
            row.nodes,
            row.elapsed.as_millis(),
            row.args,
            verdict
        );
    }

    if verifying && EXPECTED.len() != rows.len() {
        ok = false;
        eprintln!(
            "rinsai: bench: {} positions against {} frozen counts",
            rows.len(),
            EXPECTED.len()
        );
    }

    let nodes: u64 = rows.iter().map(|row| row.nodes).sum();
    let elapsed: Duration = rows.iter().map(|row| row.elapsed).sum();
    let nps = rinsai_search::nps(nodes, elapsed);
    println!();
    println!(
        "total {nodes} nodes in {} ms ({nps} nps)",
        elapsed.as_millis()
    );
    if verifying {
        println!("{}", if ok { "counts match" } else { "COUNTS MOVED" });
    }
    ok
}

#[cfg(test)]
mod tests {
    use rinsai_nnue::testing::{Raw, Rng, SIMD_SHAPE};

    use super::*;

    fn counts(depth: u32, network: Option<Arc<Network>>) -> Vec<u64> {
        let rows = measure(depth, network).expect("the committed set parses");
        rows.iter().map(|row| row.nodes).collect()
    }

    /// The regression test proper: the committed counts are what the search
    /// produces today.
    ///
    /// **It goes red for almost any search change, and that is its purpose.**
    /// When it fires, find out what moved before touching [`EXPECTED`].
    #[test]
    fn the_frozen_counts_are_what_the_search_produces() {
        assert_eq!(
            counts(BENCH_DEPTH, None),
            EXPECTED,
            "the bench counts moved"
        );
    }

    /// The counts with a network: a search change moves them as it moves the
    /// material ones. The network is [`SIMD_SHAPE`]'s, so every vector kernel
    /// runs a whole vector and a tail in these searches.
    ///
    /// Sabotage: on AVX2, drop the dot product's scalar tail or the clip's
    /// permute, and this fails.
    #[test]
    fn the_counts_with_a_network_are_frozen_too() {
        let (l1, l2, l3) = SIMD_SHAPE;
        let network = Raw::random(&mut Rng::new(1), l1, l2, l3).load();
        assert_eq!(
            counts(3, Some(Arc::new(network))),
            [2_353, 9_001, 4_128, 5_257, 22_279, 74, 101],
            "the counts with a network moved"
        );
    }

    /// …and it reproduces. The counts are a regression test only because the
    /// search is deterministic, and nothing else in the suite says so.
    ///
    /// ⚠️ **No sabotage note, because none of the obvious mutations reach it.**
    /// `measure` builds a fresh searcher per call, so anything that changes both
    /// runs alike — dropping the `new_game`, resizing the table — leaves the two
    /// vectors equal. What this covers is a search seeded from something
    /// outside its inputs.
    #[test]
    fn the_bench_is_deterministic() {
        assert_eq!(counts(3, None), counts(3, None));
    }

    /// The set is what the file says, and the table beside it has not drifted.
    #[test]
    fn every_position_has_a_frozen_count_and_parses() {
        let set = positions();
        assert_eq!(set.len(), EXPECTED.len(), "{set:?}");
        for args in set {
            Game::from_usi_position(args).unwrap_or_else(|e| panic!("`{args}`: {e}"));
        }
    }
}
