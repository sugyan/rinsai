//! USI conformance dialogues.
//!
//! The protocol loop is our own code, so it carries its own tests. Two
//! properties make the suite deterministic and **sleep-free**:
//!
//! 1. `usi::run` returns only after the search thread has been joined, so when
//!    it returns every byte has been written and flushed. Each script ends with
//!    `quit` (or end of input) and the whole transcript is then asserted on.
//! 2. The [`Searcher`] seam lets a test inject [`CapturingSearcher`], which
//!    records the jobs it was handed and can be told to block until signalled.
//!    "Did `go infinite` reach the search as `infinite`?" becomes a value
//!    assertion rather than a timing one. ⚠️ They do *not* cover whether the
//!    searcher **honours** `infinite` — `CapturingSearcher` blocks on its own
//!    flag — which is tested in `rinsai-search`.
//!
//! Which move the engine chose is *never* asserted: shunsai's public
//! documentation says nothing about generation order, so naming a move here
//! would be a false regression waiting for the next shunsai bump.
//! [`assert_legal_after`] asserts the property that actually matters.

use std::io::{Cursor, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rinsai_nnue::testing::Raw;
use rinsai_nnue::{Accumulator, Activations, Network};
use rinsai_search::{
    BestMove, Game, InfoSink, Limits, NegamaxSearcher, Score, SearchJob, Searcher,
};
use shogi_core::Color;

// ---------------------------------------------------------------- scaffolding

/// A `Write` the test can read back once `run` has returned.
#[derive(Clone)]
struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Records every job it is handed, and optionally waits to be signalled before
/// answering — which is how a test holds a search "in progress" without a sleep.
#[derive(Clone, Default)]
struct Recorded {
    jobs: Arc<Mutex<Vec<(u64, Limits, String)>>>,
    /// Every `set_hash_mb` the protocol layer delivered, in order.
    hash_mb: Arc<Mutex<Vec<usize>>>,
    /// Every `set_delivery_margin` the protocol layer delivered, in order.
    margin: Arc<Mutex<Vec<Duration>>>,
    /// Every `set_network` the protocol layer delivered, in order, each
    /// network as what it evaluates an accumulator of zeros at: the networks
    /// these tests write are [`Raw::constant`]s, so that is their constant.
    networks: Arc<Mutex<Vec<Option<i32>>>>,
}

impl Recorded {
    fn jobs(&self) -> Vec<(u64, Limits, String)> {
        self.jobs.lock().unwrap().clone()
    }

    fn hash_mb(&self) -> Vec<usize> {
        self.hash_mb.lock().unwrap().clone()
    }

    fn margin(&self) -> Vec<Duration> {
        self.margin.lock().unwrap().clone()
    }

    fn networks(&self) -> Vec<Option<i32>> {
        self.networks.lock().unwrap().clone()
    }
}

struct CapturingSearcher {
    recorded: Recorded,
    block: bool,
}

impl Searcher for CapturingSearcher {
    fn search(&mut self, job: &SearchJob, _out: &dyn InfoSink) -> BestMove {
        self.recorded
            .jobs
            .lock()
            .unwrap()
            .push((job.id, job.limits, job.game.sfen()));
        while self.block && !job.signals.stopped() && !job.signals.ponder_hit() {
            job.signals.wait_until_signalled();
        }
        BestMove::Resign
    }

    fn set_hash_mb(&mut self, mb: usize) {
        self.recorded.hash_mb.lock().unwrap().push(mb);
    }

    fn set_delivery_margin(&mut self, margin: Duration) {
        self.recorded.margin.lock().unwrap().push(margin);
    }

    fn set_network(&mut self, network: Option<Arc<Network>>) {
        let constant = network.map(|network| {
            network.evaluate(
                &Accumulator::new(&network),
                Color::Black,
                &mut Activations::default(),
            )
        });
        self.recorded.networks.lock().unwrap().push(constant);
    }
}

fn drive<S: Searcher + 'static>(searcher: S, script: impl AsRef<[u8]>) -> Vec<String> {
    let buf = SharedBuf(Arc::new(Mutex::new(Vec::new())));
    rinsai::usi::run(Cursor::new(script.as_ref().to_vec()), buf.clone(), searcher);
    let bytes = buf.0.lock().unwrap().clone();
    String::from_utf8(bytes)
        .expect("the engine only writes UTF-8")
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Runs a script against the real engine.
///
/// **One MiB of transposition table, not the advertised default**, because
/// every dialogue here builds a searcher. Nothing in this file depends on the
/// size; `usi::options` holds the test that the default is honoured.
fn dialogue(script: &str) -> Vec<String> {
    drive(NegamaxSearcher::with_hash_mb(1), script)
}

/// Runs a script against a recording searcher, returning the transcript and
/// what the searcher saw.
fn dialogue_capturing(script: impl AsRef<[u8]>, block: bool) -> (Vec<String>, Recorded) {
    let recorded = Recorded::default();
    let lines = drive(
        CapturingSearcher {
            recorded: recorded.clone(),
            block,
        },
        script,
    );
    (lines, recorded)
}

/// A file under the target's scratch directory holding `raw`, by a `name`
/// no other test uses.
fn network_file(name: &str, raw: &Raw) -> String {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, raw.encode()).expect("the scratch directory is writable");
    path.to_str().expect("a UTF-8 path").to_owned()
}

/// The moves after ` pv ` in an `info` line, as USI tokens.
fn pv_of(line: &str) -> Vec<&str> {
    line.split(" pv ")
        .nth(1)
        .map(|tail| tail.split_whitespace().collect())
        .unwrap_or_default()
}

fn bestmoves(lines: &[String]) -> Vec<&str> {
    lines
        .iter()
        .filter(|l| l.starts_with("bestmove"))
        .map(String::as_str)
        .collect()
}

/// Asserts that the move the engine answered is legal in the position the
/// engine was given — the only thing a test may say about a chosen move.
fn assert_legal_after(position_args: &str, bestmove_line: &str) {
    let token = bestmove_line
        .strip_prefix("bestmove ")
        .unwrap_or_else(|| panic!("`{bestmove_line}` is not a bestmove line"));
    let mut game = Game::from_usi_position(position_args).expect("the fixture position parses");
    game.push_usi_move(token)
        .unwrap_or_else(|e| panic!("the engine answered `{token}`, which is not legal: {e}"));
}

// ------------------------------------------------------------------ handshake

#[test]
fn usi_handshake_ends_in_usiok() {
    let lines = dialogue("usi\nquit\n");
    // The version comes from the manifest, as it does in `usi_process.rs`:
    // spelling it out here would make the next `version` bump a red test that
    // says nothing about the protocol.
    assert_eq!(
        lines[0],
        format!("id name rinsai {}", env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(lines[1], "id author sugyan");
    assert!(
        lines[2..lines.len() - 1]
            .iter()
            .all(|l| l.starts_with("option name "))
    );
    assert_eq!(lines.last().map(String::as_str), Some("usiok"));
}

#[test]
fn isready_answers_before_and_after_a_position() {
    let lines =
        dialogue("usi\nisready\nposition startpos moves 7g7f\nisready\ngo movetime 1\nquit\n");
    assert_eq!(lines.iter().filter(|l| *l == "readyok").count(), 2);
    assert_eq!(bestmoves(&lines).len(), 1);
    // It is White to move after 7g7f, so a Black move would be rejected here.
    assert_legal_after("startpos moves 7g7f", bestmoves(&lines)[0]);
}

/// The handshake is not a precondition: a harness may go straight to work.
#[test]
fn a_go_without_a_handshake_still_answers() {
    let lines = dialogue("position startpos\ngo movetime 1\nquit\n");
    assert_eq!(bestmoves(&lines).len(), 1);
    assert_legal_after("startpos", bestmoves(&lines)[0]);
}

// ------------------------------------------------------------------- position

#[test]
fn an_sfen_root_is_accepted() {
    let sfen = "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    let lines = dialogue(&format!("position {sfen}\ngo movetime 1\nquit\n"));
    assert_eq!(bestmoves(&lines).len(), 1);
    assert_legal_after(sfen, bestmoves(&lines)[0]);
}

#[test]
fn moves_with_a_promotion_are_applied() {
    let args = "startpos moves 7g7f 3c3d 8h2b+ 3a2b";
    let lines = dialogue(&format!("position {args}\ngo movetime 1\nquit\n"));
    assert!(!lines.iter().any(|l| l.contains("error:")));
    assert_legal_after(args, bestmoves(&lines)[0]);
}

/// USI drop notation carries no colour. Sabotage: remove the colour rewrite in
/// `Game::push_usi_move` and `P*9b` becomes a Black pawn drop that Black has
/// not got in hand, so `is_legal` rejects it, so the whole `position` is
/// rejected — and this assertion catches it.
#[test]
fn drops_take_the_side_to_move_colour() {
    let args = "sfen 9/9/9/9/9/9/9/9/K7k b Rp 1 moves R*9a P*9b";
    let (lines, recorded) =
        dialogue_capturing(format!("position {args}\ngo movetime 1\nquit\n"), false);
    assert!(!lines.iter().any(|l| l.contains("error:")), "{lines:?}");

    // Compared against a position built independently rather than an SFEN
    // written out by hand — which would only be recording someone's guess.
    // The exact board is pinned down by `Game`'s own unit test.
    let expected = Game::from_usi_position(args).expect("the fixture parses");
    assert_eq!(recorded.jobs()[0].2, expected.sfen());
}

/// Sabotage: an implementation that applied moves one at a time would leave the
/// board after `7g7f 3c3d`, and the answer below would be legal there. Building
/// into a scratch `Game` and assigning only on success is what this pins down.
#[test]
fn an_illegal_move_rejects_the_whole_position_command() {
    // 5e is empty in every position reachable from startpos in two moves.
    let script = "position startpos moves 7g7f\n\
                  position startpos moves 7g7f 3c3d 5e5d 8h2b+\n\
                  go movetime 1\nquit\n";
    let lines = dialogue(script);

    let errors: Vec<&String> = lines.iter().filter(|l| l.contains("error:")).collect();
    assert_eq!(errors.len(), 1, "{lines:?}");
    assert!(errors[0].starts_with("info string error: position rejected:"));
    assert!(errors[0].contains("move 3"), "{}", errors[0]);

    // The board is still the one after 7g7f only — so it is White to move, and
    // a move legal after `7g7f 3c3d` would not be legal here.
    assert_legal_after("startpos moves 7g7f", bestmoves(&lines)[0]);
}

#[test]
fn an_unparseable_sfen_keeps_the_previous_position() {
    let script = "position startpos moves 7g7f\n\
                  position sfen not/a/real/sfen b - 1\n\
                  go movetime 1\nquit\n";
    let lines = dialogue(script);
    assert_eq!(lines.iter().filter(|l| l.contains("error:")).count(), 1);
    assert_legal_after("startpos moves 7g7f", bestmoves(&lines)[0]);
}

/// A lone king with no pieces and an empty hand has no legal move — no mate
/// geometry needed.
#[test]
fn no_legal_move_yields_bestmove_resign() {
    let lines = dialogue("position sfen 4k4/9/9/9/9/9/9/9/9 b - 1\ngo movetime 1\nquit\n");
    assert_eq!(bestmoves(&lines), vec!["bestmove resign"]);
}

/// 入玉宣言 reaches the wire as `bestmove win`.
///
/// What this covers is the path from the search's verdict to the line; the
/// rule's own boundaries are pinned where it lives.
#[test]
fn a_declarable_position_yields_bestmove_win() {
    let declarable = "sfen +R+R+B+BGGGGK/SSSS5/9/9/9/9/9/9/k8 b - 1";
    let lines = dialogue(&format!("position {declarable}\ngo movetime 1\nquit\n"));
    assert_eq!(bestmoves(&lines), vec!["bestmove win"]);

    let short = "sfen +R+R+B+BGGG1K/SSSS5/9/9/9/9/9/9/k8 b - 1";
    let lines = dialogue(&format!("position {short}\ngo movetime 1\nquit\n"));
    let answered = bestmoves(&lines);
    assert_eq!(answered.len(), 1, "{lines:?}");
    assert_ne!(answered[0], "bestmove win");
    assert_legal_after(short, answered[0]);
}

// -------------------------------------------------------------------------- go

#[test]
fn every_go_field_reaches_the_search() {
    let (lines, recorded) = dialogue_capturing(
        "position startpos\ngo btime 300000 wtime 299000 byoyomi 5000 depth 8 nodes 1000\nquit\n",
        false,
    );
    assert_eq!(bestmoves(&lines).len(), 1);

    let (id, limits, sfen) = recorded.jobs()[0].clone();
    assert_eq!(id, 1);
    assert_eq!(
        limits.btime,
        Some(std::time::Duration::from_millis(300_000))
    );
    assert_eq!(
        limits.wtime,
        Some(std::time::Duration::from_millis(299_000))
    );
    assert_eq!(
        limits.byoyomi,
        Some(std::time::Duration::from_millis(5_000))
    );
    assert_eq!(limits.depth, Some(8));
    assert_eq!(limits.nodes, Some(1_000));
    assert!(!limits.infinite);
    assert!(sfen.starts_with("lnsgkgsnl"));
}

/// This asserts that `go infinite` *reaches the searcher* and that exactly
/// one `bestmove` comes back — not that the searcher honours it. `drive`
/// injects [`CapturingSearcher`], which blocks on its own flag, so deleting the
/// wait loop from `NegamaxSearcher::finish` leaves this green; the test that
/// goes red is
/// `negamax::tests::go_infinite_waits_for_stop_even_with_nothing_to_search`.
#[test]
fn go_infinite_waits_for_stop() {
    let (lines, recorded) =
        dialogue_capturing("position startpos\ngo infinite\nstop\nquit\n", true);
    assert!(recorded.jobs()[0].1.infinite);
    assert_eq!(bestmoves(&lines).len(), 1);
}

#[test]
fn go_mate_answers_checkmate_and_never_a_bestmove() {
    for line in ["go mate 1000", "go mate infinite"] {
        let lines = dialogue(&format!("position startpos\n{line}\nquit\n"));
        assert!(
            lines.contains(&"checkmate notimplemented".to_owned()),
            "{lines:?}"
        );
        assert!(bestmoves(&lines).is_empty(), "{lines:?}");
    }
}

/// A protocol violation, answered rather than dropped. The worker is a single
/// FIFO, so both searches answer and they answer in order.
#[test]
fn a_second_go_while_searching_yields_two_bestmoves_in_order() {
    let (lines, recorded) = dialogue_capturing(
        "position startpos\ngo infinite\ngo movetime 1\nquit\n",
        true,
    );
    assert_eq!(bestmoves(&lines).len(), 2);
    assert!(lines.iter().any(|l| l.contains("warning: `go` received")));
    assert_eq!(
        recorded
            .jobs()
            .iter()
            .map(|(id, ..)| *id)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
}

// -------------------------------------------------------------- idle and exit

/// A `bestmove` nobody asked for desynchronises the GUI, so a stray `stop` must
/// produce nothing at all.
#[test]
fn stop_and_ponderhit_are_silent_when_idle() {
    let lines = dialogue("usi\nstop\nponderhit\nquit\n");
    assert!(bestmoves(&lines).is_empty());
    assert!(!lines.iter().any(|l| l.starts_with("info")), "{lines:?}");
}

#[test]
fn gameover_during_a_search_stops_it() {
    let (lines, _) = dialogue_capturing(
        "position startpos\ngo infinite\ngameover lose\nquit\n",
        true,
    );
    assert_eq!(bestmoves(&lines).len(), 1);
}

/// A hang *is* the failure here: `run` not returning means the test never ends.
#[test]
fn quit_during_a_search_terminates_and_still_answers() {
    let (lines, _) = dialogue_capturing("position startpos\ngo infinite\nquit\n", true);
    assert_eq!(bestmoves(&lines).len(), 1);
}

#[test]
fn quit_alone_says_nothing() {
    assert!(dialogue("quit\n").is_empty());
}

/// GUIs and harnesses do simply close the pipe.
#[test]
fn end_of_input_behaves_like_quit() {
    let lines = dialogue("usi\nisready\n");
    assert_eq!(lines.last().map(String::as_str), Some("readyok"));
}

// ------------------------------------------------------------- odds and ends

#[test]
fn usinewgame_is_silent_and_does_not_disturb_the_next_search() {
    let lines = dialogue("usi\nisready\nusinewgame\nposition startpos\ngo movetime 1\nquit\n");
    assert_eq!(bestmoves(&lines).len(), 1);
    assert_legal_after("startpos", bestmoves(&lines)[0]);
}

/// A known option that is not yet acted on says so, once the operator has
/// actually changed it. An unknown one is accepted in silence, because the
/// specification requires ignoring what an engine does not understand.
///
/// The unhonoured option is `USI_Ponder`, not `USI_Hash`: the disclosure
/// deletes itself as each option's step lands, and `USI_Hash`'s has.
#[test]
fn setoption_discloses_the_accepted_but_unused_and_ignores_the_unknown() {
    let lines = dialogue(
        "usi\n\
         setoption name USI_Ponder value true\n\
         setoption name Nonsense value 3\n\
         isready\nquit\n",
    );
    assert!(lines.contains(&"readyok".to_owned()));
    assert!(
        lines
            .iter()
            .any(|l| l.contains("USI_Ponder is accepted but not yet used")),
        "{lines:?}"
    );
    assert!(!lines.iter().any(|l| l.contains("Nonsense")), "{lines:?}");
}

/// …and an option that *is* acted on has to reach the searcher, with the value
/// the operator sent. Delivery only: what happens to the memory is
/// `rinsai-search`'s, since a dialogue could observe a resize only by timing.
///
/// Sabotage: empty the `Slot::HashMb` arm of `Engine::set_option` to `{}`;
/// the searcher then records no sizes at all.
#[test]
fn setoption_usi_hash_reaches_the_searcher() {
    let (lines, recorded) = dialogue_capturing(
        "usi\n\
         setoption name USI_Hash value 2\n\
         setoption name Nonsense value 3\n\
         setoption name USI_Hash value 4\n\
         isready\nquit\n",
        false,
    );
    assert!(lines.contains(&"readyok".to_owned()));
    assert_eq!(recorded.hash_mb(), vec![2, 4]);
    // An honoured option must not also disclose itself as unused. Not
    // "no line mentions it": the handshake declares it, which is required.
    assert!(
        !lines.iter().any(|l| l.contains("not yet used")),
        "{lines:?}"
    );
}

/// The delivery margin reaches the searcher too, converted to a `Duration` at
/// this boundary. Delivery only: a dialogue cannot observe what a margin does
/// to a deadline without timing the search.
///
/// Sabotage: empty the `Slot::DeliveryMarginMs` arm of `Engine::set_option` to
/// `{}`. Not *deleting* it — `Slot`'s exhaustive `match` refuses to compile,
/// which is the property that enum exists for.
#[test]
fn setoption_delivery_margin_reaches_the_searcher() {
    let (lines, recorded) = dialogue_capturing(
        "usi\n\
         setoption name DeliveryMargin value 0\n\
         setoption name DeliveryMargin value 120\n\
         isready\nquit\n",
        false,
    );
    assert!(lines.contains(&"readyok".to_owned()));
    assert_eq!(
        recorded.margin(),
        vec![Duration::ZERO, Duration::from_millis(120)]
    );
    assert!(
        !lines.iter().any(|l| l.contains("not yet used")),
        "{lines:?}"
    );
}

/// `EvalFile` reaches the searcher at the first `isready` after each
/// `setoption` of it, the same value again included, and at no other;
/// `<empty>` and an empty value both go back to material.
///
/// Sabotage: leave `eval_file_unsent` unset on `setoption` and nothing reaches
/// the searcher; never clear it after a delivery and the bare second `isready`
/// delivers again.
#[test]
fn an_eval_file_reaches_the_searcher_at_the_isready_after_each_setoption() {
    let one = network_file("usi-conformance-once-1.nnue", &Raw::constant(1));
    let two = network_file("usi-conformance-once-2.nnue", &Raw::constant(2));
    let (_, recorded) = dialogue_capturing(
        format!("usi\nsetoption name EvalFile value {one}\nquit\n"),
        false,
    );
    assert_eq!(recorded.networks(), vec![], "sent before `isready`");

    let (lines, recorded) = dialogue_capturing(
        format!(
            "setoption name EvalFile value {one}\nisready\nisready\n\
             setoption name EvalFile value {one}\nisready\n\
             setoption name EvalFile value {two}\nisready\n\
             setoption name EvalFile value <empty>\nisready\n\
             setoption name EvalFile value {one}\nisready\n\
             setoption name EvalFile value\nisready\nquit\n"
        ),
        false,
    );
    assert_eq!(lines.iter().filter(|l| *l == "readyok").count(), 7);
    assert_eq!(
        recorded.networks(),
        vec![Some(1), Some(1), Some(2), None, Some(1), None]
    );
    assert!(!lines.iter().any(|l| l.contains("error")), "{lines:?}");
}

/// A file that cannot be read is reported on the wire, still answered with
/// `readyok`, and leaves the searcher's network as it was; the next `isready`
/// tries it again.
///
/// Sabotage: clear `eval_file_unsent` before loading and the bare `isready`
/// reports nothing.
#[test]
fn an_eval_file_that_cannot_be_read_is_reported_and_reaches_nobody() {
    let one = network_file("usi-conformance-unread-1.nnue", &Raw::constant(1));
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let junk = scratch.join("usi-conformance-unread-junk.nnue");
    std::fs::write(&junk, b"not a network").expect("the scratch directory is writable");
    let missing = scratch.join("usi-conformance-unread-missing.nnue");
    let _ = std::fs::remove_file(&missing);
    let (lines, recorded) = dialogue_capturing(
        format!(
            "setoption name EvalFile value {one}\nisready\n\
             setoption name EvalFile value {}\nisready\nisready\n\
             setoption name EvalFile value {}\nisready\nquit\n",
            missing.display(),
            junk.display()
        ),
        false,
    );
    assert_eq!(lines.iter().filter(|l| *l == "readyok").count(), 4);
    let reported = lines
        .iter()
        .filter(|l| l.starts_with("info string error: EvalFile "))
        .count();
    assert_eq!(reported, 3, "{lines:?}");
    assert_eq!(recorded.networks(), vec![Some(1)]);
}

/// An `EvalFile` sent in bytes that are not UTF-8 is reported at `isready`
/// and loads nothing, though a file has the name they decode to; that name
/// sent in UTF-8 loads.
///
/// Sabotage: skip `deliver_network`'s `eval_file_lossy` check, or never record
/// it, and nothing is reported; record it only for a lossy line and the UTF-8
/// `setoption` is refused as well.
#[test]
fn an_eval_file_that_did_not_arrive_as_utf8_reaches_nobody() {
    let decoded = network_file("usi-conformance-lossy-\u{FFFD}.nnue", &Raw::constant(1));
    let (head, tail) = decoded
        .split_once('\u{FFFD}')
        .expect("the name holds a replacement character");
    let mut script = format!("setoption name EvalFile value {head}").into_bytes();
    script.push(0xFF);
    script.extend_from_slice(
        format!("{tail}\nisready\nsetoption name EvalFile value {decoded}\nisready\nquit\n")
            .as_bytes(),
    );
    let (lines, recorded) = dialogue_capturing(script, false);
    assert_eq!(lines.iter().filter(|l| *l == "readyok").count(), 2);
    let reported = lines
        .iter()
        .filter(|l| l.starts_with("info string error: EvalFile "))
        .count();
    assert_eq!(reported, 1, "{lines:?}");
    assert_eq!(recorded.networks(), vec![Some(1)]);
}

/// A value the spin bounds reject changes nothing and reaches nobody. Without
/// this, `setoption name USI_Hash value 999999` would ask for a terabyte.
#[test]
fn a_rejected_usi_hash_value_never_reaches_the_searcher() {
    let (_, recorded) = dialogue_capturing(
        "setoption name USI_Hash value 999999\n\
         setoption name USI_Hash value lots\n\
         setoption name USI_Hash\n\
         quit\n",
        false,
    );
    assert!(recorded.hash_mb().is_empty(), "{:?}", recorded.hash_mb());
}

#[test]
fn unknown_commands_are_ignored_without_a_word_on_stdout() {
    let lines = dialogue("usi\nfrobnicate 1 2 3\nisready\nquit\n");
    let usiok = lines.iter().position(|l| l == "usiok").expect("usiok");
    let readyok = lines.iter().position(|l| l == "readyok").expect("readyok");
    assert_eq!(readyok, usiok + 1, "{lines:?}");
}

#[test]
fn blank_lines_and_irregular_whitespace_are_tolerated() {
    let lines =
        dialogue("\n   \n  usi  \n  position   startpos   moves  7g7f \n\ngo movetime 1\nquit\n");
    assert!(!lines.iter().any(|l| l.contains("error:")), "{lines:?}");
    assert_eq!(bestmoves(&lines).len(), 1);
    assert_legal_after("startpos moves 7g7f", bestmoves(&lines)[0]);
}

/// The classic Windows-GUI bug: a `\r` left on the end of every command.
#[test]
fn crlf_line_endings_work() {
    let lines = dialogue("usi\r\nisready\r\nposition startpos\r\ngo movetime 1\r\nquit\r\n");
    assert!(lines.contains(&"usiok".to_owned()), "{lines:?}");
    assert!(lines.contains(&"readyok".to_owned()), "{lines:?}");
    assert_eq!(bestmoves(&lines).len(), 1);
}

/// A command padded past the line bound is discarded rather than run, tail
/// included, and the line after it is read as usual. Each padded line ends in
/// `isready`, so its tail is the part that would run, and the eight differ in
/// length by a byte each: whatever the bound below the padding, at least one
/// of them leaves the whole word in its tail.
///
/// Sabotage, each in `usi::run` and each failing this with nine `readyok`:
/// passing `usize::MAX / 2` as the bound, and dropping the `skip_line` call.
#[test]
fn a_line_past_the_length_bound_is_discarded_not_run() {
    let mut script = String::new();
    for extra in 0..8 {
        script.push_str(&" ".repeat((1 << 20) + extra));
        script.push_str("isready\n");
    }
    script.push_str("isready\nquit\n");
    let lines = dialogue(&script);
    assert_eq!(
        lines.iter().filter(|l| *l == "readyok").count(),
        1,
        "{lines:?}"
    );
}

/// A `position` line longer than any game under floodgate's move limit needs
/// is accepted whole, which is what a lower line bound would break. The search
/// is handed the position the line describes, checked against one built
/// independently, rather than the one before it.
///
/// Sabotage: `MAX_LINE_BYTES` lowered to 2 KiB fails this, with the job
/// handed the initial position.
#[test]
fn a_position_line_longer_than_a_long_game_is_accepted() {
    const FLOODGATE_MAX_PLIES: usize = 512;
    // Kings stepping out and back, four plies a round, for twice the limit,
    // then a pawn, so that the line does not end where it started.
    let moves = "5i5h 5a5b 5h5i 5b5a ".repeat(2 * FLOODGATE_MAX_PLIES / 4);
    let args = format!("startpos moves {moves}7g7f");
    let (lines, recorded) =
        dialogue_capturing(format!("position {args}\ngo movetime 1\nquit\n"), false);
    assert!(!lines.iter().any(|l| l.contains("error:")), "{lines:?}");
    let expected = Game::from_usi_position(&args).expect("the fixture parses");
    assert_eq!(recorded.jobs()[0].2, expected.sfen());
}

// ------------------------------------------------------------ search progress

/// What goes on the wire has to be a well-formed `info` line, in the order USI
/// readers expect, with a principal variation the protocol layer could replay.
///
/// ⚠️ **No depth is available here, and it is a property of this harness.**
/// `drive` hands `usi::run` the whole script at once. Anything needing a search
/// of a stated size lives in `rinsai-search`'s own tests or over real pipes.
///
/// Same reason no *exact* `seldepth` can be asserted: the value is a race
/// between the search and `quit`. It is emphatically **not** 1 — this fixture's
/// depth-1 iteration goes deeper, because after `7g7f 3c3d` both bishop
/// diagonals are open. Assertable here: the token's presence, shape and slot.
#[test]
fn the_info_line_is_well_formed_and_its_pv_is_playable() {
    let args = "startpos moves 7g7f 3c3d";
    let lines = dialogue(&format!("position {args}\ngo depth 4\nquit\n"));
    let info = lines
        .iter()
        .rfind(|l| l.starts_with("info depth "))
        .unwrap_or_else(|| panic!("no info line: {lines:?}"));

    let mut tokens = info.split_whitespace();
    assert_eq!(tokens.next(), Some("info"));
    for name in ["depth", "seldepth", "time", "nodes", "nps", "hashfull"] {
        assert_eq!(tokens.next(), Some(name), "{info}");
        assert!(
            tokens.next().is_some_and(|v| v.parse::<u64>().is_ok()),
            "`{name}` has no number in {info}"
        );
    }
    assert_eq!(tokens.next(), Some("score"), "{info}");
    assert!(matches!(tokens.next(), Some("cp" | "mate")), "{info}");

    let pv = pv_of(info);
    assert!(!pv.is_empty(), "{info}");
    let mut game = Game::from_usi_position(args).expect("the fixture parses");
    for token in pv {
        game.push_usi_move(token)
            .unwrap_or_else(|e| panic!("the pv in `{info}` is not playable: {e}"));
    }
}

/// A GUI expects to see the engine thinking, not just the answer.
///
/// Restricted to a position the search actually searches, deliberately: the two
/// answers that skip the deepening loop — a checkmated root's `resign` and a
/// declarable root's `win` — report no `info` at all, because there was no
/// iteration to report.
#[test]
fn a_search_reports_progress_before_it_moves() {
    let lines = dialogue("position startpos\ngo depth 2\nquit\n");
    let first_info = lines
        .iter()
        .position(|l| l.starts_with("info depth "))
        .expect("an info line");
    let bestmove = lines
        .iter()
        .position(|l| l.starts_with("bestmove"))
        .expect("a bestmove");
    assert!(first_info < bestmove, "{lines:?}");
}

/// The history a repetition is counted over arrives on this wire and nowhere
/// else, so it is worth one dialogue that the whole route carries it: twelve
/// move tokens in, `position` replaying each one, and a 連続王手の千日手
/// verdict out.
///
/// **The one search property this harness can assert**, and only because
/// the verdict is decided where a root child is dispatched rather than inside
/// the interior node — every dialogue here is answered from the depth-1
/// iteration, whose root children are all quiescence nodes. The score is a
/// value no material balance reaches, and the side reporting it is a rook
/// down; `rinsai-search`'s own tests carry the fixture's geometry.
#[test]
fn a_repetition_in_the_position_command_reaches_the_search() {
    let lines = dialogue(
        "position sfen 4k4/9/9/9/4R4/9/9/9/K8 w - 1 moves \
         5a4a 5e4e 4a5a 4e5e 5a4a 5e4e 4a5a 4e5e 5a4a 5e4e 4a5a 4e5e\n\
         go depth 1\nquit\n",
    );
    let info = lines
        .iter()
        .rfind(|l| l.starts_with("info depth "))
        .unwrap_or_else(|| panic!("no info line: {lines:?}"));
    // Against the constant, not a literal: a contempt or band change moves the
    // number, and a literal would fail here with "no info line" instead of
    // pointing at what moved.
    let want = format!(" score cp {} ", Score::REPETITION.get());
    assert!(info.contains(&want), "{info}");
    assert_eq!(bestmoves(&lines).len(), 1, "{lines:?}");
}

/// The converse, and the reason the test above is scoped: with no legal move
/// there is nothing to report, and inventing an `info depth 1` for it would be
/// the engine claiming to have searched.
#[test]
fn a_checkmated_root_answers_without_pretending_to_search() {
    let lines = dialogue("position sfen 4k4/4G4/4G4/9/9/9/9/9/4K4 w - 1\ngo depth 4\nquit\n");
    assert_eq!(bestmoves(&lines), vec!["bestmove resign"]);
    assert!(
        !lines.iter().any(|l| l.starts_with("info depth ")),
        "{lines:?}"
    );
}

/// The invariant, checked over every dialogue in this file at once: one
/// `bestmove` per accepted `go`, and no other source of one.
#[test]
fn one_bestmove_per_go() {
    for script in [
        "position startpos\ngo movetime 1\nquit\n",
        "position startpos\ngo movetime 1\ngo movetime 1\ngo movetime 1\nquit\n",
        "usi\nisready\nstop\nponderhit\ngo mate 100\nquit\n",
        "position startpos\ngo depth 1\ngameover draw\ngo depth 1\nquit\n",
    ] {
        let lines = dialogue(script);
        let gos = script
            .lines()
            .filter(|l| l.starts_with("go ") && !l.starts_with("go mate"))
            .count();
        assert_eq!(bestmoves(&lines).len(), gos, "script: {script:?}");
    }
}
