//! The USI protocol loop.
//!
//! # The one invariant
//!
//! **Every accepted `go` produces exactly one `bestmove`, and nothing else ever
//! produces one — including when the search panics.** Structural rather than
//! disciplined: a `go` allocates exactly one job, the worker's loop body emits
//! on every path because [`Searcher::search`] *returns* an answer instead of
//! printing one and a panic is caught and answered, and [`Output::bestmove`]
//! has exactly two callers, both here — the worker's emit closure built in
//! [`run`], and `Engine::go`'s fallback for when the worker is gone.
//!
//! To audit it, grep `crates/*/src` for the **string literal**, opening
//! double-quote included; it must occur in `output.rs` and nowhere else.
//! Grepping the bare word matches this sentence and proves nothing.
//!
//! # Error policy, stated once
//!
//! Bad input never changes engine state and never stops the loop, and is always
//! reported on stderr, where it cannot desync the protocol. It is *additionally*
//! reported as `info string error: …` only when the GUI's model of the engine
//! would otherwise be wrong. Unknown commands are ignored silently, as the
//! specification requires.

// Never panic on input. ⚠️ These are `restriction` lints, so `-D warnings`
// alone does not enable them; this attribute is what makes the rule
// compiler-checked rather than reviewed.
#![deny(clippy::unwrap_used, clippy::expect_used)]
// Tests may assert loudly; the rule above is about input handling.
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

mod command;
mod options;

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rinsai_search::{BestMove, Game, SearchDriver, SearchJob, SearchSignals, Searcher};

use crate::eval_file;
use crate::line::{self, LineRead};
use crate::output::Output;
use command::{GuiCommand, parse_line};
pub(crate) use options::spin_bounds;
use options::{OPTIONS, Options, Slot};

/// Runs the protocol until `quit` or end of input.
///
/// Generic over its streams so the conformance tests can drive it over
/// in-memory pipes. It returns only after the search thread has been joined, so
/// every byte has been written and flushed by then — which is what lets those
/// tests assert on a complete transcript without sleeping.
pub fn run<R, W, S>(input: R, output: W, searcher: S)
where
    R: BufRead,
    W: Write + Send + 'static,
    S: Searcher + 'static,
{
    let out = Output::new(output);
    let sink = Arc::new(out.clone());
    let emitter = out.clone();

    // The protocol thread cannot see the worker finish, so the worker tells it:
    // up before a job is submitted, down as its answer is sent. A plain
    // `searching` flag cleared only by `stop` leaves the engine convinced a
    // finished search is still running.
    //
    // ⚠️ The counter drops **before** the line is written, and the order
    // matters. The other way round leaves a window where the `bestmove` is on
    // the wire while the engine still believes it is searching, so a GUI doing
    // exactly the right thing gets accused of a protocol violation. This way
    // the window holds the opposite state, where a `go` queues behind this job
    // and a `stop` is ignored — both correct for a finished search.
    let outstanding = Arc::new(AtomicUsize::new(0));
    let finished = Arc::clone(&outstanding);
    let driver = SearchDriver::spawn(searcher, sink, move |_, best| {
        finished.fetch_sub(1, Ordering::AcqRel);
        emitter.bestmove(best);
    });

    let mut engine = Engine {
        out,
        driver,
        game: Game::from_startpos(),
        options: Options::default(),
        eval_file_unsent: false,
        eval_file_lossy: false,
        outstanding,
        pondering: false,
        next_id: 0,
        current: None,
    };

    // ⚠️ Read bytes, not `String`. `BufRead::lines` yields `Err(InvalidData)`
    // for any line that is not valid UTF-8, indistinguishable from a real I/O
    // error — so one stray byte ends the engine silently, exit status 0,
    // nothing in the log.
    let mut input = input;
    let mut buf = Vec::new();
    loop {
        let (line, lossy) = match line::read_line(&mut input, &mut buf, line::MAX_LINE_BYTES) {
            Ok(LineRead::Eof) => break,
            Ok(LineRead::TooLong) => {
                warn(&format!(
                    "stdin: a line longer than {} bytes was discarded",
                    line::MAX_LINE_BYTES
                ));
                if let Err(e) = line::skip_line(&mut input) {
                    warn(&format!("stdin: {e}"));
                    break;
                }
                continue;
            }
            Ok(LineRead::Line { text, lossy }) => {
                if lossy {
                    warn("stdin: a line was not valid UTF-8 and was read with replacements");
                }
                (text, lossy)
            }
            Err(e) => {
                warn(&format!("stdin: {e}"));
                break;
            }
        };
        let Some(command) = parse_line(&line) else {
            continue;
        };
        if engine.handle(command, lossy) == Flow::Quit {
            break;
        }
    }

    // End of input is `quit`: GUIs and harnesses do simply close the pipe.
    engine.shutdown();
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Continue,
    Quit,
}

struct Engine<W: Write + Send + 'static> {
    out: Output<W>,
    driver: SearchDriver,
    /// The protocol thread's own game. A running search holds a separate copy,
    /// so a `position` arriving mid-search cannot disturb it — which is why
    /// there is no lock on the board anywhere in this program.
    game: Game,
    options: Options,
    /// Whether a `setoption name EvalFile` has come since the worker was last
    /// sent the network it names.
    eval_file_unsent: bool,
    /// Whether that `setoption` arrived with bytes that were not UTF-8.
    eval_file_lossy: bool,
    /// Searches submitted but not yet answered. Raised here, lowered by the
    /// worker — the only thing that tells the protocol thread a search ended on
    /// its own rather than by `stop`.
    outstanding: Arc<AtomicUsize>,
    /// Whether the outstanding search was asked for with `ponder`.
    pondering: bool,
    next_id: u64,
    /// The signals of the search currently running. A *fresh* set is made per
    /// `go`, which is what stops a late `stop` from aborting the next search.
    current: Option<Arc<SearchSignals>>,
}

impl<W: Write + Send + 'static> Engine<W> {
    /// `lossy` is whether the line `command` came from was not UTF-8.
    fn handle(&mut self, command: GuiCommand, lossy: bool) -> Flow {
        match command {
            GuiCommand::Usi => self.greet(),
            GuiCommand::IsReady => self.ready(),
            GuiCommand::SetOption { name, value } => {
                self.set_option(&name, value.as_deref(), lossy);
            }
            GuiCommand::UsiNewGame => {
                if !self.driver.new_game() {
                    warn("the search thread is gone; `usinewgame` was not delivered");
                }
            }
            GuiCommand::Position(args) => self.set_position(&args),
            GuiCommand::Go(limits) => self.go(limits),
            GuiCommand::GoMate => {
                // Mate solving is `tsumeshogi-solver`'s territory.
                // `notimplemented` is the specification's own token for
                // exactly this, and it is not a `bestmove`.
                self.out.line("checkmate notimplemented");
            }
            GuiCommand::Stop => self.stop(),
            GuiCommand::PonderHit => self.ponderhit(),
            GuiCommand::GameOver => self.game_over(),
            GuiCommand::Quit => return Flow::Quit,
            GuiCommand::Unknown(line) => warn(&format!("unknown command: {line}")),
        }
        Flow::Continue
    }

    fn greet(&self) {
        self.out
            .line(&format!("id name rinsai {}", env!("CARGO_PKG_VERSION")));
        self.out.line("id author sugyan");
        for spec in OPTIONS {
            self.out.line(&spec.to_string());
        }
        self.out.line("usiok");
    }

    fn ready(&mut self) {
        // The specification lets an engine take arbitrarily long here, which is
        // where reading a network file belongs.
        self.deliver_network();
        for (name, planned) in self.options.unhonoured_changes() {
            self.out.info_string(&format!(
                "warning: option {name} is accepted but not yet used (planned: {planned})"
            ));
        }
        self.out.line("readyok");
    }

    /// Sends the worker the network `EvalFile` names, at the first `isready`
    /// after each `setoption` of it. A file that cannot be read is reported,
    /// leaves the evaluation as it was, and is tried again at the next
    /// `isready`.
    fn deliver_network(&mut self) {
        if !self.eval_file_unsent {
            return;
        }
        let wanted = self.options.eval_file();
        let network = if wanted.is_empty() {
            None
        } else {
            let loaded = if self.eval_file_lossy {
                Err("the path did not arrive as UTF-8".to_owned())
            } else {
                eval_file::load(Path::new(wanted)).map_err(|e| e.to_string())
            };
            match loaded {
                Ok(network) => Some(Arc::new(network)),
                Err(reason) => {
                    let message = format!("error: EvalFile {wanted}: {reason}");
                    warn(&message);
                    // The GUI believes the network it named is in use.
                    self.out.info_string(&message);
                    return;
                }
            }
        };
        if !self.driver.set_network(network) {
            warn("the search thread is gone; `EvalFile` was not delivered");
        }
        self.eval_file_unsent = false;
    }

    /// `lossy` is whether the line was not UTF-8.
    fn set_option(&mut self, name: &str, value: Option<&str>, lossy: bool) {
        match self.options.set(name, value) {
            // Queued behind whatever the worker is doing, never waited on —
            // `SearchDriver::set_hash` carries why.
            Ok(Slot::HashMb) => {
                if !self.driver.set_hash(self.options.hash_mb()) {
                    warn("the search thread is gone; `USI_Hash` was not delivered");
                }
            }
            Ok(Slot::DeliveryMarginMs) => {
                if !self.driver.set_margin(self.options.delivery_margin()) {
                    warn("the search thread is gone; `DeliveryMargin` was not delivered");
                }
            }
            Ok(Slot::Ponder) => {}
            // Read at `isready`.
            Ok(Slot::EvalFile) => {
                self.eval_file_unsent = true;
                self.eval_file_lossy = lossy;
            }
            // Not state-affecting from the GUI's point of view, so stderr only.
            Err(e) => warn(&format!("setoption: {e}")),
        }
    }

    fn set_position(&mut self, args: &str) {
        match Game::from_usi_position(args) {
            // ⚠️ Assigned only on complete success: a half-applied position
            // leaves the engine on a board neither side believes in, playing a
            // legal-but-nonsense move that reads as a search bug.
            Ok(game) => self.game = game,
            Err(e) => {
                let message = format!("error: position rejected: {e}");
                warn(&message);
                // The one case that *is* state-affecting: if the GUI thinks the
                // engine moved on and it did not, the game silently diverges.
                self.out.info_string(&message);
            }
        }
        if self.searching() {
            warn("`position` arrived while a search was running");
        }
    }

    /// Whether a search has been submitted and not yet answered.
    fn searching(&self) -> bool {
        self.outstanding.load(Ordering::Acquire) > 0
    }

    fn go(&mut self, limits: rinsai_search::Limits) {
        if self.searching() {
            // A protocol violation. Answer it rather than dropping it: the
            // worker is a single FIFO, so both searches answer, in order.
            let message = "warning: `go` received while a search was running";
            warn(message);
            self.out.info_string(message);
            self.stop();
        }
        let signals = Arc::new(SearchSignals::new());
        self.current = Some(Arc::clone(&signals));
        self.pondering = limits.ponder;
        self.next_id += 1;
        // Raised *before* the submit, so the worker can never lower it first.
        self.outstanding.fetch_add(1, Ordering::AcqRel);
        let queued = self.driver.submit(SearchJob {
            id: self.next_id,
            game: self.game.clone(),
            limits,
            signals,
        });
        if !queued {
            // The worker is gone and we owe exactly one answer, so undo the
            // bookkeeping and answer here. Without it the counter stays above
            // zero for the rest of the session and the engine looks busy
            // forever, losing on time in silence.
            self.outstanding.fetch_sub(1, Ordering::AcqRel);
            self.current = None;
            self.pondering = false;
            let message = "error: the search thread is gone; answering `resign`";
            warn(message);
            self.out.info_string(message);
            self.out.bestmove(BestMove::Resign);
        }
    }

    fn stop(&mut self) {
        // Note the counter is *not* lowered here: a stopped search is still
        // running until it answers, and it is its answer that lowers it.
        match self.current.take().filter(|_| self.searching()) {
            Some(signals) => {
                signals.stop();
                self.pondering = false;
            }
            // Silently, and deliberately: a `bestmove` nobody asked for
            // desynchronises the GUI, which is worse than a lost `stop`.
            None => warn("`stop` with no search running"),
        }
    }

    fn ponderhit(&mut self) {
        match (self.pondering && self.searching(), self.current.as_ref()) {
            (true, Some(signals)) => {
                signals.ponderhit();
                self.pondering = false;
            }
            _ => warn("`ponderhit` with no ponder search running"),
        }
    }

    fn game_over(&mut self) {
        if self.searching() {
            // The worker still emits that search's `bestmove`; every GUI
            // discards it. An unconditional "one bestmove per go" is worth more
            // than a tidy transcript.
            self.stop();
        }
        self.game = Game::from_startpos();
    }

    fn shutdown(&mut self) {
        if let Some(signals) = self.current.take() {
            signals.stop();
        }
        self.driver.shutdown();
    }
}

/// Everything diagnostic goes to stderr, where a GUI's log will capture it and
/// where it cannot corrupt the protocol.
fn warn(message: &str) {
    eprintln!("rinsai: {message}");
}
