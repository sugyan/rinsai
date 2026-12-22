//! One USI engine process, driven from the GUI side of the protocol.
//!
//! ⚠️ **Every wait for a `bestmove` is bounded, and the bound means one of two
//! opposite things** — [`GoSpec`] says which. Under a node budget it is a hang
//! detector: it cannot change a move, only turn a wedged engine into a
//! recorded loss. Under a clock it is the mover's own allowance, so reaching
//! it *is* the game's result.
//!
//! [`UsiEngine`]'s `Drop` quits, waits briefly, then kills and reaps the
//! process it spawned — and it runs on unwinding panics, which the workspace
//! keeps enabled. ⚠️ **That process and nothing it started**: a launcher
//! script that does not `exec` leaves the real engine behind. If the harness
//! itself dies uncleanly, the child's stdin closes and a USI engine exits on
//! EOF. Two engines exist per game and are
//! dropped before the next one starts, so what bounds the total is the
//! caller's worker count.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write as _};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use shogi_core::Color;

use crate::seat::network_path;

/// `usi` → `usiok` — instant for every engine in the roster; a hang detector.
pub const USIOK_TIMEOUT: Duration = Duration::from_secs(10);
/// `isready` → `readyok` — generous because engines that load evaluation
/// files are slow exactly here.
pub const READYOK_TIMEOUT: Duration = Duration::from_secs(60);
/// Lines of stderr kept per engine for the post-mortem of an abnormal end.
const STDERR_TAIL_LINES: usize = 200;
/// How long [`UsiEngine::stderr_tail`] waits for a dying engine to finish
/// writing before it reads. Its caller is `runner`'s post-mortem of an
/// abnormal ending.
const STDERR_SETTLE_STEP: Duration = Duration::from_millis(20);
const STDERR_SETTLE_POLLS: usize = 25;

/// The clock as one move sees it: what each side has left of its main time,
/// and the byoyomi period that is granted afresh every move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockSpec {
    pub mover: Color,
    pub btime: Duration,
    pub wtime: Duration,
    pub byoyomi: Duration,
}

impl ClockSpec {
    /// Everything the mover may spend on this move: its own remaining main
    /// time plus one byoyomi period.
    ///
    /// ⚠️ The mover's time, not Black's. Reading the wrong side is silent —
    /// both sides start equal, so a swap only shows up plies later, as a game
    /// that diverges rather than as anything that looks like a fault.
    #[must_use]
    pub fn allowance(&self) -> Duration {
        let main = match self.mover {
            Color::Black => self.btime,
            Color::White => self.wtime,
        };
        main.saturating_add(self.byoyomi)
    }
}

/// What one `go` asks for, and therefore how long the answer may take.
///
/// ⚠️ The arms bound the wait for one of two opposite reasons, and the
/// difference is what a caller must get right: under [`Self::Nodes`] and
/// [`Self::Depth`] reaching the bound says the engine is wedged, under
/// [`Self::Clock`] it says the mover lost on time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoSpec {
    Nodes {
        nodes: u64,
        hang_timeout: Duration,
    },
    Clock(ClockSpec),
    /// A fixed depth, bounded by a hang detector like [`Self::Nodes`]. Its
    /// caller is `instructions`, whose setup run is a depth-1 search.
    Depth {
        depth: u32,
        hang_timeout: Duration,
    },
}

impl GoSpec {
    /// The tokens after `go`.
    fn args(&self) -> String {
        match self {
            Self::Nodes { nodes, .. } => format!("nodes {nodes}"),
            Self::Depth { depth, .. } => format!("depth {depth}"),
            // `byoyomi 0` is sent rather than omitted: it is a time control
            // with no byoyomi, which is not the same statement as a `go` that
            // forgot to mention one.
            Self::Clock(clock) => format!(
                "btime {} wtime {} byoyomi {}",
                clock.btime.as_millis(),
                clock.wtime.as_millis(),
                clock.byoyomi.as_millis()
            ),
        }
    }

    /// How long to wait for the `bestmove`.
    #[must_use]
    pub fn wait(&self) -> Duration {
        match self {
            Self::Nodes { hang_timeout, .. } | Self::Depth { hang_timeout, .. } => *hang_timeout,
            Self::Clock(clock) => clock.allowance(),
        }
    }
}

/// One asked-for move: what the engine said, and how long it took.
#[derive(Debug)]
pub struct TimedAnswer {
    pub answer: Result<BestmoveAnswer, EngineError>,
    /// How long the answer took to arrive, measured to the instant the
    /// `bestmove` line came off the channel. A wait that ended without one
    /// reports the whole bound it was given.
    ///
    /// ⚠️ Never exceeds that bound, which is what lets a caller cut the wait
    /// and judge the clock on the same number.
    pub elapsed: Duration,
}

/// What a `bestmove` line said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BestmoveAnswer {
    /// A move token, exactly as the engine spelled it.
    Move(String),
    Resign,
    /// 入玉宣言 (`bestmove win`).
    Win,
}

#[derive(Debug)]
pub enum EngineError {
    Spawn(std::io::Error),
    /// The engine said nothing matching before the deadline.
    Timeout {
        waiting_for: &'static str,
    },
    /// The engine's stdout closed while waiting.
    Died {
        waiting_for: &'static str,
    },
    /// The engine said something the protocol has no reading for.
    Protocol(String),
    /// An `info string error: …` line before `readyok`.
    Reported(String),
    /// An option the engine does not declare, set to a network or named as one
    /// it declares but for case.
    Undeclared(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn(e) => write!(f, "spawn: {e}"),
            Self::Timeout { waiting_for } => write!(f, "timed out waiting for {waiting_for}"),
            Self::Died { waiting_for } => {
                write!(f, "engine exited while waiting for {waiting_for}")
            }
            Self::Protocol(line) => write!(f, "unreadable protocol line: {line}"),
            Self::Reported(line) => write!(f, "reported before readyok: {line}"),
            Self::Undeclared(option) => {
                write!(
                    f,
                    "option `{option}` is not declared, and names a network or differs from a \
                     declared one only in case"
                )
            }
        }
    }
}

pub struct UsiEngine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    /// Finishes on the stderr pipe's EOF, which [`Self::quit_and_wait`] waits
    /// for.
    stderr_reader: JoinHandle<()>,
    /// For log lines, e.g. `rinsai-dev as black`.
    pub label: String,
}

impl std::fmt::Debug for UsiEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UsiEngine")
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl UsiEngine {
    /// Spawn and handshake: `usi`/`usiok`, every configured option in the
    /// given order, `isready`/`readyok`, `usinewgame`. An option name the
    /// engine did not declare is a stderr warning.
    ///
    /// ⚠️ An `info string error:` line before `readyok` fails the launch, and
    /// so does an undeclared option that names a network or differs from a
    /// declared one only in case: an engine that did not take what an option
    /// gave it plays on without it.
    pub fn launch(
        label: &str,
        path: &Path,
        args: &[String],
        options: &[(String, String)],
    ) -> Result<Self, EngineError> {
        let mut child = Command::new(path)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(EngineError::Spawn)?;

        let stdin = child.stdin.take().expect("stdin was piped");
        let stdout = child.stdout.take().expect("stdout was piped");
        let stderr = child.stderr.take().expect("stderr was piped");

        let (line_tx, lines) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if line_tx.send(line).is_err() {
                    break;
                }
            }
        });

        let stderr_tail = Arc::new(Mutex::new(VecDeque::new()));
        let tail = Arc::clone(&stderr_tail);
        let stderr_reader = std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else { break };
                let mut tail = tail.lock().expect("no panics hold this lock");
                if tail.len() == STDERR_TAIL_LINES {
                    tail.pop_front();
                }
                tail.push_back(line);
            }
        });

        let mut engine = Self {
            child,
            stdin,
            lines,
            stderr_tail,
            stderr_reader,
            label: label.to_owned(),
        };

        engine.send("usi")?;
        let mut declared = Vec::new();
        let deadline = Instant::now() + USIOK_TIMEOUT;
        loop {
            let line = wait_line(&engine.lines, deadline, "usiok")?;
            if let Some(name) = option_name(&line) {
                declared.push(name);
            }
            if line.split_whitespace().next() == Some("usiok") {
                break;
            }
        }
        for (key, value) in options {
            if !declared.iter().any(|d| d == key) {
                if declared.iter().any(|d| d.eq_ignore_ascii_case(key))
                    || network_path(value).is_some()
                {
                    return Err(EngineError::Undeclared(key.clone()));
                }
                eprintln!(
                    "{label}: option `{key}` is not among the engine's declared options \
                     ({declared:?}) — sent anyway"
                );
            }
            engine.send(&format!("setoption name {key} value {value}"))?;
        }
        engine.send("isready")?;
        let deadline = Instant::now() + READYOK_TIMEOUT;
        loop {
            let line = wait_line(&engine.lines, deadline, "readyok")?;
            if line
                .split_whitespace()
                .take(3)
                .eq(["info", "string", "error:"])
            {
                return Err(EngineError::Reported(line));
            }
            if line.split_whitespace().next() == Some("readyok") {
                break;
            }
        }
        engine.send("usinewgame")?;
        Ok(engine)
    }

    /// One move: `position …`, the `go` [`spec`](GoSpec) describes, and the
    /// `bestmove` line, with everything else (`info` chatter included)
    /// ignored. The elapsed time is always reported, answer or error.
    ///
    /// ⚠️ Anything the engine left unread is discarded before the `go` is
    /// sent. Without that, an engine emitting a second `bestmove` for one
    /// `go` would have it returned as the answer to a position never asked
    /// about, and every later move would be one behind — which reads as an
    /// illegal move from a healthy engine.
    ///
    /// ⚠️ A wait that ends without an answer leaves the engine **still
    /// searching**, so `stop` is sent before returning. The late `bestmove` is
    /// not waited for; the reader thread drains it, so the engine cannot block
    /// on a full pipe, and the caller is free to end the game.
    pub fn go(&mut self, position_args: &str, spec: GoSpec) -> TimedAnswer {
        // The deadline's origin. Everything between here and the `go` write —
        // the drain, both writes — is the harness's own work, and the answer
        // is timestamped when it arrives rather than now plus however long the
        // rest of this function takes, so none of it is charged to the mover.
        let started = Instant::now();
        while self.lines.try_recv().is_ok() {}
        let received = self
            .send(&format!("position {position_args}"))
            .and_then(|()| self.send(&format!("go {}", spec.args())))
            .and_then(|()| wait_for(&self.lines, started + spec.wait(), "bestmove"));
        // An answer costs what it took to arrive; a wait that ended without
        // one costs the whole bound, which is what the caller's clock ran out
        // of.
        let elapsed = match &received {
            Ok((_, arrived)) => arrived.saturating_duration_since(started),
            Err(_) => spec.wait(),
        };
        let answer = received.and_then(|(line, _)| parse_bestmove(&line));
        if matches!(answer, Err(EngineError::Timeout { .. })) {
            self.stop();
        }
        TimedAnswer { answer, elapsed }
    }

    /// Best-effort `stop`, for an engine left searching by a wait that ended.
    fn stop(&mut self) {
        let _ = writeln!(self.stdin, "stop");
        let _ = self.stdin.flush();
    }

    /// Best-effort `gameover`; a dead engine is already the recorded story.
    pub fn gameover(&mut self, result: &str) {
        let _ = writeln!(self.stdin, "gameover {result}");
        let _ = self.stdin.flush();
    }

    /// What the reader thread has already buffered, with no settle window.
    ///
    /// For an engine that is still running: the tail is drained line by line
    /// as it arrives, so there is nothing to wait for, and waiting would mean
    /// polling the full window for a death that is not coming.
    pub fn stderr_so_far(&self) -> Vec<String> {
        self.stderr_tail
            .lock()
            .expect("no panics hold this lock")
            .iter()
            .cloned()
            .collect()
    }

    /// The last lines the engine wrote to stderr.
    ///
    /// Takes `&mut self` because it first gives a dying engine a moment to
    /// finish writing: `Died` is raised the instant *stdout* closes, and the
    /// stderr reader is a separate thread on a separate pipe, so reading the
    /// tail straight away most often returns nothing — in exactly the case
    /// the tail exists for, an engine that panicked and printed why.
    ///
    /// ⚠️ The settle window is paid **in full** against an engine that is
    /// still running, since the poll it shortens is a poll for the child's
    /// death. Call it for an ending the engine failed at, never for one it
    /// merely lost.
    pub fn stderr_tail(&mut self) -> Vec<String> {
        for _ in 0..STDERR_SETTLE_POLLS {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => std::thread::sleep(STDERR_SETTLE_STEP),
                Err(_) => break,
            }
        }
        // The child is gone, so its stderr pipe is closed; give the reader
        // thread the last scheduling slot it needs to drain what is buffered.
        std::thread::sleep(STDERR_SETTLE_STEP);
        self.stderr_tail
            .lock()
            .expect("no panics hold this lock")
            .iter()
            .cloned()
            .collect()
    }

    /// `quit`, then the stderr tail [`Self::stderr_tail`] would give, once the
    /// process has closed the pipe — which a process does at its exit unless
    /// it handed the pipe on to a child.
    ///
    /// For what a process prints *as* it exits — callgrind's summary, read by
    /// `instructions` — which [`Drop`]'s short wait would kill it before.
    /// A pipe still open after `bound` is [`EngineError::Timeout`].
    pub fn quit_and_wait(&mut self, bound: Duration) -> Result<Vec<String>, EngineError> {
        let deadline = Instant::now() + bound;
        self.send("quit")?;
        while !self.stderr_reader.is_finished() {
            if Instant::now() >= deadline {
                return Err(EngineError::Timeout {
                    waiting_for: "the end of stderr",
                });
            }
            std::thread::sleep(STDERR_SETTLE_STEP);
        }
        Ok(self.stderr_so_far())
    }

    fn send(&mut self, line: &str) -> Result<(), EngineError> {
        writeln!(self.stdin, "{line}")
            .and_then(|()| self.stdin.flush())
            .map_err(|_| EngineError::Died {
                waiting_for: "a writable stdin",
            })
    }
}

impl Drop for UsiEngine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        for _ in 0..20 {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The next line whose first token is `prefix`, discarding everything else,
/// with the instant it was taken off the channel.
///
/// ⚠️ That instant is the one a caller must charge a clock against. Anything
/// measured after this returns — parsing, and the caller's own bookkeeping —
/// is the harness's time, and charging it can push an answer that arrived
/// inside its budget past the deadline this function honoured.
fn wait_for(
    lines: &Receiver<String>,
    deadline: Instant,
    prefix: &'static str,
) -> Result<(String, Instant), EngineError> {
    loop {
        let line = wait_line(lines, deadline, prefix)?;
        let arrived = Instant::now();
        if line.split_whitespace().next() == Some(prefix) {
            return Ok((line, arrived));
        }
    }
}

/// The next line, whatever it is.
fn wait_line(
    lines: &Receiver<String>,
    deadline: Instant,
    waiting_for: &'static str,
) -> Result<String, EngineError> {
    let now = Instant::now();
    let budget = deadline.saturating_duration_since(now);
    if budget.is_zero() {
        return Err(EngineError::Timeout { waiting_for });
    }
    match lines.recv_timeout(budget) {
        Ok(line) => Ok(line),
        Err(RecvTimeoutError::Timeout) => Err(EngineError::Timeout { waiting_for }),
        Err(RecvTimeoutError::Disconnected) => Err(EngineError::Died { waiting_for }),
    }
}

/// The declared name in an `option name <N> type …` line.
///
/// ⚠️ The name runs to the `type` token, not to the first space: USI option
/// names may contain spaces (`Move Overhead`, `Skill Level`). Taking one
/// token instead would make the declared-options check warn on every launch
/// for such an engine, which retires the check as a signal.
fn option_name(line: &str) -> Option<String> {
    let mut tokens = line.split_whitespace();
    if tokens.next() != Some("option") || tokens.next() != Some("name") {
        return None;
    }
    let name: Vec<&str> = tokens.take_while(|t| *t != "type").collect();
    (!name.is_empty()).then(|| name.join(" "))
}

fn parse_bestmove(line: &str) -> Result<BestmoveAnswer, EngineError> {
    let mut tokens = line.split_whitespace();
    if tokens.next() != Some("bestmove") {
        return Err(EngineError::Protocol(line.to_owned()));
    }
    match tokens.next() {
        Some("resign") => Ok(BestmoveAnswer::Resign),
        Some("win") => Ok(BestmoveAnswer::Win),
        Some(token) => Ok(BestmoveAnswer::Move(token.to_owned())),
        None => Err(EngineError::Protocol(line.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    fn deadline_in(ms: u64) -> Instant {
        Instant::now() + Duration::from_millis(ms)
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn clock(mover: Color) -> ClockSpec {
        ClockSpec {
            mover,
            btime: ms(9_700),
            wtime: ms(10_000),
            byoyomi: ms(1_000),
        }
    }

    /// The allowance is the *mover's* main time plus the byoyomi. Both sides
    /// start on the same clock, so reading the wrong one is invisible until
    /// the two have diverged — which is plies after the defect.
    ///
    /// Sabotage: swapping the `Color::Black`/`Color::White` arms in
    /// `ClockSpec::allowance` failed this test and two others —
    /// `a_clock_waits_the_allowance_and_a_node_budget_waits_the_hang_timeout`,
    /// which reads the same function, and referee's
    /// `the_byoyomi_costs_no_main_time_and_only_the_excess_costs_any`, which
    /// asks the allowance what a run of charges left.
    #[test]
    fn the_allowance_is_the_movers_own_time_plus_the_byoyomi() {
        assert_eq!(clock(Color::Black).allowance(), ms(10_700));
        assert_eq!(clock(Color::White).allowance(), ms(11_000));
    }

    /// The `go` line is the only channel carrying the clock to the engine,
    /// and a token an engine does not recognise is skipped in silence — so a
    /// swap or a misspelling here searches unbudgeted rather than failing.
    ///
    /// Sabotage: swap `clock.btime`/`clock.wtime` in `GoSpec::args` and this
    /// fails on the clock assertion.
    #[test]
    fn the_go_line_is_a_node_count_or_the_whole_clock() {
        assert_eq!(
            GoSpec::Nodes {
                nodes: 12_000,
                hang_timeout: ms(30_000)
            }
            .args(),
            "nodes 12000"
        );
        assert_eq!(
            GoSpec::Clock(clock(Color::Black)).args(),
            "btime 9700 wtime 10000 byoyomi 1000"
        );
        // `byoyomi 0` is a time control without a byoyomi, and saying so is
        // not the same as saying nothing.
        assert_eq!(
            GoSpec::Clock(ClockSpec {
                byoyomi: Duration::ZERO,
                ..clock(Color::Black)
            })
            .args(),
            "btime 9700 wtime 10000 byoyomi 0"
        );
    }

    /// The hang timeout bounds a node budget and the allowance bounds a
    /// clock. Not the smaller of the two: a main time longer than the hang
    /// timeout would then end a healthy long think as a wedged engine, which
    /// is the confusion the two bounds exist to keep apart.
    #[test]
    fn a_clock_waits_the_allowance_and_a_node_budget_waits_the_hang_timeout() {
        assert_eq!(
            GoSpec::Nodes {
                nodes: 1,
                hang_timeout: ms(30_000)
            }
            .wait(),
            ms(30_000)
        );
        assert_eq!(GoSpec::Clock(clock(Color::Black)).wait(), ms(10_700));
        // Far past any hang timeout, and still the wait.
        assert_eq!(
            GoSpec::Clock(ClockSpec {
                btime: ms(600_000),
                ..clock(Color::Black)
            })
            .wait(),
            ms(601_000)
        );
    }

    #[test]
    fn a_bestmove_line_with_a_ponder_tail_yields_only_the_move() {
        assert_eq!(
            parse_bestmove("bestmove 7g7f ponder 3c3d").expect("readable"),
            BestmoveAnswer::Move("7g7f".to_owned())
        );
        assert_eq!(
            parse_bestmove("bestmove resign").expect("readable"),
            BestmoveAnswer::Resign
        );
        assert_eq!(
            parse_bestmove("bestmove win").expect("readable"),
            BestmoveAnswer::Win
        );
        assert!(matches!(
            parse_bestmove("bestmove"),
            Err(EngineError::Protocol(_))
        ));
        assert!(matches!(
            parse_bestmove("info string chatty"),
            Err(EngineError::Protocol(_))
        ));
    }

    #[test]
    fn waiting_skips_chatter_and_returns_the_matching_line() {
        let (tx, rx) = channel();
        tx.send("info depth 1 score cp 0".to_owned()).expect("open");
        tx.send("bestmove 7g7f".to_owned()).expect("open");
        let (line, _) = wait_for(&rx, deadline_in(1_000), "bestmove").expect("delivered");
        assert_eq!(line, "bestmove 7g7f");
    }

    /// `bestmoveX` must not satisfy a wait for `bestmove` — the match is on
    /// the whole first token, not a prefix of the line.
    #[test]
    fn a_token_prefix_is_not_a_match() {
        let (tx, rx) = channel();
        tx.send("bestmoveish nonsense".to_owned()).expect("open");
        tx.send("bestmove resign".to_owned()).expect("open");
        let (line, _) = wait_for(&rx, deadline_in(1_000), "bestmove").expect("delivered");
        assert_eq!(line, "bestmove resign");
    }

    #[test]
    fn a_silent_stream_times_out_and_a_closed_one_reports_death() {
        let (tx, rx) = channel::<String>();
        assert!(matches!(
            wait_for(&rx, deadline_in(30), "usiok"),
            Err(EngineError::Timeout {
                waiting_for: "usiok"
            })
        ));
        drop(tx);
        assert!(matches!(
            wait_for(&rx, deadline_in(30), "usiok"),
            Err(EngineError::Died {
                waiting_for: "usiok"
            })
        ));
    }

    #[test]
    fn declared_option_names_are_read_off_their_lines() {
        let name = |line: &str| option_name(line);
        assert_eq!(
            name("option name USI_Hash type spin default 256 min 1 max 65536").as_deref(),
            Some("USI_Hash")
        );
        assert_eq!(
            name("option name NodesLimit type spin default 0").as_deref(),
            Some("NodesLimit")
        );
        // A name with spaces in it runs to `type`, not to the first space.
        assert_eq!(
            name("option name Move Overhead type spin default 10").as_deref(),
            Some("Move Overhead")
        );
        assert_eq!(
            name("option name Skill Level type spin default 20 min 0 max 20").as_deref(),
            Some("Skill Level")
        );
        assert_eq!(name("id name rinsai 0.1.0"), None);
        assert_eq!(name("usiok"), None);
        assert_eq!(name("option name type spin"), None, "an empty name is none");
    }

    /// What a process writes to stderr as it exits reaches the caller, rather
    /// than going with a process killed before it got there.
    ///
    /// Sabotage: skip the wait for the end of stderr and this reads `[]`.
    #[test]
    fn quit_and_wait_returns_what_the_process_wrote_on_its_way_out() {
        let script = r#"while read line; do
            case "$line" in
                usi) echo usiok ;;
                isready) echo readyok ;;
                quit) sleep 1; echo "written at exit" >&2; exit 0 ;;
            esac
        done"#;
        let mut engine = UsiEngine::launch(
            "sh",
            Path::new("sh"),
            &["-c".to_owned(), script.to_owned()],
            &[],
        )
        .expect("the script answers the handshake");
        let stderr = engine
            .quit_and_wait(Duration::from_secs(30))
            .expect("the script exits");
        assert_eq!(stderr, ["written at exit"]);
    }

    /// A launch fails on an `info string error:` line before `readyok`, and
    /// not on a warning or on a line that only reads like an error.
    ///
    /// Sabotage: wait for `readyok` with `wait_for` again and the error
    /// launches; match two words instead of three and the warning fails the
    /// launch; match `error` anywhere in the line, case ignored, and the
    /// `Error!` line does.
    #[test]
    fn an_error_reported_before_readyok_fails_the_launch() {
        let launch = |report: &str| {
            let script = format!(
                r#"while read line; do
                    case "$line" in
                        usi) echo usiok ;;
                        isready) echo "{report}"; echo readyok ;;
                        quit) exit 0 ;;
                    esac
                done"#
            );
            UsiEngine::launch("sh", Path::new("sh"), &["-c".to_owned(), script], &[])
        };
        let error = "info string error: EvalFile missing.nnue: not found";
        let result = launch(error);
        assert!(
            matches!(&result, Err(EngineError::Reported(line)) if line == error),
            "{result:?}"
        );
        for harmless in [
            "info string warning: option Hash is accepted but not yet used",
            "info string Error! the book could not be read",
        ] {
            let result = launch(harmless);
            assert!(result.is_ok(), "{harmless}: {result:?}");
        }
    }

    /// Catches an engine playing on without a network it was given under a
    /// name it does not declare, or without what it was given under a declared
    /// name in another case. Every other option is sent, declared or not: the
    /// script reports an error unless one came.
    ///
    /// Sabotage: only warning of the network turned this red; so did only
    /// warning of the name in another case, refusing any option that is not
    /// declared, refusing a network in one that is, sending no option, and
    /// sending none that is not declared.
    #[test]
    fn a_network_in_an_undeclared_option_fails_the_launch() {
        let script = r#"sent=; while read line; do
            case "$line" in
                usi) echo "option name EvalFile type filename"; echo usiok ;;
                setoption*) sent=1 ;;
                isready) [ $sent ] || echo "info string error: no option"; echo readyok ;;
                quit) exit 0 ;;
            esac
        done"#;
        let file = std::env::temp_dir().join(format!("xtask-usi-{}.nnue", std::process::id()));
        std::fs::write(&file, b"RINSAINN").expect("writable");
        let network = file.display().to_string();
        let [declared, harmless, undeclared, miscased] = [
            ("EvalFile", network.as_str()),
            ("Threads", "1"),
            ("Network", network.as_str()),
            ("Evalfile", "gone.nnue"),
        ]
        .map(|(option, value)| {
            let args = ["-c".to_owned(), script.to_owned()];
            let options = [(option.to_owned(), value.to_owned())];
            UsiEngine::launch("sh", Path::new("sh"), &args, &options)
        });
        std::fs::remove_file(&file).expect("written above");
        assert!(declared.is_ok(), "{declared:?}");
        assert!(harmless.is_ok(), "{harmless:?}");
        for (launched, name) in [(undeclared, "Network"), (miscased, "Evalfile")] {
            assert!(
                matches!(&launched, Err(EngineError::Undeclared(option)) if option == name),
                "{launched:?}"
            );
        }
    }
}
