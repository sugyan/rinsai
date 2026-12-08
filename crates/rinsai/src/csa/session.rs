//! One connection's worth of the CSA protocol as a state machine: lines from
//! the server and answers from the search go in, lines to send and searches to
//! run come out. It owns no socket, thread or clock of its own, so a test
//! drives it one event at a time.

use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rinsai_search::{BestMove, Limits, SearchJob, SearchSignals, is_legal};
use shogi_core::{Color, Move};

use super::notation::CsaMove;
use super::summary::{self, Summary};
use super::time::Clocks;

/// The longest `Game_Summary` accepted, in lines. A resumed game lists its
/// moves there, so this has to clear a game at the longest move limit with a
/// time line per move; it exists so that a summary that never ends cannot grow
/// without bound.
const MAX_SUMMARY_LINES: usize = 4096;

/// The lines that end a game with its result.
const RESULTS: [&str; 4] = ["#WIN", "#LOSE", "#DRAW", "#CENSORED"];

#[derive(Debug)]
pub(crate) enum Event {
    /// A line from the server, without its newline.
    Line(String),
    /// A search answered. `info` is the last `info` line it published.
    Answer {
        id: u64,
        best: BestMove,
        info: Option<String>,
    },
    /// The connection ended, for this reason.
    Closed(String),
    /// Nothing else happened; time passed.
    Tick,
}

/// What the session asks of the shell driving it, to be done in order.
#[derive(Debug)]
pub(crate) enum Action {
    /// Write this line to the server.
    Send(String),
    /// Clear the searcher's tables, queued in order with the searches around it.
    NewGame,
    Search(Box<SearchJob>),
    Log(String),
    /// The game is over: log out and close.
    Finished,
    /// This connection cannot go on: close it and stop.
    Fail(String),
}

pub(crate) struct Session {
    state: State,
    next_id: u64,
    last_sent: Instant,
    keepalive: Duration,
}

enum State {
    /// Logged in, waiting to be offered a game.
    Waiting,
    /// Inside `BEGIN Game_Summary`.
    Summary(Vec<String>),
    /// The game is accepted, and `barrier` is a search queued behind clearing
    /// the tables. Its answer means the clearing is done, so none of it is
    /// charged to the first move.
    Preparing {
        table: Box<Table>,
        barrier: u64,
    },
    /// `AGREE` is sent; waiting for `START`.
    Agreed(Box<Table>),
    Playing(Box<Table>),
    /// A `#` line ended the game; its result may still follow.
    Over,
    /// Nothing more happens on this connection.
    Done,
}

/// A game and whose turn it is.
struct Table {
    game_id: String,
    us: Color,
    game: rinsai_search::Game,
    clocks: Clocks,
    turn: Turn,
}

enum Turn {
    /// Waiting for the opponent's move.
    Theirs,
    /// Our search `id` is running; the turn began at `since`.
    Searching {
        id: u64,
        signals: Arc<SearchSignals>,
        since: Instant,
        limits: Limits,
    },
    /// We wrote `sent` and wait for the server to echo it with its time.
    Echo {
        sent: Sent,
        since: Instant,
        sent_at: Instant,
        info: Option<String>,
    },
    /// The client lost track of the game and sends nothing more in it.
    Abandoned,
}

/// What a turn of ours put on the wire.
enum Sent {
    Move { mv: Move, text: String },
    Resign,
    Win,
}

impl Sent {
    fn text(&self) -> &str {
        match self {
            Self::Move { text, .. } => text,
            Self::Resign => "%TORYO",
            Self::Win => "%KACHI",
        }
    }
}

impl Session {
    /// A session numbering its searches from `first_id`, which must not
    /// collide with an id still in flight from an earlier session.
    pub(crate) fn new(first_id: u64, now: Instant, keepalive: Duration) -> Self {
        Self {
            state: State::Waiting,
            next_id: first_id,
            last_sent: now,
            keepalive,
        }
    }

    /// The first id this session has not used.
    pub(crate) fn next_id(&self) -> u64 {
        self.next_id
    }

    pub(crate) fn on(&mut self, event: Event, now: Instant) -> Vec<Action> {
        let mut out = Vec::new();
        self.state = match (mem::replace(&mut self.state, State::Done), event) {
            (state, Event::Tick) => state,
            (state, Event::Line(line)) if line.is_empty() => state,
            (state, Event::Line(line)) => self.line(state, &line, now, &mut out),
            (state, Event::Answer { id, best, info }) => {
                self.answer(state, id, best, info, now, &mut out)
            }
            (state, Event::Closed(reason)) => closed(state, reason, &mut out),
        };
        if out.iter().any(|a| matches!(a, Action::Send(_))) {
            self.last_sent = now;
        } else if !matches!(self.state, State::Done)
            && now.duration_since(self.last_sent) >= self.keepalive
        {
            // The server reads past an empty line; anything between here and
            // it that drops a connection it has not seen used lately does not.
            out.push(Action::Send(String::new()));
            self.last_sent = now;
        }
        out
    }

    fn line(&mut self, state: State, line: &str, now: Instant, out: &mut Vec<Action>) -> State {
        match state {
            State::Waiting if line == "BEGIN Game_Summary" => State::Summary(Vec::new()),
            State::Summary(lines) if line == "END Game_Summary" => match summary::parse(&lines) {
                Ok(summary) => self.prepare(summary, out),
                Err(refusal) => {
                    if let Some(id) = refusal.game_id {
                        out.push(Action::Send(format!("REJECT {id}")));
                    }
                    out.push(Action::Fail(format!(
                        "could not play the game offered: {}",
                        refusal.reason
                    )));
                    State::Done
                }
            },
            State::Summary(mut lines) => {
                if lines.len() == MAX_SUMMARY_LINES {
                    out.push(Action::Fail("a Game_Summary that does not end".to_owned()));
                    return State::Done;
                }
                lines.push(line.to_owned());
                State::Summary(lines)
            }
            State::Agreed(table) => match line.strip_prefix("START:") {
                Some(id) if id == table.game_id => self.start(table, now, out),
                Some(_) => fail(out, format!("`{line}` starts another game")),
                None if line.starts_with("REJECT:") => not_played(out, line),
                None => State::Agreed(table),
            },
            State::Preparing { .. } if line.starts_with("REJECT:") => not_played(out, line),
            State::Playing(table) => self.play(table, line, now, out),
            State::Over if RESULTS.contains(&line) => {
                out.push(Action::Finished);
                State::Done
            }
            state => state,
        }
    }

    fn prepare(&mut self, summary: Summary, out: &mut Vec<Action>) -> State {
        let side = match summary.us {
            Color::Black => "+",
            Color::White => "-",
        };
        out.push(Action::Log(format!(
            "offered {}: {} (+) against {} (-), playing {side}; {}",
            summary.game_id,
            summary.names[0],
            summary.names[1],
            summary.notes.join(" | ")
        )));
        out.push(Action::NewGame);
        let barrier = self.take_id();
        out.push(Action::Search(Box::new(SearchJob {
            id: barrier,
            game: summary.game.clone(),
            limits: Limits {
                depth: Some(1),
                ..Limits::default()
            },
            signals: Arc::new(SearchSignals::new()),
        })));
        State::Preparing {
            table: Box::new(Table {
                game_id: summary.game_id,
                us: summary.us,
                game: summary.game,
                clocks: summary.clocks,
                turn: Turn::Theirs,
            }),
            barrier,
        }
    }

    fn start(&mut self, mut table: Box<Table>, now: Instant, out: &mut Vec<Action>) -> State {
        if table.game.side_to_move() == table.us {
            self.search(&mut table, now, out);
        }
        State::Playing(table)
    }

    fn answer(
        &mut self,
        state: State,
        id: u64,
        best: BestMove,
        info: Option<String>,
        now: Instant,
        out: &mut Vec<Action>,
    ) -> State {
        match state {
            State::Preparing { table, barrier } if id == barrier => {
                out.push(Action::Send(format!("AGREE {}", table.game_id)));
                State::Agreed(table)
            }
            State::Playing(mut table) if matches!(table.turn, Turn::Searching { id: current, .. } if current == id) =>
            {
                reply(&mut table, best, info, now, out);
                State::Playing(table)
            }
            state => {
                out.push(Action::Log(format!("dropped the answer of search {id}")));
                state
            }
        }
    }

    fn play(
        &mut self,
        mut table: Box<Table>,
        line: &str,
        now: Instant,
        out: &mut Vec<Action>,
    ) -> State {
        if line.starts_with('#') {
            stop(&table.turn);
            out.push(Action::Log(format!(
                "{line}, with this client's clocks at {}",
                clocks(&table)
            )));
            return if RESULTS.contains(&line) || line == "#CHUDAN" {
                out.push(Action::Finished);
                State::Done
            } else {
                State::Over
            };
        }
        if !(line.starts_with('+') || line.starts_with('-')) {
            return State::Playing(table);
        }
        let mut fields = line.split(',');
        let token = fields.next().unwrap_or_default();
        let units = fields.find_map(|f| f.strip_prefix('T')?.parse::<u64>().ok());
        let Some(csa) = CsaMove::parse(token) else {
            out.push(Action::Log(format!(
                "ignored `{line}`, which is not a move"
            )));
            return State::Playing(table);
        };
        if csa.color == table.us {
            ours(&mut table, token, units, out);
        } else {
            self.theirs(&mut table, csa, units, line, now, out);
        }
        State::Playing(table)
    }

    /// The opponent's move, echoed by the server.
    fn theirs(
        &mut self,
        table: &mut Table,
        csa: CsaMove,
        units: Option<u64>,
        line: &str,
        now: Instant,
        out: &mut Vec<Action>,
    ) {
        if !matches!(table.turn, Turn::Theirs) {
            if !matches!(table.turn, Turn::Abandoned) {
                abandon(table, format!("`{line}` arrived on our turn"), out);
            }
            return;
        }
        let them = table.us.flip();
        let played = csa
            .to_move(table.game.position())
            .and_then(|mv| table.game.push_move(mv).map_err(|e| e.to_string()));
        if let Err(e) = played {
            // The server only relays moves it accepted, so the fault is here.
            out.push(Action::Log(format!(
                "error: cannot play the opponent's `{line}` on sfen {}: {e}; resigning",
                table.game.sfen()
            )));
            write(table, Sent::Resign, now, now, None, out);
            return;
        }
        charge(table, them, units, None, out);
        out.push(Action::Log(format!(
            "ply {}: {} {}, clocks {}",
            table.game.moves().len(),
            csa,
            units.map_or("without a time".to_owned(), |t| format!("T{t}")),
            clocks(table)
        )));
        if table.game.side_to_move() == table.us {
            self.search(table, now, out);
        }
    }

    fn search(&mut self, table: &mut Table, now: Instant, out: &mut Vec<Action>) {
        let id = self.take_id();
        let signals = Arc::new(SearchSignals::new());
        let limits = table.clocks.limits(table.us);
        out.push(Action::Search(Box::new(SearchJob {
            id,
            game: table.game.clone(),
            limits,
            signals: Arc::clone(&signals),
        })));
        table.turn = Turn::Searching {
            id,
            signals,
            since: now,
            limits,
        };
    }

    fn take_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

/// The search answered our turn: turn its answer into a line.
fn reply(
    table: &mut Table,
    best: BestMove,
    info: Option<String>,
    now: Instant,
    out: &mut Vec<Action>,
) {
    let Turn::Searching { since, limits, .. } = table.turn else {
        return;
    };
    let board = table.game.position();
    let sent = match best {
        BestMove::Play { mv, .. } => match CsaMove::from_move(mv, board) {
            Some(csa) if is_legal(board, mv) => Sent::Move {
                mv,
                text: csa.to_string(),
            },
            _ => {
                out.push(Action::Log(format!(
                    "error: the search answered `{best}`, which is not legal on sfen {}; \
                     resigning",
                    table.game.sfen()
                )));
                Sent::Resign
            }
        },
        BestMove::Resign => Sent::Resign,
        BestMove::Win => Sent::Win,
    };
    let given = match table.us {
        Color::Black => limits.btime,
        Color::White => limits.wtime,
    };
    out.push(Action::Log(format!(
        "answered `{}` after {:.3} s of {:.3} s",
        sent.text(),
        now.duration_since(since).as_secs_f64(),
        given.unwrap_or_default().as_secs_f64()
    )));
    write(table, sent, since, now, info, out);
}

/// ⚠️ **The one place a turn of ours reaches the wire**, which is what keeps
/// it to one line per turn: the turn leaves `Searching` or `Theirs` here, and
/// nothing sends for a turn in any other state. To audit, grep this directory
/// for `Action::Send(`: every other site sends `AGREE`, `REJECT` or the
/// keep-alive.
fn write(
    table: &mut Table,
    sent: Sent,
    since: Instant,
    now: Instant,
    info: Option<String>,
    out: &mut Vec<Action>,
) {
    out.push(Action::Send(sent.text().to_owned()));
    table.turn = Turn::Echo {
        sent,
        since,
        sent_at: now,
        info,
    };
}

/// A move of our colour, echoed by the server.
fn ours(table: &mut Table, token: &str, units: Option<u64>, out: &mut Vec<Action>) {
    match mem::replace(&mut table.turn, Turn::Abandoned) {
        Turn::Echo {
            sent: Sent::Move { mv, text },
            since,
            sent_at,
            info,
        } if text == token => {
            if let Err(e) = table.game.push_move(mv) {
                out.push(Action::Log(format!("error: our own `{text}`: {e}")));
                return;
            }
            let thought = sent_at.duration_since(since);
            let us = table.us;
            charge(table, us, units, Some(thought), out);
            out.push(Action::Log(format!(
                "ply {}: {text} {}, measured {:.3} s, clocks {}; {}",
                table.game.moves().len(),
                units.map_or("without a time".to_owned(), |t| format!("T{t}")),
                thought.as_secs_f64(),
                clocks(table),
                info.as_deref().unwrap_or("no info")
            )));
            table.turn = Turn::Theirs;
        }
        Turn::Echo { sent, .. } => abandon(
            table,
            format!("the server echoed `{token}` for our `{}`", sent.text()),
            out,
        ),
        Turn::Searching { signals, .. } => {
            signals.stop();
            abandon(
                table,
                format!(
                    "`{token}` arrived while we were searching: is another client playing this account?"
                ),
                out,
            );
        }
        Turn::Theirs => abandon(
            table,
            format!("`{token}` arrived on the opponent's turn"),
            out,
        ),
        Turn::Abandoned => {}
    }
}

/// Charges `side` the server's time for one move. When the server sent none,
/// it charges `measured` rounded up, or nothing without a measurement. Says so
/// when the two models of the clock disagree.
fn charge(
    table: &mut Table,
    side: Color,
    units: Option<u64>,
    measured: Option<Duration>,
    out: &mut Vec<Action>,
) {
    let units = match (units, measured) {
        (Some(units), _) => units,
        (None, Some(measured)) => {
            out.push(Action::Log(
                "warning: the server sent no time; charging this client's own".to_owned(),
            ));
            table.clocks.units_up(side, measured)
        }
        (None, None) => 0,
    };
    if table.clocks.charge(side, units).is_err() {
        out.push(Action::Log(format!(
            "warning: T{units} overran this client's clock, but the server accepted the move"
        )));
    }
}

fn abandon(table: &mut Table, reason: String, out: &mut Vec<Action>) {
    stop(&table.turn);
    table.turn = Turn::Abandoned;
    out.push(Action::Log(format!(
        "error: {reason}; sending nothing more in this game"
    )));
}

fn stop(turn: &Turn) {
    if let Turn::Searching { signals, .. } = turn {
        signals.stop();
    }
}

fn clocks(table: &Table) -> String {
    format!(
        "+ {:.0} s, - {:.0} s",
        table.clocks.left(Color::Black).as_secs_f64(),
        table.clocks.left(Color::White).as_secs_f64()
    )
}

fn closed(state: State, reason: String, out: &mut Vec<Action>) -> State {
    match state {
        State::Done => {}
        State::Over => out.push(Action::Finished),
        State::Playing(table) => {
            stop(&table.turn);
            out.push(Action::Fail(format!(
                "the connection closed mid-game: {reason}"
            )));
        }
        _ => out.push(Action::Fail(format!("the connection closed: {reason}"))),
    }
    State::Done
}

fn fail(out: &mut Vec<Action>, reason: String) -> State {
    out.push(Action::Fail(reason));
    State::Done
}

/// Ends a game cancelled before it started as over, not failed.
fn not_played(out: &mut Vec<Action>, line: &str) -> State {
    out.push(Action::Log(format!("the game was not played: `{line}`")));
    out.push(Action::Finished);
    State::Done
}

#[cfg(test)]
mod tests {
    use shogi_core::Square;

    use super::*;

    const ID: &str = "wdoor+floodgate-300-10F+alpha+beta+20261202120000";

    fn summary(us: &str) -> Vec<String> {
        format!(
            "BEGIN Game_Summary\nProtocol_Version:1.2\nGame_ID:{ID}\nName+:alpha\nName-:beta\n\
             Your_Turn:{us}\nTo_Move:+\nBEGIN Time\nTime_Unit:1sec\nTotal_Time:300\n\
             Increment:10\nEND Time\nBEGIN Position\nPI\n+\nEND Position\nEND Game_Summary"
        )
        .lines()
        .map(str::to_owned)
        .collect()
    }

    /// A session and everything it has asked for so far.
    struct Script {
        session: Session,
        now: Instant,
        actions: Vec<Action>,
    }

    impl Script {
        fn new() -> Self {
            let now = Instant::now();
            Self {
                session: Session::new(0, now, Duration::from_secs(60)),
                now,
                actions: Vec::new(),
            }
        }

        fn feed(&mut self, event: Event) {
            let actions = self.session.on(event, self.now);
            self.actions.extend(actions);
        }

        fn line(&mut self, text: &str) {
            self.feed(Event::Line(text.to_owned()));
        }

        /// Answers the newest search, whatever it was.
        fn answer(&mut self, best: BestMove) {
            let id = self.searches().last().unwrap().id;
            self.feed(Event::Answer {
                id,
                best,
                info: None,
            });
        }

        /// Takes a summary for side `us`, answers its barrier and starts.
        fn agree(&mut self, us: &str) {
            for line in summary(us) {
                self.line(&line);
            }
            self.answer(BestMove::Resign);
            self.line(&format!("START:{ID}"));
        }

        fn sent(&self) -> Vec<&str> {
            self.actions
                .iter()
                .filter_map(|a| match a {
                    Action::Send(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        }

        fn searches(&self) -> Vec<&SearchJob> {
            self.actions
                .iter()
                .filter_map(|a| match a {
                    Action::Search(job) => Some(job.as_ref()),
                    _ => None,
                })
                .collect()
        }

        fn finished(&self) -> bool {
            self.actions.iter().any(|a| matches!(a, Action::Finished))
        }

        fn failed(&self) -> bool {
            self.actions.iter().any(|a| matches!(a, Action::Fail(_)))
        }
    }

    fn play(from: (u8, u8), to: (u8, u8)) -> BestMove {
        BestMove::Play {
            mv: Move::Normal {
                from: Square::new(from.0, from.1).unwrap(),
                to: Square::new(to.0, to.1).unwrap(),
                promote: false,
            },
            ponder: None,
            completed_depth: 1,
        }
    }

    /// The whole of an ordinary game as Black. The tables are cleared and a
    /// depth-1 search queued behind the clearing before anything is agreed,
    /// and `AGREE` waits for that search.
    #[test]
    fn a_game_as_black_runs_from_summary_to_result() {
        let mut s = Script::new();
        for line in summary("+") {
            s.line(&line);
        }
        assert!(matches!(
            s.actions[..],
            [Action::Log(_), Action::NewGame, Action::Search(_)]
        ));
        assert_eq!(s.searches()[0].limits.depth, Some(1));
        assert!(s.sent().is_empty(), "agreed before the barrier answered");

        s.answer(BestMove::Resign);
        s.line(&format!("START:{ID}"));
        assert_eq!(s.searches().len(), 2, "Black searches at once");
        s.answer(play((7, 7), (7, 6)));
        s.line("+7776FU,T1");
        s.line("-3334FU,T2");
        assert_eq!(s.searches().len(), 3);
        s.answer(play((2, 7), (2, 6)));
        s.line("+2726FU,T1");
        s.line("%TORYO,T1");
        s.line("#RESIGN");
        assert!(!s.finished(), "the result line has not arrived");
        s.line("#WIN");
        assert!(s.finished());
        assert_eq!(s.sent(), [&format!("AGREE {ID}"), "+7776FU", "+2726FU"]);
    }

    /// White waits for Black's first move, and its clock field carries the
    /// increment it is owed for its own.
    #[test]
    fn as_white_the_first_search_waits_for_blacks_move() {
        let mut s = Script::new();
        s.agree("-");
        assert_eq!(s.searches().len(), 1, "only the barrier");
        s.line("+7776FU,T3");
        let search = s.searches()[1];
        assert_eq!(search.limits.wtime, Some(Duration::from_secs(310)));
        assert_eq!(search.limits.btime, Some(Duration::from_secs(307)));
    }

    #[test]
    fn resigning_and_declaring_go_out_as_toryo_and_kachi() {
        for (best, text) in [(BestMove::Resign, "%TORYO"), (BestMove::Win, "%KACHI")] {
            let mut s = Script::new();
            s.agree("+");
            s.answer(best);
            assert_eq!(s.sent().last(), Some(&text));
        }
    }

    /// The one-line-per-turn invariant against answers that arrive too late
    /// to be the current turn's.
    ///
    /// Sabotage: dropping the id comparison from the `Playing` arm of
    /// `Session::answer` fails this, with the barrier's answer sent as a move.
    #[test]
    fn an_answer_that_is_not_the_current_turns_is_never_sent() {
        let mut s = Script::new();
        s.agree("+");
        let barrier = s.searches()[0].id;
        s.feed(Event::Answer {
            id: barrier,
            best: play((7, 7), (7, 6)),
            info: None,
        });
        assert_eq!(s.sent().len(), 1, "only AGREE: {:?}", s.sent());

        s.line("#CHUDAN");
        assert!(s.finished());
        assert!(
            s.searches()[1].signals.stopped(),
            "the search was not stopped"
        );
        s.answer(play((7, 7), (7, 6)));
        assert_eq!(s.sent().len(), 1, "{:?}", s.sent());
    }

    /// Our colour moving while we search means someone else is playing this
    /// account: stop, and send nothing that game.
    #[test]
    fn a_move_of_our_colour_while_we_search_abandons_the_game() {
        let mut s = Script::new();
        s.agree("+");
        s.line("+7776FU,T1");
        assert!(s.searches()[1].signals.stopped());
        s.answer(play((2, 7), (2, 6)));
        s.line("-3334FU,T1");
        assert_eq!(s.sent().len(), 1, "{:?}", s.sent());
    }

    #[test]
    fn an_opponents_move_this_client_cannot_play_resigns() {
        let mut s = Script::new();
        s.agree("-");
        s.line("+5554FU,T1");
        assert_eq!(s.sent().last(), Some(&"%TORYO"));
    }

    /// An answer the board cannot play is never written, in both the ways it
    /// can fail: from an empty square, which cannot even be spelled, and a
    /// pawn moving two squares, which can be spelled and is illegal.
    ///
    /// Sabotage: dropping the `is_legal` guard from `reply` fails the second
    /// case, with `+7775FU` sent.
    #[test]
    fn an_illegal_answer_is_not_sent_and_resigns() {
        for (from, to) in [((5, 5), (5, 4)), ((7, 7), (7, 5))] {
            let mut s = Script::new();
            s.agree("+");
            s.answer(play(from, to));
            assert_eq!(s.sent().last(), Some(&"%TORYO"), "{from:?} to {to:?}");
        }
    }

    #[test]
    fn a_keepalive_is_an_empty_line_after_a_silence() {
        let mut s = Script::new();
        let start = s.now;
        for (after, sends) in [(59, 0), (60, 1), (61, 1), (120, 2)] {
            s.now = start + Duration::from_secs(after);
            s.feed(Event::Tick);
            assert_eq!(s.sent(), vec![""; sends], "{after} s");
        }
    }

    #[test]
    fn an_unplayable_summary_is_rejected_by_name() {
        let mut s = Script::new();
        for line in summary("+") {
            if !line.starts_with("Your_Turn") {
                s.line(&line);
            }
        }
        assert_eq!(s.sent(), [&format!("REJECT {ID}")]);
        assert!(s.failed());
    }

    /// A game the server cancels, after this client agreed or before, is
    /// over rather than failed; cancelled before, the barrier's late answer
    /// agrees to nothing.
    ///
    /// Sabotage, each failing this: `not_played` pushing `Action::Fail`
    /// instead, on the case after `AGREE`; the `Preparing` arm calling `fail`,
    /// on the case before; and that arm keeping its state, with `AGREE` sent
    /// on the barrier's answer.
    #[test]
    fn a_game_cancelled_before_it_starts_is_over_not_failed() {
        let reject = format!("REJECT:{ID} by the Server (timed out)");
        for agreed in [true, false] {
            let mut s = Script::new();
            for line in summary("+") {
                s.line(&line);
            }
            if agreed {
                s.answer(BestMove::Resign);
            }
            s.line(&reject);
            assert!(s.finished() && !s.failed(), "agreed: {agreed}");
            if !agreed {
                s.answer(BestMove::Resign);
            }
            let expected = if agreed {
                vec![format!("AGREE {ID}")]
            } else {
                vec![]
            };
            assert_eq!(s.sent(), expected, "agreed: {agreed}");
        }
    }

    #[test]
    fn a_close_mid_game_fails_but_after_the_end_finishes() {
        let mut s = Script::new();
        s.agree("+");
        s.feed(Event::Closed("gone".to_owned()));
        assert!(s.failed() && !s.finished());

        let mut s = Script::new();
        s.agree("+");
        s.line("#TIME_UP");
        s.feed(Event::Closed("gone".to_owned()));
        assert!(s.finished() && !s.failed());
    }

    #[test]
    fn a_summary_that_does_not_end_fails() {
        let mut s = Script::new();
        s.line("BEGIN Game_Summary");
        for _ in 0..=MAX_SUMMARY_LINES {
            s.line("Name+:alpha");
        }
        assert!(s.failed());
    }
}
