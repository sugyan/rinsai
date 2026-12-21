//! Iterative-deepening negamax with alpha-beta pruning, over a quiescence
//! search that resolves captures.
//!
//! Four things to know before reading:
//!
//! * ⚠️ **There are two negation seams, not one.**
//!   [`NegamaxSearcher::child`] is the only place an *interior* node's child is
//!   searched and the only place the interior/quiescence dispatch happens, but
//!   [`NegamaxSearcher::qsearch`] recurses into itself and negates there — and
//!   that seam carries the great majority of the nodes. Anything that changes
//!   what happens at a negation has to touch both.
//! * The recursion carries a [`Window`] rather than a loose `(alpha, beta)`
//!   pair, so both child calls read `-self.…(board, -window, …)` and the classic
//!   `-search(-beta, -alpha)` transposition cannot be mistyped at either seam.
//! * The board is a **parameter**, never a field. `self.negamax(…)` while
//!   `&mut self.board` is live does not compile, and the tempting repairs
//!   (`RefCell`, `mem::take`) are all worse than passing it.
//! * ⚠️ **The repetition path is extended at one of those two seams and not
//!   the other**, which is the one asymmetry between them that is deliberate.
//!   [`NegamaxSearcher::path`] carries the argument.

use core::ops::{ControlFlow, Neg};
use core::time::Duration;
use std::sync::Arc;

use rinsai_nnue::Network;
use shogi_core::{Color, Move};
use shunsai::Position;

use crate::clock::{Clock, RealClock};
use crate::declaration;
use crate::eval::{self, Evaluator};
use crate::extension;
use crate::futility;
use crate::game::HistoryEntry;
use crate::info::SearchInfo;
use crate::moves::{MAX_LEGAL_MOVES, MoveBuf};
use crate::nnue::Nnue;
use crate::null;
use crate::ordering::{self, HistoryTable};
use crate::reduction;
use crate::repetition;
use crate::score::{Depth, MAX_PLY, Score};
use crate::search::{BestMove, InfoSink, Limits, SearchJob, SearchSignals, Searcher};
use crate::tt::{Bound, DEFAULT_HASH_MB, Hit, Table};

/// How deep a `go` that named no budget at all searches.
///
/// ⚠️ **Not a measured value, and the reason it was four is gone** — it was
/// that nothing ordered the interior nodes. What it answers is "no budget of
/// any kind was named" and nothing else; moving it wants the instrument every
/// other search parameter gets.
const DEFAULT_DEPTH: Depth = 4;

/// How many more of its own moves the engine assumes the game will last, when
/// it has to turn a remaining clock into a per-move allowance.
///
/// Above the chess convention of 30–40 because shogi games are longer.
/// **Untuned** — chosen by that argument alone, and no measurement stands
/// behind the value.
const MOVE_HORIZON: u32 = 45;

/// What the engine keeps back from what the mover holds, in milliseconds,
/// unless `DeliveryMargin` says otherwise.
pub const DEFAULT_DELIVERY_MARGIN_MS: u64 = 30;

/// How often a search by material asks whether it is out of budget.
///
/// The conventional starting point, inherited and **untuned**.
///
/// ⚠️ **The test is an *exact* multiple, so every increment inside the tree has
/// to be seen by something that polls** — otherwise the counter steps clean
/// over a multiple and `stop`, the deadline and the node limit are all missed,
/// unpredictably rather than reliably. This is why
/// [`NegamaxSearcher::qsearch`] polls as well.
///
/// **The one exception is [`NegamaxSearcher::negamax_root`]'s own
/// increment.** `nodes` accumulates across iterations, so an iteration
/// beginning at `nodes ≡ 1023 (mod 1024)` consumes that multiple at the root
/// unpolled. Bounded and benign — every later increment in the iteration is
/// polled — but an exception to the sentence above, not an instance of it.
const POLL_INTERVAL_NODES: u64 = 1024;

/// The deepest iteration any search will start.
///
/// Half of [`MAX_PLY`], because an interior line can be twice as long as its
/// iteration's depth, and `NegamaxSearcher::negamax` asserts as much.
/// Quiescence then runs *past* that line, and what stops it is the
/// `ply >= MAX_PLY` guard both searches share.
///
/// Caller outside this crate: `rinsai-selfplay`, which refuses a label depth
/// past it.
pub const MAX_DEPTH: Depth = MAX_PLY as Depth / 2;

/// How many **checked** plies one quiescence line may spend before it gives up
/// and evaluates where it stands.
///
/// **It counts checks, not plies, and the two kinds of quiescence ply are
/// not alike.** A capture chain is self-limiting — every capture moves a piece
/// off the board and quiescence plays no drops, so occupancy strictly decreases
/// — and capping it is worse than unnecessary: a cap low enough to matter cuts
/// exchanges off in the middle, which is the horizon effect reintroduced two
/// plies down. A check-evasion chain has no such argument: an evasion may give
/// check back, need not be a capture, and its move list is *every* legal move
/// including drops. Left uncounted those chains dominate the whole search.
/// ⚠️ Evaluating a position that is still in check is a known lie, bounded by
/// how many times a line may be checked rather than by how long it is.
const QS_MAX_CHECK_PLIES: Depth = 2;

/// An alpha-beta window, negated as a unit.
#[derive(Clone, Copy, Debug)]
struct Window {
    alpha: Score,
    beta: Score,
}

impl Window {
    /// The full window, and **the only one
    /// [`NegamaxSearcher::negamax_root`] accepts** — it asserts as much, for
    /// the reason in that method's doc.
    fn open() -> Self {
        Self {
            alpha: -Score::INFINITE,
            beta: Score::INFINITE,
        }
    }

    /// The window a move is scouted on: one point wide, sitting on `alpha`.
    ///
    /// A search this narrow cannot answer what a move is worth, only which side
    /// of `alpha` the truth lies on — which is all a node needs from a move it
    /// expects to reject. ⚠️ **A scout that comes back above `alpha` has
    /// established a lower bound and nothing else.** A lower bound at or past
    /// `beta` proves the fail-high, so such a score may cut the node off and be
    /// filed as its `Bound::Lower`; a score *inside* the node's window proves
    /// nothing it can publish, and is searched again on that window first.
    /// [`NegamaxSearcher::negamax`]'s move loop is where the second half holds.
    ///
    /// The caller must have a window of its own to widen back to, so `alpha`
    /// is a node's current alpha rather than any score.
    fn scout(alpha: Score) -> Self {
        Self {
            alpha,
            beta: alpha + 1,
        }
    }
}

impl Neg for Window {
    type Output = Self;

    /// Swap and negate: the child's window is the parent's from the other side.
    fn neg(self) -> Self {
        Self {
            alpha: -self.beta,
            beta: -self.alpha,
        }
    }
}

/// Whether a transposition-table hit may be returned instead of searching.
///
/// Each arm returns a value on the far side of a window edge from the bound
/// that justifies it, so the node's fail-high or fail-low is proved.
///
/// ⚠️ **An exact score *strictly inside* the window may not be returned**, and
/// the reason is the principal variation rather than the score: cutting returns
/// after [`NegamaxSearcher::negamax`]'s `stack[ply].pv.clear()` and before its move
/// loop, so the parent raises alpha on an empty line.
///
/// ⚠️ **The other arms do return an empty line to a parent that raised alpha on
/// it, and what keeps that off a published variation is the move loop rather
/// than anything here.** A child entered on a scout window can cut through
/// `Bound::Upper` and hand its caller a score above the caller's *own* alpha;
/// the caller's third search, on its own window, is what refills the line. A
/// change that skips that search — at low depth, say — reopens this.
fn cuts(hit: &Hit, window: &Window) -> bool {
    match hit.bound {
        Bound::Lower => hit.score >= window.beta,
        Bound::Upper => hit.score <= window.alpha,
        Bound::Exact => hit.score >= window.beta || hit.score <= window.alpha,
    }
}

/// What this search is allowed to spend.
///
/// `movetime` is taken exactly; every other clock produces an allowance this
/// type derives from the mover's own remaining time.
struct Budget<'a> {
    signals: &'a SearchSignals,
    /// ⚠️ On the [`Clock`] later handed to [`Self::expired`], not on any
    /// absolute scale. Built from one clock and polled against another it is
    /// silently wrong.
    deadline: Option<Duration>,
    node_limit: Option<u64>,
    max_depth: Depth,
}

impl<'a> Budget<'a> {
    fn new(
        limits: &Limits,
        signals: &'a SearchSignals,
        started: Duration,
        mover: Color,
        margin: Duration,
    ) -> Self {
        // `infinite` means "until told to stop", which outranks any clock.
        let deadline = (!limits.infinite)
            .then(|| Self::allowance(limits, mover, margin))
            .flatten()
            .map(|spend| started + spend);

        // `DEFAULT_DEPTH` answers "no budget of any kind was named" and only
        // that. Applying it as a ceiling over a stated budget too is the bug
        // this shape prevents: `go movetime 1000` would think for four plies
        // and hand the rest back.
        let max_depth = match limits.depth {
            Some(depth) => Depth::try_from(depth)
                .unwrap_or(MAX_DEPTH)
                .clamp(1, MAX_DEPTH),
            None if limits.infinite || deadline.is_some() || limits.nodes.is_some() => MAX_DEPTH,
            None => DEFAULT_DEPTH,
        };

        Self {
            signals,
            deadline,
            node_limit: limits.nodes,
            max_depth,
        }
    }

    /// How long this `go` may spend thinking, or `None` if it named no clock.
    fn allowance(limits: &Limits, mover: Color, margin: Duration) -> Option<Duration> {
        if let Some(movetime) = limits.movetime {
            return Some(movetime);
        }

        // `byoyomi 0` is "this time control has no byoyomi", not a
        // zero-millisecond budget.
        let period = limits.byoyomi.filter(|d| !d.is_zero()).unwrap_or_default();
        let (main, increment) = match mover {
            Color::Black => (limits.btime, limits.binc),
            Color::White => (limits.wtime, limits.winc),
        };
        // ⚠️ **The mover's own field, not either side's.** A `go` carrying only
        // the opponent's clock names no budget *for the side to move*, and
        // reading it as one derives an allowance from a clock of zero — which
        // is not "nothing named" but "no time left", and lifts the depth
        // ceiling on the way past.
        if main.is_none() && period.is_zero() {
            return None;
        }

        let main = main.unwrap_or_default();
        // What the mover actually has this move, and so what it may never
        // promise past: the referee's own allowance.
        let available = main.saturating_add(period);
        let spend = period
            .saturating_add(main / MOVE_HORIZON)
            .saturating_add(increment.unwrap_or_default());
        // ⚠️ No floor: once the mover holds less than the margin this is zero,
        // and a minimum thinking time put back here would re-create exactly the
        // overrun the margin exists to remove.
        Some(spend.min(available.saturating_sub(margin)))
    }

    /// The same budget with the clock and the node limit suspended.
    ///
    /// The first iteration's **first root move** runs against this, which is
    /// what keeps "the search answers with a move it actually searched" true: a
    /// poll landing inside that subtree would leave
    /// [`NegamaxSearcher::negamax_root`] returning `None` and the answer sitting
    /// at the unsearched seed — a move in shunsai's unspecified generation
    /// order. Root move 0 is enough: alpha is still `-INFINITE` there, so any
    /// finite score raises it.
    ///
    /// **`signals.stopped()` stays live**, which is why this is a second
    /// budget rather than a flag that skips the poll: `stop` means quit, and
    /// [`Self::expired`] is where it is read.
    fn without_limits(&self) -> Self {
        Self {
            signals: self.signals,
            deadline: None,
            node_limit: None,
            max_depth: self.max_depth,
        }
    }

    /// ⚠️ **`clock` is read lazily, inside the `is_some_and`.** A budget of
    /// `depth` or `nodes` alone must not consult a clock at all, so the
    /// reading cannot be hoisted into an argument.
    fn expired(&self, nodes: u64, clock: &impl Clock) -> bool {
        self.signals.stopped()
            || self.node_limit.is_some_and(|limit| nodes >= limit)
            || self
                .deadline
                .is_some_and(|deadline| clock.now() >= deadline)
    }
}

/// What one ply of the search carries from one of its nodes to the next.
///
/// ⚠️ **Cleared at the start of every search**, unlike the transposition
/// table, which outlives a `go` on purpose. ⚠️ **Dropping that clear reddens
/// `usinewgame_empties_the_table` and `resizing_the_hash_empties_the_table`,
/// and both blame the transposition table in their message** — neither names
/// the per-ply state, so a regression here is reported as something else.
#[derive(Debug)]
struct Stack {
    /// The principal variation from this ply downwards.
    ///
    /// A triangular array was the alternative and does not fit: [`Move`] has
    /// no `Default`, so `[[Move; N]; N]` needs `MaybeUninit` and the workspace
    /// denies `unsafe_code`, while `[[Option<Move>; N]; N]` costs a row clear
    /// on every node unless it also carries a per-ply length — at which point
    /// it is a `Vec` with extra steps.
    pv: Vec<Move>,
    /// The quiet moves that most recently cut a node off *at this ply*, newest
    /// first.
    ///
    /// Quiet, because [`MoveBuf::order_killers`] is given the index where the
    /// non-captures begin: a capture stored here would be looked for only
    /// among the quiet moves, where it cannot be.
    ///
    /// ⚠️ **A killer is a whole [`Move`], and a drop is one of them.** Chess
    /// indexes this kind of table by `(from, to)`; a drop has no `from`, so
    /// that shape cannot represent half of shogi's quiet moves.
    killers: [Option<Move>; 2],
}

impl Stack {
    /// ⚠️ **Hand-written rather than derived**, because `Default` would give
    /// the line a capacity of zero and put the growth back on the alpha-raise
    /// path — the allocation [`MoveBuf::new`] and the searcher's `path` both
    /// take up front for the same reason. Nothing measures it, so a derive
    /// would lose it silently.
    fn new() -> Self {
        Self {
            pv: Vec::with_capacity(MAX_PLY),
            killers: [None; 2],
        }
    }
}

/// The searcher.
///
/// Everything that has to survive between searches lives here, because the
/// driver's worker thread owns one for its whole life.
#[derive(Debug)]
pub struct NegamaxSearcher<C = RealClock> {
    /// The root's moves, kept out of [`Self::buf`] on purpose: they persist
    /// across iterations and get reordered, which is not what a ply-threaded
    /// buffer is for.
    root_moves: Vec<Move>,
    buf: MoveBuf,
    /// One [`Stack`] entry per ply, `MAX_PLY + 1` of them because a node at
    /// ply `MAX_PLY - 1` reads the entry below it.
    stack: Vec<Stack>,
    /// How readily each quiet move has cut a node off, over the **whole
    /// tree**.
    ///
    /// ⚠️ **Not per ply, unlike [`Stack::killers`].** A killer is a guess
    /// about the sibling nodes beside the one it cut off, so it is thrown away
    /// one ply up; history is a guess about the move itself, and a cutoff at
    /// any ply is evidence at every other.
    ///
    /// Cleared at the start of every search, beside the killers. ⚠️ A dropped
    /// clear is misreported exactly as [`Stack`]'s own doc describes, and
    /// moves `bench`'s frozen counts as well.
    history: HistoryTable,
    /// Survives between searches on purpose — a position's value does not stop
    /// being true because the clock moved.
    tt: Table,
    /// Every position on the way to the current node, oldest first: the game's
    /// own history, then one entry per move or pass the search has played.
    /// What [`repetition::verdict`] reads.
    ///
    /// ⚠️ **Extended at interior nodes only, and [`Self::qsearch`] is a hole in
    /// it on purpose.** Quiescence is most of the tree, so keeping the push
    /// and the scan out of it is most of what the feature costs. Two things
    /// make the hole narrow: the position a quiescence subtree *starts* from is
    /// one its interior parent already pushed, and a quiescence line cannot
    /// come back to that starting position — every ply but at most
    /// [`QS_MAX_CHECK_PLIES`] of them is a capture, a capture takes a piece off
    /// the board, and the only move quiescence has that puts one back is a drop
    /// from an evasion.
    ///
    /// ⚠️ **What is left is a real gap, not a proof.** That argument bounds a
    /// quiescence line against its own entry; it says nothing about a
    /// quiescence position coinciding with one from the *game's* history, which
    /// would be a fourth occurrence this search does not see. It is the same
    /// family as the imprecisions [`Self::qsearch`]'s own doc lists.
    path: Vec<HistoryEntry>,
    /// The index in [`Self::path`] of the oldest entry a repetition may count:
    /// the latest pass on the way to the current node, or 0.
    ///
    /// A pass is not a move, so a position before it and one after it are not
    /// two occurrences in any game, and [`Self::verdict`] reads the path from
    /// here up.
    pass_floor: usize,
    /// The depth the current iteration started at, read only by
    /// [`Self::negamax`]'s assertion of the extension's bound.
    iteration: Depth,
    nodes: u64,
    /// The deepest ply reached, quiescence included. Reset **per iteration**,
    /// unlike [`Self::nodes`], which accumulates across them. The asymmetry is
    /// deliberate: USI's `seldepth` means the selective depth *of an
    /// iteration*, while resetting `nodes` would starve the poll.
    seldepth: usize,
    /// Sticky. Once the budget is spent every frame returns at once without
    /// polling again, so an abandoned subtree cannot spend time on its way out.
    stopped: bool,
    /// The move and score of the deepest iteration that searched every root
    /// move, or `None` when none did. Reset per [`Searcher::search`].
    completed: Option<(Move, Score)>,
    /// What every deadline in this search is measured against. Its *origin* is
    /// read once per [`Searcher::search`], so the `info` line's elapsed and the
    /// budget's expiry cannot come from two timelines.
    clock: C,
    /// Held back from what the mover holds when an allowance is derived from a
    /// clock. Survives between searches: it is an operator setting, not
    /// something a `go` carries.
    margin: Duration,
    /// The network [`Searcher::set_network`] set, with its accumulators, or
    /// `None` to evaluate by material.
    nnue: Option<Nnue>,
    /// Nodes a pass reached that every condition but that one let pass.
    #[cfg(test)]
    passes_refused: u64,
}

impl NegamaxSearcher<RealClock> {
    /// A searcher whose table is the size `USI_Hash` advertises as its default.
    ///
    /// **Not what a test wants.** It allocates [`DEFAULT_HASH_MB`] MiB, and
    /// the suite builds a searcher per dialogue — use [`Self::with_hash_mb`]
    /// there.
    #[must_use]
    pub fn new() -> Self {
        Self::with_hash_mb(DEFAULT_HASH_MB)
    }

    /// A searcher with a table of up to `mb` MiB; [`Self::hash_mb`] says how
    /// large.
    ///
    /// Callers: `rinsai bench`, `rinsai-selfplay`'s players, and every test that
    /// does not want a quarter of a gigabyte. **Not `setoption name USI_Hash`** —
    /// that resizes the table the worker's searcher already owns, through
    /// [`Searcher::set_hash_mb`].
    #[must_use]
    pub fn with_hash_mb(mb: usize) -> Self {
        Self::with_clock(mb, RealClock::new())
    }
}

impl<C: Clock> NegamaxSearcher<C> {
    /// A searcher with a table of up to `mb` MiB, timed by `clock`.
    ///
    /// Callers: [`Self::with_hash_mb`], which supplies a [`RealClock`], and this
    /// module's budget tests, which supply one they drive themselves.
    fn with_clock(mb: usize, clock: C) -> Self {
        Self {
            root_moves: Vec::with_capacity(MAX_LEGAL_MOVES),
            buf: MoveBuf::new(),
            stack: (0..=MAX_PLY).map(|_| Stack::new()).collect(),
            history: HistoryTable::new(),
            tt: Table::new(mb),
            path: Vec::with_capacity(MAX_PLY),
            pass_floor: 0,
            iteration: 0,
            nodes: 0,
            seldepth: 0,
            stopped: false,
            completed: None,
            clock,
            margin: Duration::from_millis(DEFAULT_DELIVERY_MARGIN_MS),
            nnue: None,
            #[cfg(test)]
            passes_refused: 0,
        }
    }

    /// Nodes visited by the last search. Caller: `rinsai bench`, which has no
    /// other way to read the figure it exists to freeze.
    #[must_use]
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    /// The move and score of the last search's deepest iteration that searched
    /// every root move: the line at `BestMove::Play`'s `completed_depth`. ⚠️
    /// Its move is not always `BestMove::Play`'s, which an iteration the
    /// budget stopped can change. `None` when that search answered `Win` or
    /// `Resign`, or no iteration finished. Caller: `rinsai-selfplay`, which
    /// plays the move and labels the position with the score.
    #[must_use]
    pub fn completed(&self) -> Option<(Move, Score)> {
        self.completed
    }

    /// The table's real size in MiB, rounded down. Caller: `rinsai-selfplay`,
    /// which will not label positions with a table its manifest does not state.
    #[must_use]
    pub fn hash_mb(&self) -> usize {
        self.tt.mib()
    }

    /// One root, all of its moves, at one depth.
    ///
    /// Returns `None` when the iteration produced nothing usable — every root
    /// move was abandoned before it finished — in which case the previous
    /// iteration's [`Self::stack`] line and best move stand. `Some` therefore
    /// carries the promise that `stack[0].pv` is fresh and non-empty, which is
    /// what lets the caller read `stack[0].pv[0]` without checking.
    ///
    /// ⚠️ **`window` must be open, and the assertion below is load-bearing
    /// rather than defensive.** What it returns `None` on is "no root move
    /// raised alpha", which is the same as "no root move finished" only while
    /// alpha starts at `-INFINITE`. Given a narrow window, an ordinary
    /// **fail-low** comes back as `None` and [`Searcher::search`] breaks out of
    /// the deepening loop instead of re-searching — no wrong answer, no panic,
    /// and no failing test, because every test here searches an open window.
    /// It also ignores `window.beta` outright.
    ///
    /// `first_move`, when given, is what **root move 0 alone** is searched
    /// against — see [`Budget::without_limits`] for what that buys. It is an
    /// `Option` rather than a second `&Budget<'_>` because two adjacent
    /// references of one type are silently swappable, and swapping these puts
    /// the relief on every root move *except* the one that needs it.
    fn negamax_root(
        &mut self,
        board: &mut Position,
        mut window: Window,
        depth: Depth,
        budget: &Budget<'_>,
        first_move: Option<&Budget<'_>>,
    ) -> Option<Score> {
        debug_assert_eq!(
            window.alpha,
            -Score::INFINITE,
            "negamax_root cannot tell a fail-low from an abandoned iteration"
        );
        self.nodes += 1;
        self.iteration = depth;

        let mut best = -Score::INFINITE;
        let mut improved = false;
        for i in 0..self.root_moves.len() {
            let budget = match i {
                0 => first_move.unwrap_or(budget),
                _ => budget,
            };
            let mv = self.root_moves[i];
            self.before_move(0, board, mv);
            let undo = board.do_move(mv);
            self.path.push(HistoryEntry::of(board));
            let score = self.child(board, window, depth - 1, 1, budget);
            self.path.pop();
            board.undo_move(mv, undo);

            // An abandoned subtree returns a placeholder, not a score.
            // Discard it before it can beat anything.
            if self.stopped {
                break;
            }
            if score > best {
                best = score;
                if score > window.alpha {
                    window.alpha = score;
                    self.update_pv(0, mv);
                    improved = true;
                }
            }
        }

        improved.then_some(best)
    }

    /// The search after this node passes: the opponent to move on the same
    /// board, [`null::REDUCTION`] plies shallower than an ordinary child, on
    /// the node's own window.
    ///
    /// ⚠️ **The pass goes on the path like a move.** That keeps the path
    /// alternating side to move, which [`repetition::verdict`]'s walk relies
    /// on, and keeps its top the node being searched, which [`Self::negamax`]'s
    /// read of `in_check` relies on; kept off, it fires the assertion beside
    /// that read. The floor rises to it for the search below and no longer.
    fn pass(
        &mut self,
        board: &mut Position,
        window: Window,
        depth: Depth,
        ply: usize,
        budget: &Budget<'_>,
    ) -> Score {
        self.before_pass(ply);
        board.do_null_move();
        self.path.push(HistoryEntry::of(board));
        let floor = core::mem::replace(&mut self.pass_floor, self.path.len() - 1);
        let score = self.child(board, window, null::depth(depth), ply + 1, budget);
        self.pass_floor = floor;
        self.path.pop();
        board.undo_null_move();
        score
    }

    /// Whether the current node ends the game by repetition, counting only
    /// the positions since the latest pass.
    fn verdict(&self) -> Option<repetition::Repetition> {
        repetition::verdict(&self.path[self.pass_floor..])
    }

    /// Whether the node being searched is one a pass reached: the top of the
    /// path is the pass's own entry.
    fn reached_by_pass(&self) -> bool {
        self.pass_floor + 1 == self.path.len()
    }

    /// The network this search reads, or `None` when it evaluates by material.
    fn network(&self) -> Option<&Nnue> {
        self.nnue.as_ref().filter(|nnue| nnue.active())
    }

    fn network_mut(&mut self) -> Option<&mut Nnue> {
        self.nnue.as_mut().filter(|nnue| nnue.active())
    }

    fn evaluator(&self) -> Evaluator {
        match self.network() {
            Some(_) => Evaluator::Network,
            None => Evaluator::Material,
        }
    }

    /// Whether the node just counted asks the budget: every node of a search
    /// that reads a network, every [`POLL_INTERVAL_NODES`]th by material.
    fn polls(&self) -> bool {
        self.evaluator() == Evaluator::Network || self.nodes.is_multiple_of(POLL_INTERVAL_NODES)
    }

    /// The static evaluation of `board`, the position at `ply`.
    fn evaluate(&mut self, board: &Position, ply: usize) -> Score {
        match self.network_mut() {
            Some(nnue) => nnue.evaluate(ply, board),
            None => eval::evaluate(board),
        }
    }

    /// Ahead of `board.do_move(mv)` at `ply`, every time.
    fn before_move(&mut self, ply: usize, board: &Position, mv: Move) {
        if let Some(nnue) = self.network_mut() {
            nnue.before_move(ply, board, mv);
        }
    }

    /// Ahead of `board.do_null_move()` at `ply`.
    fn before_pass(&mut self, ply: usize) {
        if let Some(nnue) = self.network_mut() {
            nnue.before_pass(ply);
        }
    }

    /// At every node below the root, before it evaluates, moves or passes.
    fn enter(&mut self, ply: usize, board: &Position) {
        if let Some(nnue) = self.network_mut() {
            nnue.enter(ply, board);
        }
    }

    /// Searches one child and negates, dispatching between the interior node
    /// and quiescence.
    ///
    /// The dispatch lives at the call site rather than at the top of
    /// [`Self::negamax`] for the counting convention's sake: one node per entry
    /// means each of the two must own its increment, and a `negamax` that
    /// turned round and called `qsearch` would count the node twice.
    ///
    /// ⚠️ **This check covers interior-node children; [`Self::qsearch`] carries
    /// the matching one for the quiescence recursion, which never passes
    /// through here.** Forgetting a `truncate` is a leak rather than a wrong
    /// answer — every ply reads its own base, so the search still plays
    /// correctly — and the parent frame's own `truncate` hides the evidence
    /// before a test can reach it, which is why the assertion is at the
    /// boundary rather than in a test.
    ///
    /// **It is also where 千日手 is decided.** Every caller pushes
    /// [`Self::path`] immediately before calling this, so the position asked
    /// about is the one just reached. Every child of the root and of an
    /// interior node is entered through here, **the depth-1 iteration's
    /// included** — that iteration dispatches straight into [`Self::qsearch`],
    /// so a check at the top of [`Self::negamax`] would leave the one search
    /// that always completes unable to see the move that loses the game.
    ///
    /// ⚠️ **Returning here keeps the verdict node's own key out of the table,
    /// and nothing more.** The caller takes the returned score as its `best`
    /// and stores *that* under a key with no path in it, so a later probe can
    /// hand back a repetition score for a position no repetition reached.
    #[inline]
    fn child(
        &mut self,
        board: &mut Position,
        window: Window,
        depth: Depth,
        ply: usize,
        budget: &Budget<'_>,
    ) -> Score {
        let given = self.buf.len();
        let given_path = self.path.len();

        if let Some(rep) = self.verdict() {
            // ⚠️ Nothing was searched at `ply`, so its line is whatever a
            // sibling left there. Without this the parent raises alpha and
            // `update_pv` grafts that stale tail on, publishing a variation
            // that runs past the end of the game.
            self.stack[ply].pv.clear();
            // `rep` is from the side to move at the child, like every other
            // score crossing this seam.
            return -rep.score();
        }

        let score = if depth > 0 && ply < MAX_PLY {
            -self.negamax(board, -window, depth, ply, budget)
        } else {
            -self.qsearch(board, -window, 0, ply, budget)
        };
        debug_assert_eq!(
            self.buf.len(),
            given,
            "a child left {} moves in the buffer",
            self.buf.len() - given
        );
        debug_assert_eq!(
            self.path.len(),
            given_path,
            "a child left the repetition path unbalanced"
        );
        score
    }

    /// An interior node. Not called `search`, because [`Searcher::search`] is
    /// the trait method on this same type.
    fn negamax(
        &mut self,
        board: &mut Position,
        mut window: Window,
        depth: Depth,
        ply: usize,
        budget: &Budget<'_>,
    ) -> Score {
        // Above every early return: one node per entry, including a node that
        // turns straight round. `bench` freezes these counts.
        self.nodes += 1;
        self.stack[ply].pv.clear();
        self.seldepth = self.seldepth.max(ply);

        // `child` dispatches everything else to `qsearch`, so arriving here at
        // all means there is a ply to sit at and a depth left to spend.
        debug_assert!(depth > 0 && ply < MAX_PLY);
        // ⚠️ **`crate::extension`'s bound, with the root's own move spending
        // a ply.** Nothing else checks the in-check exemption where it is
        // applied.
        debug_assert!(
            2 * depth + ply as Depth <= 2 * self.iteration,
            "an interior line outran twice its iteration's depth"
        );

        if self.stopped {
            return Score::ZERO;
        }
        if self.polls() && budget.expired(self.nodes, &self.clock) {
            self.stopped = true;
            return Score::ZERO;
        }

        // Kept for the store on the way out, because the loop below moves the
        // window's alpha and the bound is decided by comparing the two.
        let entry_alpha = window.alpha;
        let key = board.key();
        let hit = self.tt.probe(key, ply);
        if let Some(hit) = hit
            && hit.depth >= depth
            && cuts(&hit, &window)
        {
            return hit.score;
        }
        self.enter(ply, board);

        // Whether *this* node's side to move is in check, for the pass, the
        // reduction, the extension and futility below. ⚠️ **Read off the path rather than
        // from the board**: every way into this function pushes the node's own
        // entry first, so the answer is already computed and paid for.
        // ⚠️ **Checked by key**, so a path whose top is another position costs
        // a fresh answer rather than handing over that position's.
        let in_check = match self.path.last() {
            Some(entry) if entry.key == key => entry.in_check,
            _ => board.in_check(),
        };
        debug_assert_eq!(
            self.path.last().map(|entry| entry.key),
            Some(key),
            "the top of the repetition path is not this node"
        );

        // One static evaluation per node at most, for whichever of the pass
        // and futility asks first.
        let mut evaluation = None;
        let mut evaluate = |searcher: &mut Self, board: &Position| {
            *evaluation.get_or_insert_with(|| searcher.evaluate(board, ply))
        };

        // Before the moves are generated, which is most of what a pass saves.
        // ⚠️ **So it cannot see a position with no legal move**, which is
        // lost in shogi whether or not it is in check.
        let scout = window.beta.get() - window.alpha.get() == 1;
        let after_pass = self.reached_by_pass();
        #[cfg(test)]
        if after_pass
            && null::may_pass(false, depth, scout, in_check, window.beta, || {
                evaluate(self, board)
            })
        {
            self.passes_refused += 1;
        }
        if null::may_pass(after_pass, depth, scout, in_check, window.beta, || {
            evaluate(self, board)
        }) {
            let score = self.pass(board, window, depth, ply, budget);
            if self.stopped {
                return Score::ZERO;
            }
            if score >= window.beta {
                let score = null::cut(score, window.beta);
                // ⚠️ **Filed at the node's own depth, though a pass established
                // it on a shallower search**, so a later probe may cut on it
                // where no pass is allowed. It errs high, the opposite way to
                // a reduced fail-low.
                self.tt.store(key, ply, depth, Bound::Lower, score, None);
                return score;
            }
        }

        let base = self.buf.generate(board);
        if self.buf.len() == base {
            // Shogi has no stalemate, so no legal move is mate — no `in_check`
            // call needed. Distance is from the search root, not the remaining
            // depth, so a mate score means the same in every iteration.
            return Score::mated_in(ply);
        }

        // ⚠️ **Membership in the list this node generated is the legality
        // check**, and the only one: a key collision hands back a move from
        // another position, and shunsai's `do_move` validates nothing.
        let mut order_from = base;
        if let Some(mv) = hit.and_then(|hit| hit.mv)
            && let Some(index) = (base..self.buf.len()).find(|&i| self.buf.get(i) == mv)
        {
            self.buf.swap(base, index);
            order_from = base + 1;
        }
        // ⚠️ **From `order_from`, so the transposition move keeps the front it
        // was just given.** Ordering the whole range instead would hand that
        // front to whichever capture wins most, which is the cheaper answer to
        // a question the table has already answered better.
        let quiets_from = self.buf.order_captures(order_from, board);
        // After the captures: a killer is a quiet move, and a capture that
        // wins material is the better guess before anything a sibling refuted.
        // ⚠️ **`base` is not an alternative that can simply be tried here** —
        // `order_killers` rotates its find to `from`, so from `base` a killer
        // displaces the transposition move, which is the demotion the ⚠️ above
        // forbids and which `the_transposition_move_is_searched_first` catches.
        // ⚠️ **Before the killers, not after** — `order_history` says why.
        self.buf.order_history(quiets_from, board, &self.history);
        self.buf.order_killers(quiets_from, self.stack[ply].killers);

        // Evaluated once, at the first quiet move: a node that cuts off on its
        // transposition move or a capture never pays for it.
        let mut futility_bound = None;

        let mut best = -Score::INFINITE;
        // Only a move that raised alpha, because only such a move was proved
        // better than something. A fail-low node offers none, and offering the
        // least bad of a losing set would fill the table with noise.
        let mut best_move = None;
        for i in base..self.buf.len() {
            let mv = self.buf.get(i);
            let quiet = self.buf.is_quiet(i, quiets_from);
            let bound = if quiet {
                *futility_bound.get_or_insert_with(|| {
                    futility::bound(depth, self.evaluator(), in_check, || evaluate(self, board))
                })
            } else {
                None
            };
            self.before_move(ply, board, mv);
            let undo = board.do_move(mv);
            // The entry about to be pushed is the *child's*, so its `in_check`
            // is whether `mv` gave check — the other thing the reduction, the
            // extension and futility need, and the other one the push has
            // already paid for.
            let entry = HistoryEntry::of(board);
            let gives_check = entry.in_check;
            self.path.push(entry);
            // ⚠️ **A skipped move never reaches `child`, so 千日手 is asked
            // here instead, and only below zero.** Neither this node nor its
            // child is in check, so a draw is the one verdict a skipped move
            // can hide, and a draw outranks the bound only when that is
            // negative.
            if let Some(bound) = bound
                && futility::prunes(bound, window.alpha, gives_check)
                && (bound >= Score::ZERO || self.verdict().is_none())
            {
                self.path.pop();
                board.undo_move(mv, undo);
                // What the move is taken to score at most, which keeps a node
                // that had moves from returning `-INFINITE`. ⚠️ The table files
                // it as an upper bound all the same, and a margin that was too
                // small makes that bound too low: the pessimistic direction, as
                // a reduced fail-low errs.
                best = best.max(bound);
                continue;
            }
            // The first move of the list takes the node's own window; every
            // move behind it is scouted, and widens back only by proving it
            // deserves to.
            let scouted = i > base;
            let probe = if scouted {
                Window::scout(window.alpha)
            } else {
                window
            };
            // What every search of `mv` below runs at, the reduced one aside.
            let full = depth - 1 + extension::extension(gives_check, in_check);
            let taken = reduction::reduction(depth, i - base, quiet, gives_check, in_check);
            // ⚠️ **Two of the exemptions are wired by the arguments above, and
            // passing the wrong one makes the tree smaller**, which no node-count
            // ceiling can see. These restate them against this node's own values.
            debug_assert!(taken == 0 || !in_check, "an evasion was reduced");
            debug_assert!(
                taken == 0 || i - base >= reduction::MIN_PLAYED,
                "a move at the front of its node's list was reduced"
            );
            let mut score = self.child(board, probe, full - taken, ply + 1, budget);
            // ⚠️ **A reduced score may raise alpha only after a full-depth
            // search agrees with it.** The saving is in the moves that stay
            // below alpha; believing one that does not is how a reduction
            // becomes a wrong answer instead of a cheaper one. A cutoff needs
            // `score >= window.beta` and this node's beta is above its alpha,
            // so a score that could cut has already been searched again here —
            // every cutoff below came from a search at this node's own depth,
            // which is what `remember_cutoff` records.
            //
            // ⚠️ **It does not make the stored bound exact, and is not trying
            // to.** A reduced score at or below alpha is never re-searched, yet
            // still reaches `best` and so the `Bound::Upper` or `Bound::Exact`
            // this node stores under its *own* depth — a bound the search below
            // it did not establish. That is the accepted imprecision every
            // reduction carries, in the same family as the repetition verdict
            // reaching the table through a parent.
            if taken > 0 && !self.stopped && score > window.alpha {
                score = self.child(board, probe, full, ply + 1, budget);
            }
            // ⚠️ **A scout answers where a score is, not what it is**, so one
            // that landed inside this node's window is searched again on that
            // window before it may raise alpha. A scout at or past `beta` is a
            // lower bound that proves the fail-high, and needs no second
            // search — and a node whose own window is already a scout's finds
            // this condition empty, which is what keeps a scout from
            // re-searching itself.
            if scouted && !self.stopped && score > window.alpha && score < window.beta {
                score = self.child(board, window, full, ply + 1, budget);
            }
            // Both of these come before every `break` below, without exception.
            self.path.pop();
            board.undo_move(mv, undo);

            if self.stopped {
                break;
            }
            if score > best {
                best = score;
                if score > window.alpha {
                    window.alpha = score;
                    best_move = Some(mv);
                    self.update_pv(ply, mv);
                    if window.alpha >= window.beta {
                        // `board` is back to this node's own position, which
                        // is the one that decides whether `mv` took anything.
                        self.remember_cutoff(ply, depth, board, mv);
                        break;
                    }
                }
            }
        }
        self.buf.truncate(base);
        // The board half of the same balance the `truncate` above enforces for
        // the move buffer. ⚠️ Only `key` — an `Undo` replayed against the wrong
        // move restores `undo.key` verbatim, so a corrupt board can still carry
        // a right-looking key; this catches a *missing* or *extra* unmake, which
        // is what an early return added below the `do_move` would produce.
        debug_assert_eq!(board.key(), key, "the node loop left the board unbalanced");
        debug_assert!(
            self.stopped || best > -Score::INFINITE,
            "a node with moves to play came back with no score"
        );

        // ⚠️ **Nothing is stored from an abandoned search**, and not because
        // `best` is a placeholder — the `break` above discards those. It is that
        // `best` is then the maximum over a *prefix* of the list, so every bound
        // below would be false, and the entry outlives the search that made it.
        if !self.stopped {
            // A node searched on a scout's window reaches only the first and
            // last arms, and needs no guard to: raising alpha there lands at or
            // past beta, so the loop broke on the cutoff and `best` is at least
            // beta. **An exact score is a thing a one-point window cannot see**,
            // and the arms already say so.
            let bound = if best >= window.beta {
                Bound::Lower
            } else if window.alpha > entry_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            self.tt.store(key, ply, depth, bound, best, best_move);
        }
        best
    }

    /// Plays the exchanges out, so that no evaluation is ever taken in the
    /// middle of one.
    ///
    /// Without this a fixed-depth material search believes whatever the last
    /// ply happened to leave on the board — the horizon effect.
    ///
    /// **Out of check it searches captures and nothing else, deliberately
    /// unpruned**; in check it searches every evasion, captures first. ⚠️ It
    /// is therefore blind to と金作り, a large material event.
    ///
    /// ⚠️ **Two imprecisions kept, and neither is confined to one branch.**
    ///
    /// * A node **not in check** never claims mate, cutoff or not. It only ever
    ///   generates captures, so an empty list means "no capture" and cannot be
    ///   told from "no legal move" — and the stand-pat β cutoff does not even
    ///   generate.
    /// * A node **in check** past [`QS_MAX_CHECK_PLIES`] evaluates without
    ///   generating either. That is the known lie [`QS_MAX_CHECK_PLIES`]'s own
    ///   doc admits, and it fires far more often than the first.
    ///
    /// Both are the depth-zero imprecision narrowed, not removed.
    fn qsearch(
        &mut self,
        board: &mut Position,
        mut window: Window,
        depth: Depth,
        ply: usize,
        budget: &Budget<'_>,
    ) -> Score {
        // Same convention and same position as `negamax`: one node per entry.
        self.nodes += 1;
        self.stack[ply].pv.clear();
        self.seldepth = self.seldepth.max(ply);

        if self.stopped {
            return Score::ZERO;
        }
        if self.polls() && budget.expired(self.nodes, &self.clock) {
            self.stopped = true;
            return Score::ZERO;
        }

        self.enter(ply, board);

        // The same ply bound as `negamax`'s, not one short: both index `pv`
        // with the same counter and must agree where the stack ends. A backstop
        // rather than the working bound.
        if ply >= MAX_PLY {
            return self.evaluate(board, ply);
        }

        let in_check = board.in_check();
        if in_check && depth <= -QS_MAX_CHECK_PLIES {
            return self.evaluate(board, ply);
        }

        let base;
        let mut best;
        if in_check {
            // No stand-pat while in check: declining a check is not a legal
            // option, so a score assuming we could is a claim about a position
            // that does not exist. Generation is shunsai's full legal walk,
            // which restricts itself to evasions here, so an empty list means
            // mate exactly as it does at an interior node.
            base = self.buf.generate(board);
            if self.buf.len() == base {
                self.buf.truncate(base);
                return Score::mated_in(ply);
            }
            best = -Score::INFINITE;
        } else {
            // Standing pat assumes the side to move has *some* move worth at
            // least the static evaluation. An assumption, not a theorem: false
            // in zugzwang, which drops make effectively absent in shogi, and
            // false when every legal move is a capture, which is rare enough to
            // live with. It is also why a node not in check never claims mate —
            // it did not generate every move, so it does not know.
            let stand_pat = self.evaluate(board, ply);
            if stand_pat >= window.beta {
                return stand_pat;
            }
            if stand_pat > window.alpha {
                window.alpha = stand_pat;
            }
            best = stand_pat;
            base = self.buf.generate_captures(board);
        }
        // Both branches: the evasion list holds captures too, and they are
        // still the moves worth trying first.
        self.buf.order_captures(base, board);

        // The board this node must be handed back in; see the twin in `negamax`.
        let key = board.key();
        for i in base..self.buf.len() {
            let mv = self.buf.get(i);
            self.before_move(ply, board, mv);
            let undo = board.do_move(mv);
            // `depth` counts checked plies only, so a capture chain never runs
            // the counter down and terminates on material instead.
            let given = self.buf.len();
            let score = -self.qsearch(
                board,
                -window,
                depth - Depth::from(in_check),
                ply + 1,
                budget,
            );
            // The `child`-side twin of this assertion cannot see the
            // qsearch->qsearch recursion, so it needs its own.
            debug_assert_eq!(self.buf.len(), given, "a quiescence child leaked moves");
            board.undo_move(mv, undo);

            if self.stopped {
                break;
            }
            if score > best {
                best = score;
                if score > window.alpha {
                    window.alpha = score;
                    self.update_pv(ply, mv);
                    if window.alpha >= window.beta {
                        break;
                    }
                }
            }
        }
        self.buf.truncate(base);
        debug_assert_eq!(
            board.key(),
            key,
            "a quiescence node left the board unbalanced"
        );
        best
    }

    /// Records that `mv` cut this node off, unless it takes something — as a
    /// killer at `ply`, and in the history table.
    ///
    /// **One function for the two, because the quiet test above them is one
    /// [`ordering::capture_key`] call**, and both heuristics rank quiet moves
    /// only: a capture is ordered by what it wins, and neither table would
    /// ever be looked up for one.
    ///
    /// The killers go newest first, and a repeat of the newest is not
    /// re-recorded: it would push the only other killer out and leave the ply
    /// with one.
    fn remember_cutoff(&mut self, ply: usize, depth: Depth, board: &Position, mv: Move) {
        if ordering::capture_key(board, mv).is_some() {
            return;
        }
        self.history.record(board, mv, depth);
        let killers = &mut self.stack[ply].killers;
        if killers[0] != Some(mv) {
            killers[1] = killers[0];
            killers[0] = Some(mv);
        }
    }

    /// Records `mv` as the best move at `ply`, followed by the line below it.
    ///
    /// `split_at_mut` is the answer to needing `stack[ply]` and `stack[ply + 1]` at
    /// once. The copy runs only when alpha is raised, not per node.
    fn update_pv(&mut self, ply: usize, mv: Move) {
        let (head, tail) = self.stack.split_at_mut(ply + 1);
        let line = &mut head[ply].pv;
        line.clear();
        line.push(mv);
        line.extend_from_slice(&tail[0].pv);
    }

    /// Holds an answer back for as long as `go infinite` says to.
    ///
    /// `infinite` is about when a search stops *searching* — the searcher's own
    /// business, which is why `resign` and `win` come through here too. `ponder` is
    /// about when an answer may be *sent*, and the driver holds that rule on
    /// every searcher's behalf (see `search::worker`).
    fn finish(&self, job: &SearchJob, best: BestMove) -> BestMove {
        while job.limits.infinite && !job.signals.stopped() && !job.signals.ponder_hit() {
            job.signals.wait_until_signalled();
        }
        best
    }
}

impl Default for NegamaxSearcher<RealClock> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: Clock> Searcher for NegamaxSearcher<C> {
    fn search(&mut self, job: &SearchJob, out: &dyn InfoSink) -> BestMove {
        let started = self.clock.now();
        let budget = Budget::new(
            &job.limits,
            &job.signals,
            started,
            job.game.side_to_move(),
            self.margin,
        );
        let mut board = job.game.search_board();

        self.nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.completed = None;
        // Ages the table, so entries from the previous `go` still answer
        // probes but lose every replacement contest against this search's own
        // — or empties it, when a new network left it stale. ⚠️ After
        // `started`, so the emptying is charged to this `go`.
        self.tt.new_search();
        // Not redundant with the per-ply truncation: a panic caught by
        // `search::worker` unwinds past every one of those, and the worker
        // keeps this searcher for the next `go`.
        self.buf.clear();
        for entry in &mut self.stack {
            entry.pv.clear();
            entry.killers = [None; 2];
        }
        self.history.clear();

        // The game's own history is the front of the search's path — 千日手
        // counts positions reached in the game, not positions visited in the
        // tree, and a game repetition's earlier occurrences are behind the root
        // rather than inside the tree. Reserved past the seed so a deep line
        // cannot reallocate mid-search.
        self.path.clear();
        self.path.extend_from_slice(job.game.history());
        self.path.reserve(MAX_PLY);
        self.pass_floor = 0;

        self.root_moves.clear();

        // 入玉宣言 is taken in place of a move, so it is settled before one is
        // looked for: a declarable position with no legal move is a win, not a
        // resignation, and `a_declarable_position_wins_before_a_move_is_sought`
        // is what holds the order.
        //
        // ⚠️ **Root only.** Scoring a declarable position inside the tree would
        // change what the search explores.
        if declaration::can_declare(&board) {
            return self.finish(job, BestMove::Win);
        }

        let root_moves = &mut self.root_moves;
        let _ = board.generate_moves(|set| {
            root_moves.extend(set);
            ControlFlow::Continue(())
        });
        if self.root_moves.is_empty() {
            return self.finish(job, BestMove::Resign);
        }
        if let Some(nnue) = &mut self.nnue {
            nnue.start(&board);
        }

        // Seeded so every path out of the loop has a legal move to report.
        // ⚠️ Which move this is, is shunsai's unspecified generation order —
        // nothing may depend on it.
        let mut best = self.root_moves[0];

        // What the first iteration's first root move runs against, so the
        // answer is a move the search looked at rather than the seed. `stop`
        // still gets through.
        let relief = budget.without_limits();

        // Stays 0 until an iteration gets all the way through the root list —
        // see `BestMove::Play`'s field for what a caller may conclude from it.
        let mut completed_depth: Depth = 0;

        for depth in 1..=budget.max_depth {
            // Per-iteration, unlike `self.nodes` — see the field's doc.
            self.seldepth = 0;

            // Which iteration is the first stays this loop's business — see
            // `negamax_root`, which is told rather than deducing it.
            let first_move = (depth == 1).then_some(&relief);
            let Some(score) =
                self.negamax_root(&mut board, Window::open(), depth, &budget, first_move)
            else {
                break;
            };
            // `negamax_root` leaves its root loop early on `self.stopped` and
            // on nothing else, and `self.stopped` is sticky for the whole
            // search — so a return through it with the flag still clear means
            // every root move was searched at this depth.
            if !self.stopped {
                completed_depth = depth;
                self.completed = Some((self.stack[0].pv[0], score));
            }
            // ⚠️ Taking the answer from a *partial* iteration is safe for
            // exactly one reason: the root list was re-seeded below with the
            // last iteration's move, so everything this iteration finished was
            // compared against it at this depth. The `score` beside it is
            // weaker than the move — over a prefix of the root list it is a
            // lower bound, not the iteration's value — and USI has no way to
            // say so.
            best = self.stack[0].pv[0];
            out.info(
                &SearchInfo {
                    depth,
                    seldepth: self.seldepth,
                    score,
                    nodes: self.nodes,
                    hashfull: self.tt.hashfull(),
                    elapsed: self.clock.now().saturating_sub(started),
                    pv: &self.stack[0].pv,
                }
                .to_string(),
            );

            // The next iteration starts from this one's answer, which is what
            // makes the partial-iteration read above safe. Root-only.
            if let Some(index) = self.root_moves.iter().position(|mv| *mv == best) {
                self.root_moves.swap(0, index);
            }

            // ⚠️ **A mate ends the deepening only once its distance is within
            // the iteration's depth.** An iteration sees further than its depth
            // along checks and less far along reduced moves, so a mate it
            // announces can be longer than one a later iteration finds. It is
            // still no proof of the shortest: a reduced move can hide one.
            let settled = score.mate_plies().is_some_and(|plies| plies.abs() <= depth);
            if settled || self.stopped || budget.expired(self.nodes, &self.clock) {
                break;
            }
        }

        self.finish(
            job,
            BestMove::Play {
                mv: best,
                ponder: None,
                completed_depth,
            },
        )
    }

    fn new_game(&mut self) {
        self.tt.clear();
    }

    /// ⚠️ **Says so when the table is not the size that was asked for**, which
    /// happens both by rounding (`key & mask` needs a power of two) and by the
    /// allocator refusing. A declared option is a promise, and an engine
    /// running on a quarter of the memory its operator configured, silently, is
    /// how an SPRT result stops meaning anything.
    fn set_hash_mb(&mut self, mb: usize) {
        self.tt.resize(mb);
        let got = self.tt.mib();
        if got != mb {
            eprintln!("rinsai: USI_Hash {mb} MiB is not available; using {got} MiB");
        }
    }

    fn set_delivery_margin(&mut self, margin: Duration) {
        self.margin = margin;
    }

    fn set_network(&mut self, network: Option<Arc<Network>>) {
        self.nnue = network.map(Nnue::new);
        self.tt.mark_stale();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::Duration;

    use rinsai_nnue::testing::{Raw, Rng, SIMD_SHAPE};
    use shogi_core::{Hand, ToUsi};

    use super::*;
    use crate::game::Game;
    use crate::moves::is_legal;
    use crate::search::{SearchSignals, SilentSink};

    /// An [`InfoSink`] a test can read back.
    #[derive(Default)]
    struct Lines(Mutex<Vec<String>>);

    impl InfoSink for Lines {
        fn info(&self, line: &str) {
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(line.to_owned());
        }
    }

    impl Lines {
        fn take(&self) -> Vec<String> {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
    }

    fn game(args: &str) -> Game {
        Game::from_usi_position(args).expect("the fixture parses")
    }

    /// **Never [`NegamaxSearcher::new`] in a test.** It allocates
    /// [`DEFAULT_HASH_MB`] MiB, and the suite builds a searcher per `run` — of
    /// which one test can make several. One MiB is the smallest `USI_Hash`
    /// admits, so it is also the size the engine has to work at.
    fn searcher() -> NegamaxSearcher {
        NegamaxSearcher::with_hash_mb(1)
    }

    /// A clock that advances one `step` every time it is read.
    ///
    /// **Reads, not work**, which is what makes a budget test deterministic
    /// where a wall clock cannot be: a search under it expires after a fixed
    /// number of polls, at the same depth on any machine. Which depth follows
    /// from the tree and has to be checked against a run, not reasoned about.
    #[derive(Debug)]
    struct TickClock {
        step: Duration,
        reads: AtomicU64,
    }

    impl TickClock {
        fn new(step: Duration) -> Self {
            Self {
                step,
                reads: AtomicU64::new(0),
            }
        }

        fn reads(&self) -> u64 {
            self.reads.load(Ordering::Relaxed)
        }
    }

    impl Clock for TickClock {
        fn now(&self) -> Duration {
            self.step
                * u32::try_from(self.reads.fetch_add(1, Ordering::Relaxed)).unwrap_or(u32::MAX)
        }
    }

    fn ticking(step: Duration) -> NegamaxSearcher<TickClock> {
        NegamaxSearcher::with_clock(1, TickClock::new(step))
    }

    fn job(game: Game, limits: Limits) -> SearchJob {
        SearchJob {
            id: 0,
            game,
            limits,
            signals: Arc::new(SearchSignals::new()),
        }
    }

    fn depth(depth: u32) -> Limits {
        Limits {
            depth: Some(depth),
            ..Limits::default()
        }
    }

    fn run(args: &str, limits: Limits) -> (BestMove, Vec<String>) {
        let sink = Lines::default();
        let best = searcher().search(&job(game(args), limits), &sink);
        (best, sink.take())
    }

    /// The value of `name` in an `info` line, as a number.
    fn field(line: &str, name: &str) -> i64 {
        let mut tokens = line.split_whitespace();
        while let Some(token) = tokens.next() {
            if token == name {
                return tokens
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| panic!("`{name}` has no number in {line:?}"));
            }
        }
        panic!("no `{name}` in {line:?}");
    }

    /// The moves after ` pv `, as USI tokens.
    fn pv_of(line: &str) -> Vec<&str> {
        line.split(" pv ")
            .nth(1)
            .map(|tail| tail.split_whitespace().collect())
            .unwrap_or_default()
    }

    /// The mate-in-1..5 suite's board, with White's hand left to the caller.
    ///
    /// The White king is alone on 1a. Three Black knights cover its three
    /// flight squares — 3c covers 2a, 3d covers 2b, 2d covers 1b — and a Black
    /// lance waits on 1i behind a White pawn on 1f. `1i1f` takes the pawn and
    /// checks down the file; the king cannot move, cannot capture and has no
    /// piece on the board to interpose, so White's every legal reply is a drop
    /// onto 1b–1e. The lance takes the dropped piece, checking again from one
    /// square nearer, until White runs out and the lance reaches 1b — where the
    /// knight on 2d is what stops the king taking it.
    ///
    /// So **one pawn in White's hand is one more move of mate**, which is what
    /// makes this a suite over *distances* rather than five unrelated
    /// positions.
    ///
    /// **The interposing pieces are pawns, and that is load-bearing rather
    /// than arbitrary.** Black captures whatever it interposes and may drop it
    /// straight back — and a gold or a silver dropped on 1b is mate on the
    /// spot, so with any other piece the ladder collapses to a shorter mate and
    /// the distances stop being the ones the suite is named for. A *pawn*
    /// dropped there would be 打ち歩詰め and is illegal, which is the one shogi
    /// rule that makes a ladder like this hold its length. Verified rather than
    /// argued: built with golds first, it answered mate 5 where mate 9 was
    /// intended.
    ///
    /// **It is one geometry with a parameter**, so it establishes that the
    /// search reports mate distances correctly and proves them, and it
    /// establishes nothing about the variety of mating *shapes*.
    /// `finds_the_mate_in_one`'s 頭金 is a drop mate and the only other shape
    /// here; the movegen that decides the rest is shunsai's, and differentially
    /// tested there.
    const MATE_LADDER: &str = "sfen 8k/9/6N2/6NN1/9/8p/9/9/K7L b";

    /// Mate in `plies` plies, reported and proved.
    ///
    /// Proving it is the second half and the one that can fail quietly: the
    /// line is replayed into a game the test builds itself and the final
    /// position must have no legal move. Naming a move instead would be
    /// asserting shunsai's unspecified generation order.
    fn assert_mate_in(args: &str, plies: i64) {
        let (_, lines) = run(args, depth(u32::try_from(plies).expect("a short mate")));
        let last = lines.last().expect("the search reported something");
        assert_eq!(field(last, "mate"), plies, "{last}");
        assert_mate_is_real(args, last, plies);
    }

    /// Two plies on from the drop-heavy middlegame, reached by rinsai's own
    /// search: **root move 0's subtree outlasts a poll interval here**, and
    /// the three tests below cannot fail without that. What says so when it
    /// stops holding is [`assert_the_relief_spans_a_poll`].
    const RELIEF_FIXTURE: &str = "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL \
                                  w RGgsn5p 1 moves N*3b R*6g";

    /// How far the relief carries a search under the tightest limit there is.
    /// **Not root move 0's subtree exactly**: a poll fires only at an exact
    /// multiple of [`POLL_INTERVAL_NODES`], so the root moves after it run on
    /// until one of them lands on the next multiple, and this is that
    /// rounded-up figure.
    fn relieved_nodes() -> i64 {
        let (_, lines) = run(
            RELIEF_FIXTURE,
            Limits {
                depth: Some(64),
                nodes: Some(1),
                ..Limits::default()
            },
        );
        field(lines.last().expect("an iteration finished"), "nodes")
    }

    /// The property [`RELIEF_FIXTURE`] is chosen for.
    ///
    /// Sabotage: give root move 0 `budget` rather than `first_move` and all
    /// three tests fail on this path. ⚠️ The panic is [`relieved_nodes`]'s
    /// `expect`, not the assertion below: under that mutation the search
    /// publishes no line at all, so this helper's own message never prints.
    fn assert_the_relief_spans_a_poll() {
        let relieved = relieved_nodes();
        assert!(
            relieved > i64::try_from(POLL_INTERVAL_NODES).expect("fits"),
            "root move 0 is too cheap to poll inside: {relieved}"
        );
    }

    /// The proving half: `line`'s principal variation is `plies` long, playable
    /// from `args`, and ends with the loser having no move.
    ///
    /// Naming a move instead would be asserting shunsai's unspecified
    /// generation order.
    fn assert_mate_is_real(args: &str, line: &str, plies: i64) {
        let pv = pv_of(line);
        assert_eq!(i64::try_from(pv.len()).expect("short pv"), plies, "{line}");

        let mut replay = game(args);
        for token in pv {
            replay
                .push_usi_move(token)
                .unwrap_or_else(|e| panic!("the reported pv is not playable: {e}"));
        }
        assert!(
            !replay.position().has_legal_moves(),
            "the line the search called mate leaves legal moves: {line}"
        );
    }

    /// A mate at every distance from one move to five, each proved by replay.
    ///
    /// **The distance is asserted, not merely reported.**
    ///
    /// Sabotage: score a mated node `Score::mated_in(0)` rather than
    /// `mated_in(ply)` **in [`Self::qsearch`]** — the **first** row fails, on
    /// `mate 0` where 1 was expected, and the loop stops there. The same
    /// mutation in [`Self::negamax`] reddens this too;
    /// [`a_mate_by_a_drop_at_the_horizon_is_scored_by_an_interior_node`] is
    /// the test that names it.
    #[test]
    fn finds_a_mate_at_every_distance_from_one_to_five() {
        for (moves, hand) in [(1, "-"), (2, "p"), (3, "2p"), (4, "3p"), (5, "4p")] {
            let args = format!("{MATE_LADDER} {hand} 1");
            assert!(
                !game(&args).in_check(),
                "the attacker, not the defender, is to move at the root"
            );
            assert_mate_in(&args, 2 * moves - 1);
        }
    }

    /// A mate given by checks alone is announced by an iteration shallower
    /// than the line, because the checks the interior plays are searched a ply
    /// deeper.
    ///
    /// **Two properties make it able to fail, and both are asserted.** Every
    /// attacking move of the ladder checks, which the replay checks. And
    /// quiescence must not reach the mate from depth 5 on its own: it sees this
    /// ladder's mate at most `2 * QS_MAX_CHECK_PLIES - 1` plies past the
    /// horizon, measured at caps of two and three.
    ///
    /// Sabotage: make `extension` return 0 and depth 5 reports `cp 2375`
    /// instead of the mate.
    ///
    /// **It is also what catches a scouted move being believed without being
    /// searched again on the node's own window.** Dropping that search
    /// announces `mate 9` behind a seven-move line, and
    /// [`assert_mate_is_real`]'s length check is what says so: a scout answers
    /// which side of alpha a score is on and leaves no line behind it.
    /// [`a_published_line_is_as_long_as_the_depth_it_claims`] and
    /// [`a_mate_ends_the_deepening_only_once_its_depth_covers_it`] fire on the
    /// same mutation.
    #[test]
    fn a_mate_by_checks_alone_is_found_short_of_its_length() {
        const PLIES: i64 = 9;
        const DEPTH: i64 = 5;
        assert!(
            PLIES > DEPTH + 2 * i64::from(QS_MAX_CHECK_PLIES) - 1,
            "quiescence reaches this mate from depth {DEPTH} on its own"
        );
        let args = format!("{MATE_LADDER} 4p 1");
        let (_, lines) = run(&args, depth(5));
        let last = lines.last().expect("the search reported something");
        assert!(last.contains(" score mate "), "no mate at depth 5: {last}");
        assert_eq!(field(last, "mate"), PLIES, "{last}");
        assert_mate_is_real(&args, last, PLIES);

        let mut replay = game(&args);
        for (i, token) in pv_of(last).into_iter().enumerate() {
            replay
                .push_usi_move(token)
                .unwrap_or_else(|e| panic!("the pv is not playable: {e}"));
            if i % 2 == 0 {
                assert!(replay.in_check(), "move {i} does not check: {last}");
            }
        }
    }

    /// A mate ends the deepening only once an iteration's depth covers it, for
    /// the side mating and for the side being mated alike.
    ///
    /// **The fixtures are what make it able to fail, and the property is
    /// asserted**: each has an iteration announce a mate longer than its own
    /// depth. For the side mating, a later iteration then finds a shorter mate
    /// — late-move reduction hides it at depth 5 — and that is the one
    /// announced.
    ///
    /// Sabotage: break the deepening loop on `score.is_mate()` and the first
    /// row announces `mate 7` at depth 5; drop the `abs()` and the second stops
    /// at depth 3 on `mate -8`.
    #[test]
    fn a_mate_ends_the_deepening_only_once_its_depth_covers_it() {
        const MATING: &str = "sfen k8/3S4l/9/9/9/9/9/9/K8 b BB 1";
        for (args, plies) in [(MATING, 5), ("sfen 8k/9/6N2/6NN1/9/8L/9/9/K8 w P4p 2", -8)] {
            let (_, lines) = run(args, depth(8));
            assert!(
                lines.iter().any(|line| line.contains(" score mate ")
                    && field(line, "mate").abs() > field(line, "depth")),
                "no iteration announced a mate beyond its depth: {lines:?}"
            );
            let last = lines.last().expect("the search reported something");
            assert_eq!(field(last, "mate"), plies, "{last}");
            assert!(field(last, "depth") >= plies.abs(), "{last}");
            if plies > 0 {
                assert_mate_is_real(args, last, plies);
            }
        }
    }

    /// A mate delivered by a drop at the last interior ply is scored, and its
    /// line ended, by the interior node the extension makes of the mated
    /// position.
    ///
    /// **The fixture is what makes it able to fail**: the mating move is a
    /// drop by a side not in check, both asserted, so an interior node with
    /// one ply left played it — quiescence drops only to evade — and the
    /// extension hands its child to [`Self::negamax`] rather than to
    /// quiescence.
    ///
    /// Sabotage, both red here: score [`Self::negamax`]'s mated node
    /// `mated_in(0)` and this announces `mate 0`; drop its
    /// `stack[ply].pv.clear()` and the line carries a move after the mate.
    #[test]
    fn a_mate_by_a_drop_at_the_horizon_is_scored_by_an_interior_node() {
        const PLIES: i64 = 3;
        let args = "sfen 8k/9/9/7Gg/9/9/9/9/K8 b 2G 1";
        let (_, lines) = run(args, depth(3));
        let last = lines.last().expect("the search reported something");
        assert_eq!(field(last, "mate"), PLIES, "{last}");
        assert_mate_is_real(args, last, PLIES);
        let pv = pv_of(last);
        let (mating, before) = pv.split_last().expect("a mate has a move");
        assert!(
            mating.contains('*'),
            "the mating move is not a drop: {last}"
        );
        let mut replay = game(args);
        for token in before {
            replay
                .push_usi_move(token)
                .unwrap_or_else(|e| panic!("the pv is not playable: {e}"));
        }
        assert!(!replay.in_check(), "the mating side was in check: {last}");
    }

    /// A check answered by a check is not extended.
    ///
    /// ⚠️ **What goes red is the `debug_assert!` in [`Self::negamax`], not an
    /// assertion here**, so a release build of this test catches nothing.
    ///
    /// **The fixture and the depth are what make it able to fail.** The root
    /// extends nothing, so a line starts a ply inside the bound, and only a
    /// check answered by a check after that ply is spent crosses it. Three
    /// checks in a row from the root are such a line, and one is asserted to
    /// exist here. Under the sabotage below depth 2 stays green and depth 3
    /// does not.
    ///
    /// Sabotage: pass `false` for the node's own check at the extension's call
    /// site and the assertion fires here, and in no other test in this crate.
    #[test]
    fn a_check_answered_by_a_check_is_not_extended() {
        /// Whether `n` checks in a row can be played from `board`.
        fn checks_in_a_row(board: &mut Position, n: usize) -> bool {
            n == 0
                || board.legal_moves().into_iter().any(|mv| {
                    let undo = board.do_move(mv);
                    let more = board.in_check() && checks_in_a_row(board, n - 1);
                    board.undo_move(mv, undo);
                    more
                })
        }

        let args = "sfen 4k4/9/9/9/9/9/9/9/K8 b RBGSrbgs 1";
        assert!(
            checks_in_a_row(&mut game(args).search_board(), 3),
            "no line of three checks starts here"
        );

        let (_, lines) = run(args, depth(3));
        assert!(!lines.is_empty(), "the search reported nothing");
    }

    /// A four-fold repetition reached by shuffling a rook and a king, with
    /// Black a rook up and White to move. Every White move but one leaves it a
    /// rook down; the one returns to the position the root is the third
    /// occurrence of.
    ///
    /// **The rook is what makes the tests below able to fail.** On a
    /// material-equal shuffle — the initial position answers this description
    /// too — a draw score and the evaluation are both zero, and the assertions
    /// would hold with the verdict deleted. Each test asserts the imbalance
    /// before it asserts anything else.
    const SHUFFLE_TO_A_DRAW: &str = "sfen 4k4/9/9/9/R8/9/9/9/4K4 b - 1 moves \
         9e8e 5a4a 8e9e 4a5a 9e8e 5a4a 8e9e 4a5a 9e8e 5a4a 8e9e";

    /// The same shuffle one cycle short, so the returning move makes the
    /// *third* occurrence rather than the fourth.
    const SHUFFLE_ONE_CYCLE_SHORT: &str = "sfen 4k4/9/9/9/R8/9/9/9/4K4 b - 1 moves \
         9e8e 5a4a 8e9e 4a5a 9e8e 5a4a 8e9e";

    /// 連続王手: a Black rook checks the bare White king down a file, the king
    /// steps aside, the rook checks down the next file, the king steps back.
    ///
    /// White is to move, in check, and a rook down — and its evasion makes the
    /// fourth occurrence, so Black, who gave every check, loses. The root
    /// position of the game is the one the repetition returns to, which is why
    /// the history is a whole number of cycles and one longer than the two
    /// above.
    const PERPETUAL_CHECK: &str = "sfen 4k4/9/9/9/4R4/9/9/9/K8 w - 1 moves \
         5a4a 5e4e 4a5a 4e5e 5a4a 5e4e 4a5a 4e5e 5a4a 5e4e 4a5a 4e5e";

    /// [`PERPETUAL_CHECK`]'s root position on its own, with no history to
    /// repeat.
    const PERPETUAL_CHECK_ROOT: &str = "sfen 4k4/9/9/9/4R4/9/9/9/K8 w - 1";

    /// The score of the last `info` line, in centipawns.
    fn cp_of(lines: &[String]) -> i64 {
        field(lines.last().expect("the search reported something"), "cp")
    }

    /// 千日手 is four occurrences of one position, counted over the game's own
    /// history rather than only over the search's path — the fourth is three
    /// quarters behind the root here.
    ///
    /// Sabotage: delete the `self.verdict()` arm from `child` and depth 4
    /// reports `cp -1350`.
    #[test]
    fn the_fourth_occurrence_of_a_position_is_a_draw() {
        let fixture = game(SHUFFLE_TO_A_DRAW);
        assert!(
            eval::evaluate(fixture.position()) < Score::cp(-900),
            "the fixture must leave the side to move a rook down"
        );
        let (_, lines) = run(SHUFFLE_TO_A_DRAW, depth(4));
        assert_eq!(cp_of(&lines), 0, "{lines:?}");
    }

    /// The third occurrence is not the fourth, so one cycle short of 千日手 the
    /// same position is worth exactly what the material says.
    ///
    /// Sabotage: count occurrences against `OCCURRENCES - 2` and this position
    /// starts reporting a draw the rules do not offer.
    #[test]
    fn the_third_occurrence_is_not_yet_a_repetition() {
        let (_, lines) = run(SHUFFLE_ONE_CYCLE_SHORT, depth(4));
        assert!(cp_of(&lines) < -900, "{lines:?}");
    }

    /// 連続王手の千日手 — the side that checked its way to the fourth
    /// occurrence loses, so the side being checked wins without a mate.
    ///
    /// The score asserted here is the one number that cannot have come from
    /// the evaluation: the side to move is a rook *down*, and it reports a win.
    #[test]
    fn the_side_that_gave_every_check_loses_the_repetition() {
        let fixture = game(PERPETUAL_CHECK);
        assert!(fixture.in_check(), "the fixture's side to move is in check");
        assert!(
            eval::evaluate(fixture.position()) < Score::ZERO,
            "the fixture must leave the side to move behind on material"
        );
        let (_, lines) = run(PERPETUAL_CHECK, depth(4));
        assert_eq!(
            cp_of(&lines),
            i64::from(Score::REPETITION.get()),
            "{lines:?}"
        );
    }

    /// Every root child at depth 1 is a quiescence node, so this is what says
    /// the verdict is asked for at the dispatch rather than inside the interior
    /// node.
    ///
    /// Sabotage, verified on this fixture: move the verdict from `child` to the
    /// top of `negamax` and depth 1 reports the material balance, while every
    /// later iteration still reports the win.
    #[test]
    fn the_first_iteration_sees_the_repetition() {
        let (_, lines) = run(PERPETUAL_CHECK, depth(1));
        assert_eq!(field(&lines[0], "depth"), 1, "{lines:?}");
        assert_eq!(
            cp_of(&lines),
            i64::from(Score::REPETITION.get()),
            "{lines:?}"
        );
    }

    /// A published line stops at the repeating move: there is no game after it.
    ///
    /// Sabotage: drop `stack[ply].pv.clear()` from `child`'s repetition arm and the
    /// line keeps whatever a sibling left below that ply, publishing a
    /// variation that runs past the end of the game.
    #[test]
    fn the_published_line_stops_at_the_repeating_move() {
        let (_, lines) = run(PERPETUAL_CHECK, depth(4));
        let last = lines.last().expect("the search reported something");
        assert_eq!(pv_of(last).len(), 1, "{last}");
    }

    /// Black, a rook and a bishop down, can check and then repeat for the
    /// fourth time with a quiet move.
    const DRAW_BY_A_QUIET_MOVE: &str = "sfen 7nk/9/8p/6G1S/9/9/9/9/4K4 w rb 1 moves \
         1a1b 1d2c 1b1a 2c1d 1a1b 1d2c 1b1a 2c1d 1a1b";

    /// A losing node still finds the draw a quiet move reaches, though that
    /// move is one futility skips: quiet, not checking, at a depth-1 node far
    /// below alpha.
    ///
    /// **Depth 2 not finding it is what lets depth 3 fail, and is asserted.**
    /// At depth 2 the repeating move is played in quiescence, which keeps no
    /// repetition path; only at depth 3 is it an interior node's move.
    ///
    /// Sabotage: drop the `self.verdict()` test from the skip, and depth 3
    /// reports `cp -1350`.
    #[test]
    fn a_quiet_move_into_a_drawn_repetition_is_not_skipped() {
        let (_, lines) = run(DRAW_BY_A_QUIET_MOVE, depth(3));
        assert!(
            field(&lines[1], "cp") < -1000,
            "depth 2 sees the draw, so depth 3 proves nothing: {}",
            lines[1]
        );
        let last = lines.last().expect("the search reported something");
        assert_eq!(field(last, "depth"), 3, "{last}");
        assert_eq!(field(last, "cp"), 0, "a skipped move hid the draw: {last}");
    }

    /// The same position reached without the history that repeats it is an
    /// ordinary position, and says so.
    ///
    /// ⚠️ **This does not establish that the table is clean.** It reads the
    /// *root* score, and the root is the one node that neither probes nor
    /// stores, so a verdict-derived entry left at ply 1 or below would not show
    /// here. What it does catch is the verdict leaking through a shared
    /// searcher's table all the way to a fresh root.
    #[test]
    fn a_repetition_verdict_does_not_survive_into_a_position_without_it() {
        let mut searcher = searcher();

        let sink = Lines::default();
        let _ = searcher.search(&job(game(PERPETUAL_CHECK), depth(4)), &sink);
        assert_eq!(
            cp_of(&sink.take()),
            i64::from(Score::REPETITION.get()),
            "the first search must reach the verdict, or the second proves nothing"
        );

        let sink = Lines::default();
        let _ = searcher.search(&job(game(PERPETUAL_CHECK_ROOT), depth(4)), &sink);
        let lines = sink.take();
        assert!(cp_of(&lines) < 0, "{lines:?}");
    }

    /// `completed_depth` counts iterations that got through the **whole** root
    /// list, so a budget that lands inside one leaves it out — which is the
    /// whole difference between it and the last `info` line's `depth`.
    ///
    /// **The cap is load-bearing and the assertion says so out loud.** It
    /// has to land *inside* an iteration.
    ///
    /// Sabotage: drop the `if !self.stopped` guard around
    /// `completed_depth = depth` and the interrupted iteration is counted.
    #[test]
    fn completed_depth_leaves_out_the_iteration_a_budget_cut_short() {
        let args = "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";
        let limits = Limits {
            depth: Some(6),
            nodes: Some(20_000),
            ..Limits::default()
        };
        let (best, lines) = run(args, limits);
        let published = field(
            lines.last().expect("the search reported something"),
            "depth",
        );
        let BestMove::Play {
            completed_depth, ..
        } = best
        else {
            panic!("the fixture has legal moves");
        };
        assert!(
            i64::from(completed_depth) < published,
            "the cap did not interrupt an iteration, so this fixture proves \
             nothing: published depth {published}, completed {completed_depth}"
        );
    }

    /// The other direction, and it needs its own test: a search nothing
    /// interrupts reports the iteration it actually finished.
    ///
    /// Sabotage: never assign `completed_depth` and it stays 0, which the test
    /// above cannot see — 0 is below the published depth there too.
    #[test]
    fn completed_depth_reaches_the_last_iteration_when_nothing_interrupts() {
        let args = "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";
        let (best, lines) = run(args, depth(4));
        let published = field(
            lines.last().expect("the search reported something"),
            "depth",
        );
        let BestMove::Play {
            completed_depth, ..
        } = best
        else {
            panic!("the fixture has legal moves");
        };
        assert_eq!(published, 4, "the depth limit was not reached");
        assert_eq!(i64::from(completed_depth), published);
    }

    /// `completed` is the line of the iteration `completed_depth` names, not
    /// the last `info` line's: under a node cap that lands inside an
    /// iteration after it changed its answer, the two lines differ in move
    /// and score, and only the finished one is a position's value.
    ///
    /// ⚠️ **The cap is load-bearing**: the first three assertions are what
    /// keep the fixture able to tell the two lines apart.
    ///
    /// Sabotage, each alone: assigning `completed` outside the
    /// `if !self.stopped` guard turned this red, reporting the interrupted
    /// line's 3i5g+ at -355 where the finished line read 3i4h+ at -455;
    /// replacing its move with the search's answer once the search ended, with
    /// 3i5g+ at -455.
    #[test]
    fn completed_is_the_finished_iteration() {
        let args = "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";
        let limits = Limits {
            depth: Some(6),
            nodes: Some(80_000),
            ..Limits::default()
        };
        let sink = Lines::default();
        let mut searcher = searcher();
        let best = searcher.search(&job(game(args), limits), &sink);
        let lines = sink.take();
        let BestMove::Play {
            completed_depth, ..
        } = best
        else {
            panic!("the fixture has legal moves");
        };
        let last = lines.last().expect("the search reported something");
        let finished = lines
            .iter()
            .find(|line| field(line, "depth") == i64::from(completed_depth))
            .expect("the completed iteration published a line");
        assert!(
            field(last, "depth") > i64::from(completed_depth),
            "the cap did not interrupt an iteration: {lines:?}"
        );
        assert_ne!(
            pv_of(last)[0],
            pv_of(finished)[0],
            "the interrupted line kept the answer, so this proves nothing: {lines:?}"
        );
        assert_ne!(
            field(last, "cp"),
            field(finished, "cp"),
            "the interrupted line scores the same, so this proves nothing: {lines:?}"
        );
        assert_eq!(
            searcher
                .completed()
                .map(|(mv, score)| (mv.to_usi_owned(), i64::from(score.get()))),
            Some((pv_of(finished)[0].to_owned(), field(finished, "cp")))
        );
    }

    /// A search that answers without deepening leaves no score behind, even
    /// on a searcher whose previous search left one.
    ///
    /// Sabotage: moving the reset below the declaration's early return turned
    /// this red with the startpos search's score left behind.
    #[test]
    fn no_score_survives_a_search_that_searched_nothing() {
        const STUCK: &str = "sfen GGRBKBRGG/PPPPPPPPP/9/9/9/9/9/9/4k4 b - 1";
        let mut searcher = searcher();
        let best = searcher.search(&job(game("startpos"), depth(2)), &SilentSink);
        assert!(matches!(best, BestMove::Play { .. }));
        assert!(
            searcher.completed().is_some(),
            "the first search must leave a score, or the second proves nothing"
        );
        let best = searcher.search(&job(game(STUCK), depth(2)), &SilentSink);
        assert_eq!(best, BestMove::Win);
        assert_eq!(searcher.completed(), None);
    }

    /// The size reported is the table's, not the request's: three MiB rounds
    /// down to two, and a size no allocator can give falls back to one.
    ///
    /// Sabotage: returning `DEFAULT_HASH_MB` turned this red.
    #[test]
    fn hash_mb_is_the_table_that_exists() {
        for mb in [1, 2, 4] {
            assert_eq!(NegamaxSearcher::with_hash_mb(mb).hash_mb(), mb);
        }
        assert_eq!(NegamaxSearcher::with_hash_mb(3).hash_mb(), 2);
        assert_eq!(NegamaxSearcher::with_hash_mb(usize::MAX).hash_mb(), 1);
    }

    #[test]
    fn answers_with_a_legal_move() {
        let fixture = game("startpos");
        let (best, _) = run("startpos", depth(2));
        match best {
            BestMove::Play { mv, ponder, .. } => {
                assert!(is_legal(fixture.position(), mv));
                assert_eq!(ponder, None);
            }
            BestMove::Resign | BestMove::Win => {
                panic!("the initial position has 30 legal moves and no declaration")
            }
        }
    }

    /// A lone king with nothing to move and no hand has no legal move at all —
    /// no mate geometry needed to construct it.
    #[test]
    fn resigns_when_there_is_no_legal_move() {
        let (best, lines) = run("sfen 4k4/9/9/9/9/9/9/9/9 b - 1", depth(4));
        assert_eq!(best, BestMove::Resign);
        assert!(
            lines.is_empty(),
            "reported progress on a search it never ran"
        );
    }

    /// A declarable root answers `win` without publishing an iteration — the
    /// property `resigns_when_there_is_no_legal_move` asserts for the other
    /// answer that skips the deepening loop.
    ///
    /// ⚠️ **The fixture has no legal move either**, asserted below, and that is
    /// what makes it able to fail: every declarable position in the workspace
    /// otherwise has moves, so nothing distinguishes the two early returns'
    /// order. Sabotage: deleting the declaration block, and moving it below the
    /// `root_moves.is_empty()` arm, each turned this red by answering
    /// `resign`, which is a won game given away.
    #[test]
    fn a_declarable_position_wins_before_a_move_is_sought() {
        const STUCK: &str = "sfen GGRBKBRGG/PPPPPPPPP/9/9/9/9/9/9/4k4 b - 1";
        assert!(
            !game(STUCK).search_board().has_legal_moves(),
            "the fixture is only a witness while it has no legal move"
        );

        let (best, lines) = run(STUCK, depth(4));
        assert_eq!(best, BestMove::Win);
        assert!(
            lines.is_empty(),
            "reported progress on a search it never ran"
        );
    }

    /// The other way to have no move: actually checkmated. Black golds on 5b
    /// and 5c, White's king on 5a — 5b is protected, and every flight square is
    /// covered by the gold on 5b.
    #[test]
    fn a_checkmated_root_resigns() {
        let fixture = game("sfen 4k4/4G4/4G4/9/9/9/9/9/4K4 w - 1");
        assert!(fixture.in_check(), "the fixture is not even check");
        assert!(
            fixture.position().legal_moves().is_empty(),
            "the fixture is not mate"
        );
        let (best, _) = run("sfen 4k4/4G4/4G4/9/9/9/9/9/4K4 w - 1", depth(4));
        assert_eq!(best, BestMove::Resign);
    }

    #[test]
    fn an_ordinary_go_answers_immediately() {
        assert!(matches!(run("startpos", depth(2)).0, BestMove::Play { .. }));
    }

    /// A searcher does **not** hold a ponder answer back — the driver does.
    #[test]
    fn go_ponder_is_not_the_searchers_business() {
        let limits = Limits {
            ponder: true,
            depth: Some(2),
            ..Limits::default()
        };
        assert!(matches!(run("startpos", limits).0, BestMove::Play { .. }));
    }

    /// `go infinite` must not answer until it is told to, **even when there is
    /// nothing at all to think about**.
    ///
    /// The fixture has no legal move on purpose: on the initial position the
    /// "no answer within 200 ms" assertion passes because the search is still
    /// working, so it would stay green with the wait loop deleted — the whole
    /// thing it is here to catch. Sabotage: delete the loop in `finish` and
    /// `recv_timeout` below succeeds where it must time out.
    #[test]
    fn go_infinite_waits_for_stop_even_with_nothing_to_search() {
        let limits = Limits {
            infinite: true,
            ..Limits::default()
        };
        let job = Arc::new(job(game("sfen 4k4/9/9/9/9/9/9/9/9 b - 1"), limits));
        let signals = Arc::clone(&job.signals);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(searcher().search(&job, &SilentSink));
        });

        assert!(
            rx.recv_timeout(Duration::from_millis(200)).is_err(),
            "answered `go infinite` without being told to"
        );
        signals.stop();
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(10))
                .expect("answers once stopped"),
            BestMove::Resign
        );
    }

    /// …and a search that *is* working has to notice `stop` too. This is the
    /// half that the wait loop cannot cover: the poll on the hot path.
    #[test]
    fn an_infinite_search_stops_when_told() {
        let limits = Limits {
            infinite: true,
            ..Limits::default()
        };
        let job = Arc::new(job(game("startpos"), limits));
        let signals = Arc::clone(&job.signals);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(searcher().search(&job, &SilentSink));
        });

        assert!(
            rx.recv_timeout(Duration::from_millis(200)).is_err(),
            "an infinite search answered on its own"
        );
        signals.stop();
        assert!(
            matches!(
                rx.recv_timeout(Duration::from_secs(10)),
                Ok(BestMove::Play { .. })
            ),
            "an infinite search did not return promptly after `stop`"
        );
    }

    /// Whether any root move hands the opponent a capture.
    ///
    /// Asserted rather than assumed: a fixture that quietly acquired one would
    /// leave the equation below looking like a passing test of a convention it
    /// had stopped measuring.
    fn a_capture_is_reachable_in_one_ply(args: &str) -> bool {
        let mut board = game(args).search_board();
        board.legal_moves().into_iter().any(|mv| {
            let undo = board.do_move(mv);
            let reachable = board
                .legal_moves()
                .into_iter()
                .any(|reply| board.piece_at(reply.to()).is_some());
            board.undo_move(mv, undo);
            reachable
        })
    }

    /// The frozen node-counting convention as an equation: one node for the
    /// root plus one for each move it tries.
    ///
    /// Both fixtures are capture-free one ply in, so every child stands pat
    /// immediately and the equation is exactly `1 + N`. The initial
    /// position qualifies for a non-obvious reason: `7g7f` opens *Black's*
    /// bishop diagonal, and White's own pawn on 3c blocks the bishop on 2b, so
    /// `2b8h+` is not available.
    ///
    /// Sabotage: move `self.nodes += 1` below the stand-pat return in
    /// `qsearch` and the count collapses. Not to 1 — the root window is
    /// open, so the first root move's child cannot take the stand-pat cutoff.
    #[test]
    fn the_root_and_every_leaf_count_as_one_node() {
        for args in [
            "startpos",
            // Two lone kings: the one fixture whose capture-free-ness is
            // structural rather than incidental.
            "sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1",
        ] {
            assert!(
                !a_capture_is_reachable_in_one_ply(args),
                "the fixture stopped being capture-free, so this no longer measures the convention: {args}"
            );
            let expected = 1 + game(args).position().legal_moves().len() as i64;
            let (_, lines) = run(args, depth(1));
            assert_eq!(lines.len(), 1, "{args}");
            assert_eq!(field(&lines[0], "nodes"), expected, "{args}");
        }
    }

    /// The counterpart: where captures *are* reachable the equation has to
    /// break upward, because quiescence went and looked.
    ///
    /// Sabotage: have `child` evaluate instead of dispatching to `qsearch`.
    ///
    /// ⚠️ **Making `generate_captures` return nothing does *not* fire it**,
    /// though it reads as the more direct mutation. A check is reachable one
    /// ply into this fixture, and a quiescence node in check takes the evasion
    /// branch — which generates every legal move and recurses whatever the
    /// capture filter does. So the count stays above `1 + N`.
    #[test]
    fn quiescence_resolves_captures_the_horizon_would_have_hidden() {
        let args = "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";
        assert!(a_capture_is_reachable_in_one_ply(args));
        let flat = 1 + game(args).position().legal_moves().len() as i64;
        let (_, lines) = run(args, depth(1));
        assert!(
            field(&lines[0], "nodes") > flat,
            "quiescence searched nothing: {}",
            lines[0]
        );
    }

    /// Quiescence removed the horizon effect, as a falsifiable prediction.
    ///
    /// The threshold is the magnitude the fingerprint had — a pawn on the board
    /// plus a pawn in hand, reported at odd depths from the symmetric initial
    /// position — so the effect returning fails this whether or not it returns
    /// at the same depths. ⚠️ An upper bound and nothing more: a search that
    /// broke some new way and reported ±90 passes.
    ///
    /// **The fixture is what makes it able to fail**: a root move on the
    /// opened bishop diagonals captures and can be taken back, which is
    /// asserted, so a search that evaluates where quiescence should run counts
    /// the capture and not the recapture. ⚠️ The initial position no longer
    /// shows the fingerprint with quiescence removed, and is not searched here.
    ///
    /// Sabotage: evaluate in `child` instead of dispatching to `qsearch` and
    /// this reports `cp 2100` at depth 1.
    #[test]
    fn the_horizon_effect_fingerprint_is_gone() {
        // 215 = a pawn on the board plus a pawn in hand, the two values the
        // fingerprint was made of.
        const FINGERPRINT: i64 = 215;
        const OPENED_DIAGONALS: &str = "startpos moves 7g7f 3c3d";
        let mut board = game(OPENED_DIAGONALS).search_board();
        let taken_back = board.legal_moves().into_iter().any(|mv| {
            let captures = board.piece_at(mv.to()).is_some();
            let undo = board.do_move(mv);
            let back = captures && board.legal_moves().into_iter().any(|r| r.to() == mv.to());
            board.undo_move(mv, undo);
            back
        });
        assert!(taken_back, "no root capture can be taken back here");
        for d in 1..=6 {
            let (_, lines) = run(OPENED_DIAGONALS, depth(d));
            let last = lines.last().expect("an iteration finished");
            assert!(
                field(last, "cp").abs() < FINGERPRINT,
                "depth {d} still reports the horizon effect: {last}"
            );
        }
    }

    /// Declining a check is not a legal option, so a quiescence node in check
    /// has to generate — and finding nothing means mate, not material.
    ///
    /// Sabotage: stand pat unconditionally (drop the `in_check` branch) and the
    /// mate one ply away is reported as a material balance. It is the single
    /// worst thing a quiescence search can get wrong.
    #[test]
    fn quiescence_does_not_stand_pat_in_check() {
        // 頭金 again, but searched at depth 1 so that the mate has to be found
        // *inside* a quiescence node rather than at an interior one. ⚠️ Only
        // because the root extends nothing: the mating drop checks, and an
        // extended root would hand its child to an interior node, where this
        // test's own sabotage does not reach.
        let (_, lines) = run("sfen 4k4/9/4G4/9/9/9/9/9/4K4 b G 1", depth(1));
        let last = lines.last().expect("an iteration finished");
        assert_eq!(field(last, "mate"), 1, "{last}");
    }

    /// A quiet node with no captures stands pat. It must never report mate: it
    /// did not generate every move, so it does not know.
    ///
    /// Sabotage: return `Score::mated_in(ply)` when the *capture* list is empty
    /// rather than only when the evasion list is, and the engine announces mate
    /// on two lone kings — a mate it invented.
    #[test]
    fn quiescence_only_claims_mate_when_it_generated_every_move() {
        for d in 1..=4 {
            let (_, lines) = run("sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1", depth(d));
            let last = lines.last().expect("an iteration finished");
            assert!(
                !last.contains(" score mate "),
                "quiescence invented a mate at depth {d}: {last}"
            );
        }
    }

    /// `seldepth` is the deepest ply an iteration reached. Where captures exist
    /// it must exceed the nominal depth, and on two lone kings it must equal
    /// it — which is what makes it data rather than a copy of `depth`.
    ///
    /// Sabotage: report `depth` as `seldepth` and the tactical half fails;
    /// never update it in `qsearch` and the lone-kings half fails, on
    /// `seldepth 2` at depth 3.
    #[test]
    fn seldepth_reaches_past_the_nominal_depth_where_captures_exist() {
        let (_, quiet) = run("sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1", depth(3));
        let last = quiet.last().expect("an iteration finished");
        assert_eq!(field(last, "seldepth"), field(last, "depth"), "{last}");

        let (_, tactical) = run(
            "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            depth(3),
        );
        let last = tactical.last().expect("an iteration finished");
        assert!(
            field(last, "seldepth") > field(last, "depth"),
            "quiescence never went past the nominal depth: {last}"
        );
    }

    /// The explosion tripwire.
    ///
    /// The ceiling is measured and loose on purpose: it catches an unbounded
    /// recursion, not a number every future patch must update. ⚠️ It searches
    /// the same position and depth as
    /// [`a_killer_is_searched_before_the_quiet_moves_around_it`] under a far
    /// tighter ceiling, so a runaway quiescence reddens both and that one
    /// names the wrong cause.
    #[test]
    fn quiescence_is_bounded_on_the_drop_heavy_fixture() {
        let (_, lines) = run(
            "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            depth(4),
        );
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "nodes") < 20_000_000,
            "quiescence ran away: {last}"
        );
    }

    /// The first root move is never abandoned, so the answer is always a move
    /// the search actually looked at.
    ///
    /// `movetime 0` is the sharpest form of the question — the deadline has
    /// already passed when the search starts.
    ///
    /// Sabotage: give root move 0 `budget` rather than `first_move`. With the
    /// precondition below taken away so that this test's own assertions are
    /// reached, it fails on there being no `info` line at all.
    #[test]
    fn the_first_root_move_is_never_abandoned() {
        assert_the_relief_spans_a_poll();
        let (best, lines) = run(
            RELIEF_FIXTURE,
            Limits {
                movetime: Some(Duration::ZERO),
                ..Limits::default()
            },
        );
        let first = lines.first().expect("depth 1 emitted no info line");
        assert_eq!(field(first, "depth"), 1, "{first}");
        let pv = pv_of(first);
        assert!(!pv.is_empty(), "{first}");
        match best {
            BestMove::Play { mv, .. } => assert_eq!(mv.to_usi_owned(), pv[0]),
            BestMove::Resign | BestMove::Win => panic!("expected a move, got {best}"),
        }
    }

    /// `stop` gets through the first root move's relief, which is why the
    /// relief is a second budget rather than a flag that skips the poll.
    ///
    /// What it catches is the relief written as a flag that skips the poll: the
    /// search would still answer, but only after finishing a root move nobody
    /// is waiting for. The bound is exact because the poll fires at exact
    /// multiples.
    ///
    /// Sabotage: replace [`Self::qsearch`]'s poll condition with `false` and
    /// the count runs away from the interval.
    ///
    /// ⚠️ **Withdrawing the relief from root move 0 is caught by the
    /// precondition below and not by the assertion here**, which stays green
    /// under that mutation.
    #[test]
    fn stop_gets_through_the_first_root_move() {
        assert_the_relief_spans_a_poll();
        let mut searcher = searcher();
        let job = job(game(RELIEF_FIXTURE), depth(64));
        job.signals.stop();

        let best = searcher.search(&job, &SilentSink);
        assert!(matches!(best, BestMove::Play { .. }));
        assert_eq!(
            searcher.nodes(),
            POLL_INTERVAL_NODES,
            "the first root move ran on past `stop`"
        );
    }

    /// A node limit has to be honoured where the relieved root move is itself
    /// expensive — the interaction `a_deep_search_still_answers_a_node_limit`
    /// cannot reach, since depth 1 is cheap at the initial position.
    ///
    /// ⚠️ **A bound comparing two runs that both stop inside the relief is
    /// true however wide the relief is**, so the width is pinned against the
    /// unlimited first iteration instead.
    ///
    /// Sabotage, both directions: give root move 0 `budget` rather than
    /// `first_move`, which fails the precondition below along with the two
    /// tests above; or give `first_move` to every root move, which fails
    /// `floor < whole` here.
    #[test]
    fn a_node_limit_is_honoured_inside_a_quiescence_subtree() {
        assert_the_relief_spans_a_poll();
        let floor = relieved_nodes();
        let poll = i64::try_from(POLL_INTERVAL_NODES).expect("fits");

        // What the whole first iteration costs, unlimited.
        let (_, unlimited) = run(RELIEF_FIXTURE, depth(1));
        let whole = field(unlimited.last().expect("an iteration finished"), "nodes");
        assert!(
            floor < whole,
            "the relief covers the whole iteration, not root move 0: {floor} of {whole}"
        );

        // Above the relief, so the limit is what stops this one.
        let limit = floor + poll;
        let (_, lines) = run(
            RELIEF_FIXTURE,
            Limits {
                depth: Some(64),
                nodes: Some(u64::try_from(limit).expect("positive")),
                ..Limits::default()
            },
        );
        let nodes = field(lines.last().expect("an iteration finished"), "nodes");
        assert!(
            nodes >= limit,
            "the node limit bit before it was reached: {nodes} < {limit}"
        );
        assert!(
            nodes < limit + 4 * poll,
            "the node limit went unnoticed: {nodes}"
        );
    }

    /// 頭金: a gold dropped on 5b, protected by the gold on 5c, with every
    /// flight square from 5a covered.
    ///
    /// **The depth is not load-bearing.** The mate is found in the depth-1
    /// iteration — `quiescence_does_not_stand_pat_in_check` asserts that
    /// directly — so the deepening loop breaks straight after it. The depth is
    /// kept because it costs nothing and the assertion is about the answer, not
    /// the route.
    ///
    /// Sabotage: in **[`Self::qsearch`]**, score a mated node
    /// `Score::mated_in(0)` instead of `mated_in(ply)` and the announced
    /// distance is wrong, or drop its `stack[ply].pv.clear()` and a stale line from
    /// an earlier subtree hangs off the mate. Making *either* mutation in
    /// [`Self::negamax`] instead changes nothing here;
    /// [`a_mate_by_a_drop_at_the_horizon_is_scored_by_an_interior_node`]
    /// catches both.
    #[test]
    fn finds_the_mate_in_one() {
        let (_, lines) = run("sfen 4k4/9/4G4/9/9/9/9/9/4K4 b G 1", depth(4));
        let last = lines.last().expect("the search reported something");
        assert_eq!(field(last, "mate"), 1, "{last}");
        assert_eq!(pv_of(last).len(), 1, "{last}");
    }

    /// Every move of the reported principal variation has to be playable, in
    /// order, from the position the search was given — and the move the search
    /// answers with has to be the head of it.
    ///
    /// This catches a line assembled out of the wrong plies — the classic
    /// ply-threaded-PV bug, and one that looks plausible in a GUI until
    /// somebody replays it.
    ///
    /// Sabotage: append the child line before the move in `update_pv`, or drop
    /// **[`Self::qsearch`]'s** `stack[ply].pv.clear()`. Not [`Self::negamax`]'s,
    /// which [`a_mate_by_a_drop_at_the_horizon_is_scored_by_an_interior_node`]
    /// catches.
    ///
    /// **The replay is the part with teeth; the head comparison at the end
    /// is nearly free.** `best` is `self.stack[0].pv[0]` and the printed line is
    /// `&self.stack[0].pv`, read one statement apart, so a reversed `update_pv` keeps
    /// them equal. Kept because it still fails the day `search` answers with
    /// something other than the head of the line it published.
    #[test]
    fn the_reported_pv_is_playable() {
        for args in ["startpos", "startpos moves 7g7f 3c3d"] {
            let (best, lines) = run(args, depth(5));
            let last = lines.last().unwrap_or_else(|| panic!("nothing for {args}"));
            let pv = pv_of(last);
            assert!(pv.len() > 1, "a one-move line proves nothing: {last}");

            let mut replay = game(args);
            for token in &pv {
                replay
                    .push_usi_move(token)
                    .unwrap_or_else(|e| panic!("the pv in `{last}` is not playable: {e}"));
            }

            let BestMove::Play { mv, .. } = best else {
                panic!("{args} has legal moves")
            };
            assert!(is_legal(game(args).position(), mv), "{last}");
            assert_eq!(mv.to_usi_owned(), pv[0], "{last}");
        }
    }

    /// A reported mate has to be a mate on the board, not an artefact of the
    /// scoring.
    ///
    /// Sabotage: score a mated node `Score::mated_in(0)` instead of
    /// `mated_in(ply)` **in [`Self::qsearch`]** and the announced distance
    /// stops matching the line. Not [`Self::negamax`]'s copy, which
    /// [`a_mate_by_a_drop_at_the_horizon_is_scored_by_an_interior_node`]
    /// catches.
    #[test]
    fn a_reported_mate_is_a_real_mate() {
        let args = "sfen 4k4/9/4G4/9/9/9/9/9/4K4 b G 1";
        let (_, lines) = run(args, depth(4));
        let last = lines.last().expect("the search reported something");
        let plies = field(last, "mate");
        assert!(plies > 0, "{last}");
        assert_mate_is_real(args, last, plies);
    }

    /// A depth nobody could reach, cut short by a deadline.
    ///
    /// Sabotage: drop the deadline arm from `Budget::expired`.
    ///
    /// **It fails rather than hanging, and that is what the off-thread
    /// `recv_timeout` is for.** Something else in the suite does wedge on
    /// that mutation — `the_first_root_move_is_never_abandoned` searches on the
    /// calling thread — so a sweep that only watches the suite as a whole
    /// attributes the hang to the wrong test.
    #[test]
    fn a_deep_search_still_answers_a_deadline() {
        let limits = Limits {
            depth: Some(64),
            movetime: Some(Duration::from_millis(20)),
            ..Limits::default()
        };
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(searcher().search(&job(game("startpos"), limits), &SilentSink));
        });
        assert!(
            matches!(
                rx.recv_timeout(Duration::from_secs(10)),
                Ok(BestMove::Play { .. })
            ),
            "a 20 ms search did not answer within ten seconds"
        );
    }

    /// The same, by node count. The bound is loose on purpose: the poll fires
    /// every `POLL_INTERVAL_NODES`, so overshooting by less than one interval
    /// per frame on the way out is the guarantee, not exactness.
    ///
    /// Sabotage: drop the node-limit arm from `Budget::expired` and this times
    /// out rather than failing on the bound.
    #[test]
    fn a_deep_search_still_answers_a_node_limit() {
        let limits = Limits {
            depth: Some(64),
            nodes: Some(5_000),
            ..Limits::default()
        };
        // Off-thread with a timeout, so a search that never honours the limit
        // fails here instead of wedging the suite.
        let sink = Arc::new(Lines::default());
        let searching = Arc::clone(&sink);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(searcher().search(&job(game("startpos"), limits), searching.as_ref()));
        });
        let best = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("a 5 000 node search did not answer within ten seconds");
        assert!(matches!(best, BestMove::Play { .. }));

        let lines = sink.take();
        let last = lines.last().expect("the search reported something");
        let nodes = field(last, "nodes");
        assert!(
            nodes < 5_000 + 4 * i64::try_from(POLL_INTERVAL_NODES).expect("fits"),
            "a 5 000 node search reported {nodes}"
        );
    }

    /// One line per iteration, deepening by one each time.
    ///
    /// The fixture states a depth and so is never cut short, which is the
    /// only case this covers. A search that *is* cut short still emits a line
    /// for the iteration it was in the middle of, so "one line per **completed**
    /// iteration" would be a stronger claim than the code makes.
    #[test]
    fn one_info_line_per_iteration() {
        let (_, lines) = run("startpos", depth(3));
        assert_eq!(lines.len(), 3, "{lines:?}");
        for (i, line) in lines.iter().enumerate() {
            assert_eq!(field(line, "depth"), i as i64 + 1, "{line}");
            assert!(!pv_of(line).is_empty(), "{line}");
        }
    }

    /// The search has to give the shared buffer back. ⚠️ Forgetting `truncate`
    /// is a leak rather than a wrong answer, which is why the buffer's own
    /// tests cannot catch it. Sabotage: delete `self.buf.truncate(base)` from
    /// `negamax`. Under `cargo test` this goes red on `child`'s own assertion,
    /// "a child left 30 moves in the buffer", before its own is reached; under
    /// `cargo test --release` it goes red here, on 3 591 moves left.
    #[test]
    fn the_move_buffer_comes_back_empty() {
        let mut searcher = searcher();
        let _ = searcher.search(&job(game("startpos"), depth(3)), &SilentSink);
        assert_eq!(searcher.buf.len(), 0);
    }

    /// Each iteration leaves its answer at the head of the root list, so the
    /// next one starts there.
    ///
    /// ⚠️ **Vacuous unless the answer differs from the move shunsai generates
    /// first**, which is why the first assertion is there — it fails loudly
    /// when the fixture stops discriminating, rather than leaving the second
    /// one passing for no reason. Only one of the five
    /// fixtures measured still discriminates, which is why this one is named.
    ///
    /// Sabotage: delete the `root_moves.swap` in the deepening loop.
    #[test]
    fn each_iteration_starts_from_the_last_answer() {
        let args = "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";
        let mut generated = Vec::new();
        let _ = game(args).search_board().generate_moves(|set| {
            generated.extend(set);
            ControlFlow::Continue(())
        });

        let mut searcher = searcher();
        let best = searcher.search(&job(game(args), depth(3)), &SilentSink);
        let BestMove::Play { mv, .. } = best else {
            panic!("the fixture has legal moves")
        };
        assert_ne!(
            generated[0], mv,
            "the fixture's answer is now the first move generated, so this test \
             can no longer fail — find another"
        );
        assert_eq!(
            searcher.root_moves[0], mv,
            "the root list was not re-seeded with the iteration's answer"
        );
    }

    /// Which budget decides how deep the deepening is allowed to go.
    ///
    /// [`DEFAULT_DEPTH`] answers "no budget of any kind was named", and only
    /// that. Sabotage: apply it as a ceiling over a stated budget as well and
    /// `go movetime 1000` thinks for four plies and hands the rest back. ⚠️ No
    /// test that names a depth can catch this.
    #[test]
    fn the_depth_ceiling_follows_the_budget_that_was_named() {
        let signals = SearchSignals::new();
        let ceiling = |limits: Limits| {
            Budget::new(
                &limits,
                &signals,
                Duration::ZERO,
                Color::Black,
                Duration::ZERO,
            )
            .max_depth
        };
        let second = Some(Duration::from_secs(1));

        assert_eq!(ceiling(Limits::default()), DEFAULT_DEPTH);
        // `byoyomi 0` is "this time control has no byoyomi", so on its own it
        // still names nothing.
        assert_eq!(
            ceiling(Limits {
                byoyomi: Some(Duration::ZERO),
                ..Limits::default()
            }),
            DEFAULT_DEPTH
        );

        for limits in [
            Limits {
                movetime: second,
                ..Limits::default()
            },
            Limits {
                byoyomi: second,
                ..Limits::default()
            },
            // A budget the engine derives for itself lifts the ceiling exactly
            // as one it was told does.
            Limits {
                btime: second,
                wtime: second,
                byoyomi: Some(Duration::ZERO),
                ..Limits::default()
            },
            Limits {
                nodes: Some(1_000),
                ..Limits::default()
            },
            Limits {
                infinite: true,
                ..Limits::default()
            },
        ] {
            assert_eq!(ceiling(limits), MAX_DEPTH, "{limits:?}");
        }

        // An explicit depth outranks everything, and is clamped at both ends.
        assert_eq!(
            ceiling(Limits {
                depth: Some(3),
                movetime: second,
                ..Limits::default()
            }),
            3
        );
        assert_eq!(ceiling(depth(0)), 1);
        assert_eq!(ceiling(depth(u32::MAX)), MAX_DEPTH);
    }

    /// …and the same thing end to end: a node budget worth several iterations
    /// gets spent on several iterations.
    #[test]
    fn a_stated_budget_deepens_past_the_default() {
        let limits = Limits {
            nodes: Some(300_000),
            ..Limits::default()
        };
        let (_, lines) = run("startpos", limits);
        let deepest = field(lines.last().expect("reported something"), "depth");
        assert!(
            deepest > i64::from(DEFAULT_DEPTH),
            "a 300 000 node budget only reached depth {deepest}"
        );
    }

    // ----------------------------------------------------- transposition table

    /// One searcher of `mb` MiB, the same search twice, and the node count of
    /// each.
    ///
    /// One searcher, because what is measured is what the table carries between
    /// the two. **`mb` is a parameter because table *size* moves a node count
    /// on its own** — a bigger table evicts less — so comparing two searches at
    /// different sizes measures that instead.
    fn twice(
        mb: usize,
        args: &str,
        limits: Limits,
        between: impl FnOnce(&mut NegamaxSearcher),
    ) -> (i64, i64) {
        let mut searcher = NegamaxSearcher::with_hash_mb(mb);
        let first = Lines::default();
        let _ = searcher.search(&job(game(args), limits), &first);
        between(&mut searcher);
        let second = Lines::default();
        let _ = searcher.search(&job(game(args), limits), &second);

        let nodes =
            |lines: Vec<String>| field(lines.last().expect("an iteration finished"), "nodes");
        (nodes(first.take()), nodes(second.take()))
    }

    /// The table survives a `go`, so searching the same position again is
    /// cheaper.
    ///
    /// Sabotage: never store, at both sites — the node's own and a pass's cut —
    /// or never probe, and the two counts come out equal; deleting the node's
    /// own store alone leaves this green. ⚠️ **Deleting the `buf.swap` does not
    /// fire this**, which is why the ordering has a test of its own below, on
    /// another fixture.
    #[test]
    fn a_repeated_search_reuses_what_the_last_one_proved() {
        let (first, second) = twice(1, "startpos", depth(6), |_| {});
        assert!(
            second < first,
            "the second search cost {second} against the first's {first}"
        );
    }

    /// The transposition move is searched first, as a node-count tripwire.
    ///
    /// A ceiling with room on both sides, like
    /// [`quiescence_is_bounded_on_the_drop_heavy_fixture`]. **The fixture and
    /// the depth are both load-bearing**, and less comfortably than they look:
    /// once MVV-LVA and killers order the interior nodes, taking the stored
    /// move's front away *shrinks* the tree on most positions rather than
    /// growing it, and a ceiling cannot catch a mutation that makes the number
    /// smaller. This is a position measured where it still costs, on all three
    /// of the mutations below.
    ///
    /// Sabotage, from a baseline of 38 248 nodes: deleting the whole `hit.mv`
    /// block gives 127 053, and dropping only the `buf.swap` while leaving
    /// `order_from` at `base + 1` gives 223 589. Both go red on the ceiling
    /// below. Demoting the stored move rather than removing it — ordering
    /// captures from `base` — gives 126 818 and goes red too. Removing the
    /// pass (83 725), the reduction (71 844) or futility (60 725) stays under
    /// it. ⚠️ **Dropping the capture sort gives 375 413** and goes red here,
    /// under the transposition move's name.
    ///
    /// ⚠️ **A ceiling only catches a mutation that makes the tree bigger**, and
    /// this fixture's baseline moves with every search feature that lands, so
    /// the three figures above are the ones to re-measure before trusting it.
    /// The previous fixture — `startpos moves 7g7f 3c3d 2g2f 4c4d 2f2e 2b3c`,
    /// at depth 7 — is what that costs when it is not re-measured: it was calibrated
    /// against an engine without the scout, and under one with it two of the
    /// three mutations above came in *below* its own baseline, where no ceiling
    /// can reach them.
    #[test]
    fn the_transposition_move_is_searched_first() {
        let (_, lines) = run("startpos moves 7g7f 3c3d", depth(7));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "nodes") < 103_000,
            "the transposition move is not being tried first: {last}"
        );
    }

    /// The drop-heavy middlegame: a node here carries far more quiet moves than
    /// the front of a list any heuristic ranks confidently, which is the input
    /// the killer tripwire below is chosen for.
    const DROP_HEAVY_FIXTURE: &str =
        "sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";

    /// A killer is tried before the quiet moves around it, as a node-count
    /// tripwire on the drop-heavy fixture.
    ///
    /// **The fixture is load-bearing**: killers pay where a node has many
    /// quiet moves and one of them refutes most of its siblings, which is what
    /// a drop-heavy middlegame is and what the initial position is not — at
    /// `startpos` the whole feature moves `bench`'s count by nothing at all.
    ///
    /// Sabotage, either way of removing the feature — delete the
    /// `order_killers` call and leave the table filling up unread, or drop
    /// `remember_cutoff`'s killer half: both take this fixture from 190 053
    /// nodes to 298 767, and both go red on the ceiling below. ⚠️ **Ordering
    /// by history after the killers rather than before gives 301 300** and
    /// goes red here too. Removing history instead stays green at 196 219,
    /// from either site — the `order_history` call, or `remember_cutoff`'s
    /// `history.record`. ⚠️ **The two give the identical count**, so this
    /// tripwire is blind to history being recorded as well as to its being
    /// read, and a patch that stops doing either shows up in `bench`'s frozen
    /// counts rather than here. Removing the pass stays green too, at 197 664.
    /// ⚠️ **Removing futility (426 734) or taking it back to depth 1 (267 013)
    /// goes red here as well.**
    #[test]
    fn a_killer_is_searched_before_the_quiet_moves_around_it() {
        let (_, lines) = run(DROP_HEAVY_FIXTURE, depth(4));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "nodes") < 250_000,
            "the killers are not being tried early: {last}"
        );
    }

    /// A quiet win two plies past what a reduced search sees.
    const RESEARCH_FIXTURE: &str = "startpos moves 2g2f 4a3b 2f2e 8c8d 6i7h 8d8e 3i3h \
         7a7b 9g9f 9c9d 5i6h 5a5b 2e2d 2c2d 2h2d P*2c 2d2f 7c7d";

    /// Late quiet moves are searched a ply shallower, as a node-count tripwire.
    ///
    /// **The fixture and the depth are load-bearing**: they are where removing
    /// the reduction costs far more than breaking any ordering the tripwires
    /// above are for, so this ceiling does not fire on an ordering fault.
    ///
    /// Sabotage: make `reduction` return 0 and this goes from 10 283 nodes to
    /// 17 443, which is red on the ceiling below. Every ordering mutation the
    /// tripwires above name stays under it: 8 990 without the killers'
    /// ordering, 10 412 without history's, 13 335 without the transposition
    /// move's swap. So do removing futility, at 13 322, and the pass, at
    /// 10 783.
    ///
    /// ⚠️ **A ceiling can only catch a reduction that stopped happening.**
    /// Deleting the verification search, dropping the promotion exemption at
    /// the reduction's call, and passing `false` there for `gives_check` each
    /// leave this count at 10 283, and none of them is red here. The
    /// frozen `bench` counts catch all three, and the test below the first.
    #[test]
    fn late_quiet_moves_are_searched_a_ply_shallower() {
        let (_, lines) = run(RESEARCH_FIXTURE, depth(5));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "nodes") < 15_300,
            "late quiet moves are not being reduced: {last}"
        );
    }

    /// A position where the reduction guesses wrong, and the full-depth
    /// verification search is the whole of what corrects it.
    ///
    /// ⚠️ **It names the cause for the first of the two searches that enforce
    /// the rule; `the_widening_search_is_at_full_depth_too` names it for the
    /// second.** Deleting this one also reddens `bench`'s frozen counts and the
    /// process test that runs them, because the tree changes size; within this
    /// crate nothing else fires — not the mate ladder, not the repetition
    /// suite, not one ordering tripwire. This fixture was found by playing a build with the
    /// verification search against one without it over the first 300 lines of
    /// `openings-v3` at depth 6: eleven disagreed, and this is the widest of
    /// them.
    ///
    /// ⚠️ **The reduction is not what finds the win here** — an engine with no
    /// reduction at all reports the same score, from 48 293 nodes against
    /// 24 983. What the reduction does is find it in about half the nodes, and
    /// what the verification search does is keep it found.
    ///
    /// Sabotage: drop the verification search and this reports `cp 15` from
    /// 21 653 nodes.
    #[test]
    fn a_reduced_move_is_believed_only_after_a_full_depth_search() {
        let (_, lines) = run(RESEARCH_FIXTURE, depth(6));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "cp") > 100,
            "a reduced search was believed without being repeated: {last}"
        );
    }

    /// A position where the reduction guesses wrong and the move that corrects
    /// it is one a scout found, so the widening search has to be at full depth
    /// too.
    ///
    /// ⚠️ **The reduction's verification has two enforcement sites since the
    /// scout landed, and this is the second one.** `taken > 0` implies the move
    /// is past `MIN_PLAYED` and so implies `scouted`, so at a node with a real
    /// window a reduced move that beats alpha is searched three times, and the
    /// score that finally raises alpha comes from the *third*. Shortening that
    /// one back to the reduced depth lets a reduced score raise alpha after
    /// all, which is what [`reduction`](crate::reduction)'s own ⚠️ forbids.
    ///
    /// Found the way [`RESEARCH_FIXTURE`] was: playing a build with the third
    /// search at full depth against one with it reduced, over the first 300
    /// lines of `openings-v3` at depth 6. **One position disagreed** — every
    /// other line matched on move and score — and this is it.
    ///
    /// Sabotage: give the third search `full - taken` and this reports
    /// `cp 50` against `cp 130`. ⚠️ **Nothing else in this crate went red on
    /// that before this test existed**, and the frozen `bench` counts move by
    /// 3.5%, which is inside what an ordinary rebaseline absorbs.
    ///
    /// ⚠️ **Every move of the line is load-bearing, including the last two.**
    /// Cut `6a7b 3i3h` off the end and the fixture reports `cp 30` under both
    /// builds — it stops discriminating entirely. The gap is measured at 1, 16
    /// and 256 MiB alike, so nothing about it is a property of the table.
    const WIDENING_FIXTURE: &str = "startpos moves 7g7f 8c8d 2g2f 3c3d 2f2e 4a3b 5i6h \
         8d8e 2e2d 2c2d 2h2d 8e8f 8g8f 8b8f 6i7h 2b8h+ 7i8h B*3c P*8g 3c2d 8g8f 6a7b \
         3i3h";

    #[test]
    fn the_widening_search_is_at_full_depth_too() {
        let (_, lines) = run(WIDENING_FIXTURE, depth(6));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "cp") > 100,
            "a reduced score raised alpha at a node with a window: {last}"
        );
    }

    /// A node in check reduces none of its evasions.
    ///
    /// ⚠️ **What goes red is the first `debug_assert!` beside the reduction's
    /// call in [`Self::negamax`], not an assertion here**, so a release build of
    /// this test catches nothing.
    ///
    /// **The fixture is what makes it able to fail.** Black's one legal move is
    /// a pawn check — its king is boxed in, its lance blocked behind the pawn —
    /// and the lance makes the pawn's capture illegal, so White answers with
    /// quiet king moves, more of them than a node searches whole. The root's
    /// one move hands that node the open window, so no evasion is cut off
    /// before its turn comes. All three properties are asserted.
    ///
    /// Sabotage: pass `false` for `in_check` at the reduction's call and this
    /// goes red, with `rinsai`'s frozen material counts.
    #[test]
    fn an_evasion_is_never_reduced() {
        /// Whether `mv` neither captures, promotes nor gives check on `board`.
        fn is_quiet_and_unchecking(board: &mut Position, mv: Move) -> bool {
            let takes = matches!(mv, Move::Normal { to, .. } if board.piece_at(to).is_some());
            let undo = board.do_move(mv);
            let checks = board.in_check();
            board.undo_move(mv, undo);
            !takes && !mv.is_promoting() && !checks
        }

        let args = "sfen 9/9/4k4/9/4P4/4L4/1g7/2s6/K8 b - 1";
        let mut board = game(args).search_board();
        let root = board.legal_moves();
        assert_eq!(root.len(), 1, "the root has a choice");
        let undo = board.do_move(root[0]);
        assert!(board.in_check(), "the root's move is not a check");
        let quiet = board
            .legal_moves()
            .into_iter()
            .filter(|&mv| is_quiet_and_unchecking(&mut board, mv))
            .count();
        assert!(
            quiet > reduction::MIN_PLAYED,
            "only {quiet} evasions are quiet"
        );
        board.undo_move(root[0], undo);

        let d = u32::try_from(reduction::MIN_DEPTH + 1).expect("a small depth");
        let (_, lines) = run(args, depth(d));
        assert!(!lines.is_empty(), "the search reported nothing");
    }

    /// A node counts the moves ahead of a move from the front of its own list,
    /// not from the front of the move buffer.
    ///
    /// ⚠️ **What goes red is the second `debug_assert!` beside the reduction's
    /// call in [`Self::negamax`]**, so a release build of this test catches
    /// nothing.
    ///
    /// **The depth is what makes it able to fail.** Two plies down, a node's
    /// list starts behind every reply its parent generated, at least
    /// [`reduction::MIN_PLAYED`] of them, and that is where the two counts
    /// disagree; with two kings alone on the board and nothing in hand, its
    /// first move is quiet. Both properties are asserted.
    ///
    /// Sabotage: pass `i` for `i - base` at the reduction's call and this goes
    /// red, with `rinsai`'s `a_scripted_game_over_real_pipes`; `rinsai`'s two
    /// `bench` tests stay green.
    #[test]
    fn a_node_counts_its_moves_from_its_own_list() {
        let args = "sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1";
        let mut board = game(args).search_board();
        assert_eq!(board.occupied().count(), 2, "more than the two kings");
        for color in [Color::Black, Color::White] {
            assert_eq!(board.hand(color), Hand::default(), "a piece in hand");
        }
        for mv in board.legal_moves() {
            let undo = board.do_move(mv);
            let replies = board.legal_moves().len();
            assert!(
                replies >= reduction::MIN_PLAYED,
                "{replies} replies to {}",
                mv.to_usi_owned()
            );
            board.undo_move(mv, undo);
        }

        let d = u32::try_from(reduction::MIN_DEPTH + 2).expect("a small depth");
        let (_, lines) = run(args, depth(d));
        assert!(!lines.is_empty(), "the search reported nothing");
    }

    /// A node far enough ahead passes instead of searching its moves, as a
    /// node-count tripwire.
    ///
    /// **The fixture and the depth are load-bearing**: they are where removing
    /// the pass costs more than any other mutation the tripwires here name, so
    /// this ceiling does not fire on any of them.
    ///
    /// Sabotage: raise `null::MIN_DEPTH` past every depth a search reaches and
    /// this goes from 9 526 nodes to 33 501, which is red on the ceiling
    /// below. The highest of the others is removing futility, at 15 632.
    #[test]
    fn a_node_far_enough_ahead_passes() {
        let (_, lines) = run("startpos", depth(7));
        let last = lines.last().expect("an iteration finished");
        assert!(field(last, "nodes") < 23_000, "no node is passing: {last}");
    }

    /// A repetition counts no position from before the latest pass.
    ///
    /// A pass is not a move, so positions on either side of one are never two
    /// occurrences in a game: shuffling back to a position reached before the
    /// pass is not the fourth time it has stood on the board.
    #[test]
    fn a_repetition_never_counts_a_position_from_before_a_pass() {
        let entry = |key| HistoryEntry {
            key,
            hands: [Hand::default(); 2],
            in_check: false,
        };
        let mut searcher = searcher();
        searcher.path = [1, 2, 1, 2, 1, 2, 1].map(entry).to_vec();
        assert_eq!(
            searcher.verdict(),
            Some(repetition::Repetition::Draw),
            "the shuffle is a repetition with no pass in it"
        );
        searcher.pass_floor = 1;
        assert_eq!(
            searcher.verdict(),
            None,
            "a position before the pass counted"
        );
    }

    /// Where losing futility costs more than any ordering, reduction or pass
    /// mutation the tripwires name: found by playing those mutations over the
    /// first 60 lines of `openings-v3` at depths 5 to 7, and keeping the line
    /// where removing futility stood furthest above all of them.
    const FUTILITY_FIXTURE: &str = "startpos moves 7g7f 8c8d 2g2f 4a3b 2f2e 8d8e 8h7g \
         3c3d 6g6f 2b3c 3i4h 6c6d 7i7h 3a4b 4i5h 7a6b 3g3f 6b6c 5g5f 4c4d";

    /// Quiet moves that cannot reach alpha are skipped, as a node-count
    /// tripwire.
    ///
    /// Sabotage: make `futility::bound` return `None` and this goes from 3 972
    /// nodes to 6 935, which is red on the ceiling below. Every ordering,
    /// reduction and pass mutation the tripwires name stays under it, the
    /// highest at 5 442, without the reduction; so does dropping the capture
    /// sort in `order_captures`, at 3 974.
    ///
    /// ⚠️ **It cannot see the depth-2 half.** Taking futility back to depth 1
    /// gives 4 068, below the highest of those, which the ceiling has to stay
    /// above, so no ceiling on this fixture catches it; the frozen `bench`
    /// counts do, and so does
    /// [`a_killer_is_searched_before_the_quiet_moves_around_it`].
    #[test]
    fn quiet_moves_that_cannot_reach_alpha_are_skipped() {
        let (_, lines) = run(FUTILITY_FIXTURE, depth(5));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "nodes") < 6_150,
            "futile quiet moves are being searched: {last}"
        );
    }

    /// A pawn that promotes onto an empty square is not quiet, so futility
    /// never skips it: the reply that promotes is searched after its node's
    /// alpha has risen, which is where a skip would land.
    ///
    /// Sabotage: drop `!is_promoting()` from `MoveBuf::is_quiet`, or test
    /// `i >= quiets_from` instead of `quiet` where the bound is taken, and
    /// either reports `cp -765`.
    #[test]
    fn a_promotion_that_takes_nothing_is_not_skipped() {
        let args = "sfen 8k/9/9/4P4/2p6/3S5/9/9/K8 w - 1";
        let (_, lines) = run(args, depth(2));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "cp") < -1000,
            "a promotion was skipped as quiet: {last}"
        );
        // The property the fixture is here for: the line's reply promotes
        // onto an empty square.
        let pv = pv_of(last);
        let mut replay = game(args);
        replay.push_usi_move(pv[0]).expect("the line is playable");
        let reply = <Move as shogi_usi_parser::FromUsi>::from_usi(pv[1]).expect("a usi move");
        let Move::Normal { to, promote, .. } = reply else {
            panic!("the reply is a drop: {last}");
        };
        assert!(
            promote && replay.position().piece_at(to).is_none(),
            "the reply is not a promotion onto an empty square: {last}"
        );
    }

    /// A capture is not quiet, so futility never skips it.
    ///
    /// ⚠️ **A score, not a property, is all this asserts**: on positions small
    /// enough to explain, every capture is searched while alpha is still at
    /// minus infinity, ahead of anything a skip could compare it with. The
    /// line is one where the two sabotages below move the score.
    ///
    /// Sabotage: drop `index >= quiets_from` from `MoveBuf::is_quiet`, or test
    /// `!mv.is_promoting()` instead of `quiet` where the bound is taken, and
    /// either reports `cp 100`.
    #[test]
    fn a_capture_is_not_skipped() {
        const ARGS: &str = "startpos moves 2g2f 4a3b 2f2e 8c8d 7g7f 8d8e 8h7g 9c9d 9g9f \
             1c1d 1g1f 3c3d";
        let (_, lines) = run(ARGS, depth(5));
        let last = lines.last().expect("an iteration finished");
        assert!(
            field(last, "cp") <= 0,
            "a capture was skipped as quiet: {last}"
        );
    }

    /// …and `usinewgame` takes it away again, because the next game's positions
    /// are not merely stale — the entries describe a different tree.
    ///
    /// Sabotage: make `new_game` a no-op and the second count drops.
    #[test]
    fn usinewgame_empties_the_table() {
        let (first, second) = twice(1, "startpos", depth(6), Searcher::new_game);
        assert_eq!(first, second, "entries survived `usinewgame`");
    }

    /// A resize does too — an operator changing the configuration mid-session
    /// must not leave the search reading entries from the old table.
    ///
    /// **The resize is to the size the searcher already has**, so what is
    /// measured is the clearing rather than the sizing: a different size also
    /// empties the table, and moves the count for its own reason.
    #[test]
    fn resizing_the_hash_empties_the_table() {
        for mb in [1, 2] {
            let (first, second) = twice(mb, "startpos", depth(6), |s| s.set_hash_mb(mb));
            assert_eq!(first, second, "entries survived a resize at {mb} MiB");
        }
    }

    /// `hashfull` is real data rather than a constant: zero while nothing has
    /// been stored, and above zero once the search has filled some of the table.
    ///
    /// **Depth 1 is genuinely zero**: the root dispatches its children
    /// straight into quiescence, which does not touch the table.
    ///
    /// **[`searcher`]'s one MiB is load-bearing for the second row**: at the
    /// advertised default a search this shallow fills so little of the table
    /// that this reads zero permille, so the same assertion there could not pass.
    ///
    /// Sabotage: report a constant.
    #[test]
    fn hashfull_reports_the_table_filling_up() {
        let (_, lines) = run("startpos", depth(6));
        assert_eq!(field(&lines[0], "hashfull"), 0, "{}", lines[0]);
        let last = lines.last().expect("an iteration finished");
        assert!(field(last, "hashfull") > 0, "{last}");
        assert!(field(last, "hashfull") <= 1_000, "{last}");
    }

    /// The rule [`cuts`] exists for, as a table.
    ///
    /// ⚠️ **A unit test on the rule itself**, because it pins the rule rather
    /// than today's route to it. `a_published_line_is_as_long_as_the_depth_it_claims`
    /// is the end-to-end half, and it does fire: an earlier sweep that reported
    /// no end-to-end consequence had simply not reached the fixture.
    ///
    /// Sabotage: `Bound::Exact => true`.
    #[test]
    fn a_hit_cuts_only_where_it_lands_on_or_past_a_window_edge() {
        let window = Window {
            alpha: Score::cp(-50),
            beta: Score::cp(50),
        };
        let hit = |bound, cp| Hit {
            score: Score::cp(cp),
            depth: 0,
            bound,
            mv: None,
        };

        // Strictly inside: nothing may cut, an exact score included — this node
        // still owes its parent a line.
        for bound in [Bound::Upper, Bound::Lower, Bound::Exact] {
            for cp in [-49, 0, 49] {
                assert!(!cuts(&hit(bound, cp), &window), "{bound:?} at {cp} cp");
            }
        }
        // At or past an edge, each bound cuts on the side it proves and not on
        // the other. Inclusive: a score *equal* to β is a fail-high, which is
        // what makes this agree with the search's own `alpha >= beta`.
        for cp in [50, 51, 5_000] {
            assert!(cuts(&hit(Bound::Lower, cp), &window), "{cp} cp");
            assert!(cuts(&hit(Bound::Exact, cp), &window), "{cp} cp");
            assert!(!cuts(&hit(Bound::Upper, cp), &window), "{cp} cp");
        }
        for cp in [-50, -51, -5_000] {
            assert!(cuts(&hit(Bound::Upper, cp), &window), "{cp} cp");
            assert!(cuts(&hit(Bound::Exact, cp), &window), "{cp} cp");
            assert!(!cuts(&hit(Bound::Lower, cp), &window), "{cp} cp");
        }
    }

    /// A published line is as long as the depth it claims.
    ///
    /// **This is the end-to-end half of the transposition table's refusal to
    /// return an exact score strictly inside the window.** That rule exists to
    /// stop a node publishing a move with nothing behind it, and until this
    /// test it had no fixture: the whole workspace stayed green with a line a
    /// move short, which is why its own doc used to say no end-to-end test
    /// caught it.
    ///
    /// **For the table's rule, the two lone kings at eight plies is the row
    /// that makes it able to fail**, and the depth is load-bearing with it.
    /// Nothing is captured and no line ends, so the two kings shuffle and every
    /// position on the board transposes into every other — which is what fills
    /// the table with the exact scores the rule refuses. The openings are here
    /// to show the property is not peculiar to that board.
    ///
    /// **Mate lines are excluded and that is what makes the rest assertable** —
    /// a mate ends the game, so its line stops where the game does. The mate
    /// ladder asserts those lengths instead.
    ///
    /// Sabotage, both red here: `Bound::Exact => true` in [`cuts`] takes the two
    /// lone kings at depth eight from eight published moves to seven; scouting
    /// [`negamax_root`]'s own move list publishes one move for a depth-4
    /// search.
    ///
    /// [`negamax_root`]: NegamaxSearcher::negamax_root
    #[test]
    fn a_published_line_is_as_long_as_the_depth_it_claims() {
        const LONE_KINGS: &str = "sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1";
        for (args, deepest) in [
            (LONE_KINGS, 8),
            ("startpos", 6),
            ("startpos moves 7g7f 3c3d", 6),
            (DROP_HEAVY_FIXTURE, 4),
        ] {
            for d in 1..=deepest {
                let (_, lines) = run(args, depth(d));
                let last = lines.last().expect("an iteration finished");
                if last.contains(" score mate ") {
                    continue;
                }
                let claimed = field(last, "depth");
                let published = i64::try_from(pv_of(last).len()).expect("short pv");
                assert!(
                    published >= claimed,
                    "depth {claimed} published {published} moves: {last}"
                );
            }
        }
    }

    /// A scout is one point wide, and stays one point wide through the
    /// negation [`NegamaxSearcher::child`] applies on the way down.
    ///
    /// **The negation is the half worth asserting.** The width is what makes
    /// the move loop's `score < window.beta` empty at a node already searching
    /// on a scout, and a window that widened when it changed sides would give
    /// such a node an interior to re-search itself in.
    ///
    /// Sabotage: `beta: alpha + 2` fails the width assertion and reddens
    /// [`a_scout_window_leaves_no_exact_score_uncut`] besides. `beta: alpha`
    /// reddens both of those and `the_transposition_move_is_searched_first`
    /// as well.
    #[test]
    fn a_scout_is_one_point_wide_from_either_side() {
        // ⚠️ **The mate and repetition rows are the ones the width is least
        // obvious on**, and the search does reach them: a `debug_assert` that
        // `alpha` is never a mate score panics in the mate ladder.
        let alphas = [
            Score::cp(-5_000),
            Score::cp(-1),
            Score::ZERO,
            Score::cp(1),
            Score::cp(5_000),
            Score::REPETITION,
            -Score::REPETITION,
            Score::mate_in(1),
            Score::mated_in(3),
        ];
        for alpha in alphas {
            let window = Window::scout(alpha);
            assert_eq!(window.alpha, alpha, "{alpha:?}");
            assert_eq!(window.beta.get() - window.alpha.get(), 1, "{alpha:?}");
            let flipped = -window;
            // Both halves: the width survives, and the sides really did swap.
            assert_eq!(flipped.beta.get() - flipped.alpha.get(), 1, "{alpha:?}");
            assert_eq!(flipped.alpha, -window.beta, "{alpha:?}");
            assert_eq!(flipped.beta, -window.alpha, "{alpha:?}");
        }
    }

    /// A scout window has no strict inside, so the restriction above has
    /// nothing to refuse there: an `Exact` hit always lands on or past an
    /// edge, and always cuts.
    ///
    /// **This is a property of [`Window::scout`]'s width rather than of
    /// `cuts`**, which is why it is asserted over a scout window rather than a
    /// hand-built one: it goes red the day the scout gains an interior, and an
    /// interior is what would let a scouted node return without the line its
    /// parent then publishes. Sabotage: widen `scout` to `alpha + 2` and the
    /// score between the edges stops cutting.
    ///
    /// ⚠️ **The other two arms are unchanged and are asserted as such** — a
    /// `Lower` bound still proves only the β side and an `Upper` only the α
    /// side, so "no strict inside" is not "everything cuts".
    #[test]
    fn a_scout_window_leaves_no_exact_score_uncut() {
        let window = Window::scout(Score::cp(0));
        let hit = |bound, cp| Hit {
            score: Score::cp(cp),
            depth: 0,
            bound,
            mv: None,
        };
        for cp in [-5_000, -1, 0, 1, 2, 5_000, Score::MATE.get()] {
            assert!(cuts(&hit(Bound::Exact, cp), &window), "exact at {cp} cp");
            assert_eq!(cuts(&hit(Bound::Lower, cp), &window), cp >= 1, "{cp} cp");
            assert_eq!(cuts(&hit(Bound::Upper, cp), &window), cp <= 0, "{cp} cp");
        }
    }

    /// Whose clock a derived allowance reads.
    ///
    /// Sabotage: swap the arms.
    #[test]
    fn a_derived_allowance_reads_the_clock_of_the_side_to_move() {
        let limits = Limits {
            btime: Some(Duration::from_secs(450)),
            wtime: Some(Duration::from_secs(45)),
            ..Limits::default()
        };
        // Against `MOVE_HORIZON` rather than a written-out number, so an SPRT
        // that retunes the divisor does not have to edit this test.
        assert_eq!(
            Budget::allowance(&limits, Color::Black, Duration::ZERO),
            Some(Duration::from_secs(450) / MOVE_HORIZON)
        );
        assert_eq!(
            Budget::allowance(&limits, Color::White, Duration::ZERO),
            Some(Duration::from_secs(45) / MOVE_HORIZON)
        );
    }

    /// The byoyomi period is spent before any main time is.
    ///
    /// Sabotage: derive the allowance from main time alone and this position —
    /// main time gone, ten seconds of byoyomi in hand — answers instantly and
    /// leaves all ten unused. It is the ordinary shape of a long game's endgame,
    /// not an edge case.
    #[test]
    fn a_derived_allowance_spends_the_byoyomi_first() {
        let ten = Duration::from_secs(10);
        assert_eq!(
            Budget::allowance(
                &Limits {
                    btime: Some(Duration::ZERO),
                    byoyomi: Some(ten),
                    ..Limits::default()
                },
                Color::Black,
                Duration::ZERO,
            ),
            Some(ten)
        );
    }

    /// A `go` carrying only the opponent's clock names no budget for the mover.
    ///
    /// Sabotage: test `limits.btime.is_none() && limits.wtime.is_none()` instead
    /// of the mover's own field. The allowance becomes `Some(ZERO)` rather than
    /// `None` — which is not "nothing named" but "no time left", and because a
    /// deadline exists it also lifts the ceiling off `DEFAULT_DEPTH`, so from
    /// the initial position the engine answers from depth 1 where it used to
    /// search four plies.
    /// ⚠️ Reachable from a conforming GUI: `parse_go` leaves an unparseable
    /// field unset rather than refusing the `go`.
    #[test]
    fn only_the_movers_clock_names_a_budget_for_the_mover() {
        let minute = Some(Duration::from_secs(60));
        let one_sided = Limits {
            wtime: minute,
            ..Limits::default()
        };
        assert_eq!(
            Budget::allowance(&one_sided, Color::Black, Duration::ZERO),
            None
        );
        assert_eq!(
            Budget::allowance(&one_sided, Color::White, Duration::ZERO),
            Some(Duration::from_secs(60) / MOVE_HORIZON)
        );

        // The ceiling follows, which is the half that costs the plies.
        let signals = SearchSignals::new();
        let ceiling = |mover| {
            Budget::new(&one_sided, &signals, Duration::ZERO, mover, Duration::ZERO).max_depth
        };
        assert_eq!(ceiling(Color::Black), DEFAULT_DEPTH);
        assert_eq!(ceiling(Color::White), MAX_DEPTH);
    }

    /// When the margin binds, and the two ways it must not.
    ///
    /// The main-time and increment cases are what pin the margin to the
    /// *cap*: take it off the spend instead and both move — the first to 30 ms
    /// less, the second to `Some(100ms)` — while the byoyomi and `movetime`
    /// cases do not.
    #[test]
    fn the_margin_comes_off_a_derived_allowance_and_not_off_movetime() {
        let margin = Duration::from_millis(30);
        let byoyomi = |d| Limits {
            byoyomi: Some(d),
            ..Limits::default()
        };

        // Slack in hand: delivery cannot flag, so nothing is held back.
        let main = Duration::from_secs(300);
        assert_eq!(
            Budget::allowance(
                &Limits {
                    btime: Some(main),
                    ..Limits::default()
                },
                Color::Black,
                margin,
            ),
            Some(main / MOVE_HORIZON)
        );

        // An increment is credited *after* the move, so it cannot be spent
        // before it and the cap is what catches that.
        assert_eq!(
            Budget::allowance(
                &Limits {
                    btime: Some(Duration::from_millis(100)),
                    binc: Some(Duration::from_secs(5)),
                    ..Limits::default()
                },
                Color::Black,
                margin,
            ),
            Some(Duration::from_millis(70))
        );

        assert_eq!(
            Budget::allowance(&byoyomi(Duration::from_millis(200)), Color::Black, margin),
            Some(Duration::from_millis(170))
        );
        // A margin wider than the clock saturates. ⚠️ A minimum thinking time
        // put back here would re-create the overrun the margin exists to remove.
        assert_eq!(
            Budget::allowance(&byoyomi(Duration::from_millis(10)), Color::Black, margin),
            Some(Duration::ZERO)
        );

        // `movetime n` is a caller holding its own clock and saying "spend n".
        // ⚠️ `movetime 0` is an expired budget, not the absence of one: were it
        // `None` this `go` would name no budget at all and fall back to
        // `DEFAULT_DEPTH`.
        for spend in [Duration::from_millis(10), Duration::ZERO] {
            assert_eq!(
                Budget::allowance(
                    &Limits {
                        movetime: Some(spend),
                        ..Limits::default()
                    },
                    Color::Black,
                    margin,
                ),
                Some(spend)
            );
        }
    }

    /// A search under a derived allowance stops itself, between the first
    /// iteration and the last.
    ///
    /// **Off the calling thread's wall clock entirely.** The budget is spent
    /// by *reading* the clock, so this asserts the deadline reaches the search
    /// without the test measuring the machine it runs on.
    #[test]
    fn a_derived_allowance_ends_the_deepening() {
        let limits = Limits {
            btime: Some(Duration::from_millis(900)),
            wtime: Some(Duration::from_millis(900)),
            ..Limits::default()
        };
        // **Off the calling thread**, because a deadline that never arrives
        // runs to `MAX_DEPTH` rather than returning — on this thread that is a
        // wedged suite attributed to whichever test the sweep was watching.
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let sink = Lines::default();
            let best =
                ticking(Duration::from_micros(20)).search(&job(game("startpos"), limits), &sink);
            let _ = tx.send((best, sink.take()));
        });
        let Ok((best, lines)) = rx.recv_timeout(Duration::from_secs(10)) else {
            panic!("the deadline never arrived");
        };

        assert!(matches!(best, BestMove::Play { .. }));
        let reached = field(lines.last().expect("reported something"), "depth");
        // An allowance that failed to be derived at all leaves `DEFAULT_DEPTH`
        // standing, which the timeout above would not notice.
        assert!(
            reached > i64::from(DEFAULT_DEPTH),
            "the clock did not lift the depth ceiling: {reached}"
        );
    }

    /// A budget carrying no deadline is never polled against a clock.
    ///
    /// Keeping the search reachable without a wall clock rests on this, and
    /// `bench` cannot see it: hoisting the reading out of [`Budget::expired`]'s
    /// `is_some_and` moves no node count, so nothing else here would go red.
    ///
    /// Sabotage: give `expired` a `now: Duration` parameter and read the clock
    /// at the three poll sites.
    #[test]
    fn a_clock_free_budget_never_reads_the_clock() {
        // One read at entry, one per `info` line. Neither comes from a poll,
        // and both are what the `info` line's `time` is built from. ⚠️ The
        // count comes from the sink rather than from the depth asked for: how
        // many iterations a *node* budget buys is a property of the tree, and
        // pinning it here would put this test at the mercy of every ordering
        // patch. That one line per iteration is published is
        // `one_info_line_per_iteration`'s claim, not this one's.
        let per_iteration = |limits| {
            let mut searcher = ticking(Duration::from_micros(20));
            let sink = Lines::default();
            searcher.search(&job(game("startpos"), limits), &sink);
            let published = u64::try_from(sink.take().len()).expect("fits");
            assert!(published > 0, "{limits:?} published nothing to count");
            assert_eq!(
                searcher.clock.reads(),
                1 + published,
                "{limits:?} read the clock from a poll"
            );
        };
        per_iteration(depth(4));
        per_iteration(Limits::default());
        per_iteration(Limits {
            nodes: Some(50_000),
            ..Limits::default()
        });
    }

    /// The delivery margin an operator set reaches the budget the search runs
    /// against.
    ///
    /// Sabotage: pass `Duration::ZERO` rather than `self.margin` to
    /// `Budget::new`, or empty `NegamaxSearcher::set_delivery_margin`.
    #[test]
    fn the_delivery_margin_reaches_the_budget() {
        let limits = Limits {
            byoyomi: Some(Duration::from_millis(50)),
            ..Limits::default()
        };
        let spend = |margin| {
            let mut searcher = ticking(Duration::from_micros(20));
            searcher.set_delivery_margin(margin);
            searcher.search(&job(game("startpos"), limits), &SilentSink);
            searcher.nodes()
        };
        // A margin as wide as the byoyomi leaves an allowance of zero.
        let margined = spend(Duration::from_millis(50));
        let unmargined = spend(Duration::ZERO);
        assert!(
            margined < unmargined,
            "the margin did not reach the search: {margined} against {unmargined}"
        );
    }

    /// A `go` naming no budget of any kind falls back to a fixed depth.
    #[test]
    fn an_unclocked_go_falls_back_to_the_default_depth() {
        let (best, lines) = run("startpos", Limits::default());
        assert!(matches!(best, BestMove::Play { .. }));
        assert_eq!(
            i64::from(DEFAULT_DEPTH),
            field(lines.last().expect("reported something"), "depth")
        );
    }

    /// A searcher evaluating with `raw`.
    fn networked(raw: &Raw) -> NegamaxSearcher {
        let mut searcher = searcher();
        searcher.set_network(Some(Arc::new(raw.load())));
        searcher
    }

    /// What `searcher` reports searching `args`, without `time` and `nps`, so
    /// that two searches compare.
    fn report(searcher: &mut NegamaxSearcher, args: &str, limits: Limits) -> Vec<String> {
        let sink = Lines::default();
        let _ = searcher.search(&job(game(args), limits), &sink);
        sink.take()
            .iter()
            .map(|line| {
                let mut kept = Vec::new();
                let mut tokens = line.split_whitespace();
                while let Some(token) = tokens.next() {
                    if token == "time" || token == "nps" {
                        tokens.next();
                    } else {
                        kept.push(token);
                    }
                }
                kept.join(" ")
            })
            .collect()
    }

    /// Every evaluation a search makes with a network reads the accumulator
    /// its board refreshes to, for its side to move, including at nodes a
    /// pass reached, in check and in quiescence, which the counts assert were
    /// evaluated at.
    #[test]
    fn every_evaluation_reads_the_accumulator_its_board_refreshes_to() {
        let (l1, l2, l3) = SIMD_SHAPE;
        let raw = Raw::random(&mut Rng::new(8), l1, l2, l3);
        for (args, d) in [("startpos", 5), (DROP_HEAVY_FIXTURE, 4)] {
            let mut searcher = networked(&raw);
            searcher.nnue.as_mut().expect("a network").start_audit();
            let _ = searcher.search(&job(game(args), depth(d)), &SilentSink);
            let audit = searcher.nnue.as_ref().expect("a network").audit();
            assert!(audit.evaluations() > 0, "{args}: nothing was evaluated");
            assert!(
                audit.after_pass() > 0,
                "{args}: nothing was evaluated after a pass"
            );
            assert!(
                audit.in_check() > 0,
                "{args}: nothing was evaluated in check"
            );
            assert!(
                audit.deepest() > usize::try_from(d).expect("a small depth"),
                "{args}: nothing was evaluated past the horizon"
            );
        }
    }

    /// A root without both kings is searched by material with a network set,
    /// exactly as by a searcher without one, and the next root with both
    /// kings reads the network again.
    #[test]
    fn a_root_without_both_kings_is_searched_by_material() {
        let args = "sfen 4k4/9/9/9/9/9/9/9/9 b R 1";
        let mut engine = networked(&Raw::constant(123));
        assert_eq!(
            report(&mut engine, args, depth(3)),
            report(&mut searcher(), args, depth(3))
        );
        let lines = report(&mut engine, "startpos", depth(1));
        let last = lines.last().expect("an iteration finished");
        assert_eq!(field(last, "cp"), -123, "{last}");
    }

    /// A network set between searches is read by the next one as if it had
    /// been the searcher's first: that search, not the setting, empties the
    /// table of what the last one filed. `None` goes back to material.
    ///
    /// Sabotage: clear the table in `set_network` and the `hashfull` assertion
    /// fails; drop the stale clear from `Table::new_search` and the comparison
    /// with `fresh` fails.
    #[test]
    fn a_new_network_replaces_the_old_one_entirely() {
        let a = Raw::random(&mut Rng::new(4), 8, 4, 4);
        let b = Raw::random(&mut Rng::new(5), 8, 4, 4);
        let mut swapped = networked(&a);
        let first = report(&mut swapped, "startpos", depth(5));
        let filed = swapped.tt.hashfull();
        assert!(filed > 0, "the first search filed nothing");
        swapped.set_network(Some(Arc::new(b.load())));
        assert_eq!(
            swapped.tt.hashfull(),
            filed,
            "setting a network emptied the table itself"
        );

        let fresh = report(&mut networked(&b), "startpos", depth(5));
        assert_ne!(first, fresh, "the two networks search alike");
        assert_eq!(report(&mut swapped, "startpos", depth(5)), fresh);

        swapped.set_network(None);
        assert_eq!(
            report(&mut swapped, "startpos", depth(5)),
            report(&mut searcher(), "startpos", depth(5))
        );
    }

    /// A node a pass reached does not pass back under a network, which,
    /// unlike material, can put both sides of a pass ahead of their betas.
    /// The assertion is `Nnue::before_pass`'s.
    ///
    /// **The network and the depth are load-bearing**: they are where such a
    /// node would pass back, which the count asserts.
    ///
    /// Sabotage: drop `!after_pass` from `null::may_pass`, or keep `pass` from
    /// raising `pass_floor`, and `Nnue::before_pass`'s assertion fires.
    #[test]
    fn a_pass_never_answers_a_pass_under_a_network() {
        let mut searcher = networked(&Raw::random(&mut Rng::new(3), 2, 2, 2));
        let _ = searcher.search(&job(game("startpos"), depth(7)), &SilentSink);
        assert!(
            searcher.passes_refused > 0,
            "no node here would have passed back"
        );
    }

    /// An evaluation past the band reaches the root at the band's edge, and
    /// not as a mate or a repetition.
    #[test]
    fn an_evaluation_past_the_band_is_reported_inside_it() {
        let lines = report(
            &mut networked(&Raw::constant(i32::MAX)),
            "startpos",
            depth(1),
        );
        let last = lines.last().expect("an iteration finished");
        assert_eq!(
            field(last, "cp"),
            -i64::from((Score::REPETITION - 1).get()),
            "{last}"
        );
    }

    /// Under a network a depth-1 node takes depth 2's futility margin. On two
    /// lone kings material and `constant(0)` both evaluate everything at
    /// zero, so the margin is the one difference between the two searches,
    /// and the network's skips fewer moves. A depth-2 search is the
    /// shallowest with depth-1 nodes.
    #[test]
    fn a_network_skips_fewer_quiet_moves_at_depth_one() {
        let args = "sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1";
        let material = report(&mut searcher(), args, depth(2));
        let network = report(&mut networked(&Raw::constant(0)), args, depth(2));
        let (material, network) = (
            material.last().expect("an iteration finished"),
            network.last().expect("an iteration finished"),
        );
        assert_eq!(field(material, "cp"), 0, "{material}");
        assert_eq!(field(network, "cp"), 0, "{network}");
        assert!(
            field(network, "nodes") > field(material, "nodes"),
            "{network} against {material}"
        );
    }

    /// A search reading a network stops at the node that reaches its node
    /// limit. **The limit is what makes it able to fail**: a search by
    /// material passes it, which is asserted.
    ///
    /// Sabotage: drop `polls`'s network arm, or put `qsearch`'s poll back on
    /// the interval, and the network search passes the limit too. `negamax`'s
    /// poll on the interval leaves this green.
    #[test]
    fn a_network_search_stops_at_the_node_that_reaches_its_limit() {
        const LIMIT: u64 = 10;
        let limits = Limits {
            nodes: Some(LIMIT),
            ..Limits::default()
        };
        let mut material = searcher();
        let _ = material.search(&job(game("startpos"), limits), &SilentSink);
        assert!(
            material.nodes() > LIMIT,
            "a search by material stops at {LIMIT} too"
        );
        let mut networked = networked(&Raw::constant(0));
        let _ = networked.search(&job(game("startpos"), limits), &SilentSink);
        assert_eq!(networked.nodes(), LIMIT);
    }
}
