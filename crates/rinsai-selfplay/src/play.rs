//! One self-play game: a random opening, then a player answering both sides
//! until a rule ends the game, with every position it labelled recorded.

use std::ops::RangeInclusive;
use std::sync::Arc;

use rinsai_game::{Outcome, can_declare};
use rinsai_search::{
    BestMove, Limits, NegamaxSearcher, Score, SearchJob, SearchSignals, Searcher, SilentSink,
};
use shogi_core::{Color, Move, PartialPosition};

use crate::record::{self, GameResult, RECORD_BYTES};
use crate::rng::Stream;

/// What a player answers a position with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// A move, with the label of the position it was played from: `None`
    /// leaves the position unrecorded.
    Play { mv: Move, score: Option<Score> },
    /// 入玉宣言.
    Declare,
    /// No legal move.
    NoMove,
}

/// Something that answers positions for both sides. [`EnginePlayer`] is the
/// real one; tests script them.
pub(crate) trait Player {
    /// Clears whatever carries between games.
    fn new_game(&mut self);
    fn answer(&mut self, game: &rinsai_search::Game) -> Result<Answer, String>;
}

/// One searcher playing both sides to a fixed depth, within a node budget if
/// it has one.
#[derive(Debug)]
pub(crate) struct EnginePlayer {
    searcher: NegamaxSearcher,
    depth: u32,
    budget: Option<u64>,
    nodes: u64,
}

impl EnginePlayer {
    /// Refused unless the table is `hash_mb` MiB, at least one: the searcher
    /// silently takes another size, whose labels can differ from the
    /// dataset's.
    pub(crate) fn new(depth: u32, budget: Option<u64>, hash_mb: usize) -> Result<Self, String> {
        let searcher = NegamaxSearcher::with_hash_mb(hash_mb);
        let got = searcher.hash_mb();
        if hash_mb == 0 || got != hash_mb {
            return Err(format!(
                "a {hash_mb} MiB table was asked for; the searcher has {got} MiB"
            ));
        }
        Ok(Self {
            searcher,
            depth,
            budget,
            nodes: 0,
        })
    }

    /// Nodes searched over this player's whole life. Caller: the per-shard
    /// progress line.
    pub(crate) fn nodes(&self) -> u64 {
        self.nodes
    }
}

impl Player for EnginePlayer {
    fn new_game(&mut self) {
        self.searcher.new_game();
    }

    /// Plays and labels the deepest iteration that searched every root move,
    /// [`NegamaxSearcher::completed`]: ⚠️ never one the budget stopped, whose
    /// move and score cover only some root moves. A position whose depth 1
    /// the budget stopped gets the search's answer and no label; a search that
    /// finished no iteration otherwise is an error.
    fn answer(&mut self, game: &rinsai_search::Game) -> Result<Answer, String> {
        let job = SearchJob {
            id: 0,
            game: game.clone(),
            limits: Limits {
                depth: Some(self.depth),
                nodes: self.budget,
                ..Limits::default()
            },
            signals: Arc::new(SearchSignals::new()),
        };
        let best = self.searcher.search(&job, &SilentSink);
        self.nodes += self.searcher.nodes();
        Ok(match best {
            BestMove::Play { mv, .. } => match self.searcher.completed() {
                Some((mv, score)) => Answer::Play {
                    mv,
                    score: Some(score),
                },
                None if self
                    .budget
                    .is_some_and(|budget| self.searcher.nodes() >= budget) =>
                {
                    Answer::Play { mv, score: None }
                }
                None => {
                    return Err(
                        "a search finished no iteration, and no budget stopped it".to_owned()
                    );
                }
            },
            BestMove::Win => Answer::Declare,
            BestMove::Resign => Answer::NoMove,
        })
    }
}

/// A position held twice in lockstep: by the referee, and by the game the
/// player searches.
#[derive(Debug)]
pub(crate) struct Board {
    referee: rinsai_game::Game,
    search: rinsai_search::Game,
}

impl Board {
    pub(crate) fn startpos() -> Self {
        Self {
            referee: rinsai_game::Game::startpos(),
            search: rinsai_search::Game::from_startpos(),
        }
    }

    fn play(&mut self, mv: Move) -> Result<(), String> {
        let sfen = self.referee.position().to_sfen_owned();
        self.referee
            .play(mv)
            .map_err(|e| format!("the referee refused {mv:?} in sfen {sfen}: {e}"))?;
        self.search
            .push_move(mv)
            .map_err(|e| format!("the search refused {mv:?} in sfen {sfen}: {e}"))
    }
}

/// Where a game is, for a failure to name.
#[derive(Debug, Default)]
pub(crate) struct Trace {
    pub(crate) ply: usize,
    pub(crate) sfen: String,
}

/// How a game went.
#[derive(Debug)]
pub(crate) enum Played {
    /// The opening ended the game or made a declaration available. Nothing
    /// is recorded.
    Void,
    Finished {
        outcome: Outcome,
        records: Vec<[u8; RECORD_BYTES]>,
    },
}

/// Plays `plies` uniformly random legal moves from the initial position,
/// drawing the count from `plies` first. `None` when the result is void.
/// `trace` names each position before its move is played.
pub(crate) fn random_opening(
    stream: &mut Stream,
    plies: RangeInclusive<u32>,
    trace: &mut Trace,
) -> Result<Option<Board>, String> {
    let (low, high) = plies.into_inner();
    let span = usize::try_from(high - low).expect("a small range") + 1;
    let count = low as usize + stream.below(span);
    let mut board = Board::startpos();
    for _ in 0..count {
        trace.ply = board.referee.ply();
        trace.sfen = board.referee.position().to_sfen_owned();
        let mut moves = board.search.position().legal_moves();
        if moves.is_empty() {
            return Ok(None);
        }
        // shunsai's order is unspecified; the draw must not depend on it.
        moves.sort_by_key(|&mv| record::move_code(mv));
        board.play(moves[stream.below(moves.len())])?;
        if board.referee.outcome().is_some() {
            return Ok(None);
        }
    }
    for color in Color::all() {
        let mut asked = board.referee.position().clone();
        asked.side_to_move_set(color);
        if can_declare(&asked, color).is_ok() {
            return Ok(None);
        }
    }
    Ok(Some(board))
}

/// Plays `board` out with `player` answering both sides, then encodes every
/// position it answered with a labelled move.
///
/// A game reaching `max_plies` from the initial position is a draw.
pub(crate) fn play_from(
    mut board: Board,
    player: &mut dyn Player,
    max_plies: usize,
    trace: &mut Trace,
) -> Result<Played, String> {
    let mut labels: Vec<(usize, Score)> = Vec::new();
    let outcome = loop {
        if let Some(outcome) = board.referee.outcome() {
            break outcome;
        }
        if board.referee.ply() >= max_plies {
            board.referee.max_moves();
            break Outcome::MaxMoves;
        }
        trace.ply = board.referee.ply();
        trace.sfen = board.referee.position().to_sfen_owned();
        match player.answer(&board.search)? {
            Answer::Play { mv, score } => {
                if let Some(score) = score {
                    labels.push((board.referee.ply(), score));
                }
                board.play(mv)?;
            }
            Answer::Declare => {
                let mover = board.referee.side_to_move();
                can_declare(board.referee.position(), mover)
                    .map_err(|e| format!("the player declared and the referee refused it: {e}"))?;
                board.referee.declare(mover);
            }
            Answer::NoMove => return Err("no move in a game the referee calls live".to_owned()),
        }
    };

    let mut records = Vec::with_capacity(labels.len());
    for (ply, score) in labels {
        let position: &PartialPosition = &board.referee.positions()[ply];
        let mv = board.referee.moves()[ply].mv;
        let result = result_for(outcome, position.side_to_move())?;
        trace.ply = ply;
        trace.sfen = position.to_sfen_owned();
        records.push(record::encode(position, score, mv, result).map_err(|e| e.to_string())?);
    }
    Ok(Played::Finished { outcome, records })
}

/// `outcome`'s result for `mover`. Only the endings self-play reaches.
fn result_for(outcome: Outcome, mover: Color) -> Result<GameResult, String> {
    let won = |winner: Color| {
        if winner == mover {
            GameResult::Win
        } else {
            GameResult::Loss
        }
    };
    match outcome {
        Outcome::Checkmate { winner } | Outcome::Declaration { winner } => Ok(won(winner)),
        Outcome::PerpetualCheck { loser } => Ok(won(loser.flip())),
        Outcome::Repetition | Outcome::MaxMoves => Ok(GameResult::Draw),
        other => Err(format!("{other} cannot end a self-play game")),
    }
}

/// Game `game` of a run seeded `seed`: its opening, then `player` from a
/// fresh table.
pub(crate) fn play_game(
    player: &mut dyn Player,
    seed: u64,
    game: u64,
    random_plies: RangeInclusive<u32>,
    max_plies: usize,
    trace: &mut Trace,
) -> Result<Played, String> {
    let mut stream = crate::rng::game_stream(seed, game);
    let Some(board) = random_opening(&mut stream, random_plies, trace)? else {
        return Ok(Played::Void);
    };
    player.new_game();
    play_from(board, player, max_plies, trace)
}

#[cfg(test)]
mod tests {
    use rinsai_game::move_from_usi;

    use super::*;
    use crate::record::{Label, decode};

    fn board(sfen: &str) -> Board {
        let partial = rinsai_game::Game::from_usi_position(&format!("sfen {sfen}"))
            .expect("parses")
            .position()
            .clone();
        Board {
            referee: rinsai_game::Game::from_position(partial.clone()).expect("representable"),
            search: rinsai_search::Game::from_partial(partial).expect("valid"),
        }
    }

    /// Answers from a script of USI tokens, each scored by its index unless
    /// the index is in `unlabelled`.
    struct Scripted {
        tokens: Vec<&'static str>,
        asked: usize,
        unlabelled: Vec<usize>,
    }

    impl Scripted {
        fn new(tokens: &[&'static str]) -> Self {
            Self {
                tokens: tokens.to_vec(),
                asked: 0,
                unlabelled: Vec::new(),
            }
        }
    }

    impl Player for Scripted {
        fn new_game(&mut self) {}

        fn answer(&mut self, game: &rinsai_search::Game) -> Result<Answer, String> {
            let token = self.tokens.get(self.asked).ok_or("the script ran out")?;
            let score = (!self.unlabelled.contains(&self.asked))
                .then(|| Score::cp(i32::try_from(self.asked).expect("short")));
            self.asked += 1;
            Ok(match *token {
                "win" => Answer::Declare,
                "resign" => Answer::NoMove,
                token => Answer::Play {
                    mv: move_from_usi(token, game.side_to_move()).expect("a USI move"),
                    score,
                },
            })
        }
    }

    fn finished(played: Result<Played, String>) -> (Outcome, Vec<record::Record>) {
        match played.expect("the game finished") {
            Played::Finished { outcome, records } => (
                outcome,
                records
                    .iter()
                    .map(|r| decode(r).expect("decodes"))
                    .collect(),
            ),
            Played::Void => panic!("void"),
        }
    }

    const SHUFFLE: [&str; 4] = ["2h3h", "8b7b", "3h2h", "7b8b"];

    /// The fourth arrival at the initial position is ply 12: twelve records,
    /// all draws, each the position its move was played from.
    #[test]
    fn a_rook_shuffle_is_a_draw_at_ply_twelve() {
        let script: Vec<&str> = SHUFFLE.iter().copied().cycle().take(16).collect();
        let (outcome, records) = finished(play_from(
            Board::startpos(),
            &mut Scripted::new(&script),
            512,
            &mut Trace::default(),
        ));
        assert_eq!(outcome, Outcome::Repetition);
        assert_eq!(records.len(), 12);
        for (i, r) in records.iter().enumerate() {
            assert_eq!(r.result, GameResult::Draw);
            assert_eq!(r.label, Label::Cp(i16::try_from(i).expect("short")));
            assert_eq!(shogi_core::ToUsi::to_usi_owned(&r.mv), SHUFFLE[i % 4]);
        }
    }

    /// rinsai-game's perpetual-check cycle, with the pieces its sparse board
    /// lacks in the checker's hand. The checker's records read loss.
    ///
    /// Sabotage: swapping `Win` and `Loss` in `result_for`'s `won` turned this
    /// red.
    #[test]
    fn a_perpetual_check_loses_for_the_checker() {
        let mut script = vec!["1i1a"];
        script.extend(["5a5b", "1a1b", "5b5a", "1b1a"].iter().cycle().take(12));
        let (outcome, records) = finished(play_from(
            board("4k4/9/9/9/9/9/9/9/K7R b R2B4G4S4N4L18P 1"),
            &mut Scripted::new(&script),
            512,
            &mut Trace::default(),
        ));
        assert_eq!(
            outcome,
            Outcome::PerpetualCheck {
                loser: Color::Black
            }
        );
        assert!(records.len() > 8);
        for r in &records {
            let expected = match r.position.side_to_move() {
                Color::Black => GameResult::Loss,
                Color::White => GameResult::Win,
            };
            assert_eq!(r.result, expected);
        }
    }

    /// 頭金 on a full set: Black's mate in one ends the game. The move is not
    /// named; the referee's verdict is what is asserted.
    #[test]
    fn a_mate_in_one_is_one_winning_record_in_the_mate_band() {
        let (outcome, records) = finished(play_from(
            board("4k4/9/4P4/9/9/9/9/9/4K4 b 2R2B4G4S4N4L17P 1"),
            &mut EnginePlayer::new(3, None, 1).expect("a table"),
            512,
            &mut Trace::default(),
        ));
        assert_eq!(
            outcome,
            Outcome::Checkmate {
                winner: Color::Black
            }
        );
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].result, GameResult::Win);
        assert_eq!(records[0].label, Label::Mate(1));
    }

    /// A declarable root on a full set, with moves left so the referee does
    /// not call it mate: the engine declares, the referee agrees, and nothing
    /// is recorded.
    #[test]
    fn a_declaration_ends_the_game_with_no_record() {
        let (outcome, records) = finished(play_from(
            board("GGRBKBRGG/PPPPPPPPP/9/9/9/9/9/9/4k4 b 4S4N4L9P 1"),
            &mut EnginePlayer::new(3, None, 1).expect("a table"),
            512,
            &mut Trace::default(),
        ));
        assert_eq!(
            outcome,
            Outcome::Declaration {
                winner: Color::Black
            }
        );
        assert!(records.is_empty());
    }

    /// Its depth 1 costs more than a poll interval past root move 0, so a
    /// budget of one node stops it there.
    const COSTLY: &str =
        "+R5S1l/5K1+S1/3+P1pg2/pp3s1gp/2+R1p3s/k2G1PPp1/7PP/1+bg6/5+n2L w BNL7P2nl 1";

    /// A budget that stops depth 1 still answers with a legal move, and with
    /// no label; a position whose depth 1 the same budget did not stop is
    /// labelled.
    ///
    /// Sabotage, each alone: refusing a missing label under a budget too, and
    /// labelling it 0 cp, turned this red at the first answer; never labelling
    /// under a budget, at the second.
    #[test]
    fn a_budget_that_stops_depth_one_leaves_the_position_unlabelled() {
        let mut player = EnginePlayer::new(6, Some(1), 1).expect("a table");
        let mut costly = board(COSTLY);
        let answer = player.answer(&costly.search);
        let Ok(Answer::Play { mv, score }) = answer else {
            panic!("{answer:?}");
        };
        assert_eq!(score, None, "the budget did not stop depth 1");
        costly.play(mv).expect("a legal move");

        let answer = player.answer(&Board::startpos().search);
        assert!(
            matches!(answer, Ok(Answer::Play { score: Some(_), .. })),
            "{answer:?}"
        );
    }

    /// A budget of 80 000 nodes stops an iteration here after it changed the
    /// search's answer.
    const CHANGED: &str = "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1";

    /// Under a budget that stops an iteration after it changed the search's
    /// answer, the move played is the one the label scores: the finished
    /// iteration's.
    ///
    /// ⚠️ **The budget is load-bearing**: the first assertion is what keeps
    /// the fixture able to tell the two moves apart.
    ///
    /// Sabotage: playing the search's answer with the finished iteration's
    /// label turned this red.
    #[test]
    fn a_budget_plays_the_move_its_label_scores() {
        let limits = Limits {
            depth: Some(6),
            nodes: Some(80_000),
            ..Limits::default()
        };
        let job = SearchJob {
            id: 0,
            game: board(CHANGED).search,
            limits,
            signals: Arc::new(SearchSignals::new()),
        };
        let mut searcher = NegamaxSearcher::with_hash_mb(1);
        let BestMove::Play { mv: answer, .. } = searcher.search(&job, &SilentSink) else {
            panic!("the fixture has legal moves");
        };
        let (finished, score) = searcher.completed().expect("an iteration finished");
        assert_ne!(
            answer, finished,
            "the budget left the answer alone, so this proves nothing"
        );

        let mut player = EnginePlayer::new(6, limits.nodes, 1).expect("a table");
        assert_eq!(
            player.answer(&board(CHANGED).search),
            Ok(Answer::Play {
                mv: finished,
                score: Some(score)
            })
        );
    }

    /// An unlabelled answer is played and its position left out; the others
    /// are recorded with their own moves.
    ///
    /// Sabotage, each alone: recording an unlabelled position under a made-up
    /// label turned this red at the labels; playing only labelled answers, at
    /// the referee's refusal of the next move.
    #[test]
    fn an_unlabelled_answer_is_played_and_not_recorded() {
        let mut player = Scripted::new(&["7g7f", "3c3d", "2g2f", "8c8d", "2f2e", "8d8e"]);
        player.unlabelled = vec![1, 4];
        let (outcome, records) = finished(play_from(
            Board::startpos(),
            &mut player,
            6,
            &mut Trace::default(),
        ));
        assert_eq!(outcome, Outcome::MaxMoves);
        let labels: Vec<Label> = records.iter().map(|r| r.label).collect();
        assert_eq!(labels, [0, 2, 3, 5].map(Label::Cp));
        let moves: Vec<String> = records
            .iter()
            .map(|r| shogi_core::ToUsi::to_usi_owned(&r.mv))
            .collect();
        assert_eq!(moves, ["7g7f", "2g2f", "8c8d", "8d8e"]);
    }

    /// Sabotage: deleting the `can_declare` check before `declare` turned this
    /// red.
    #[test]
    fn a_declaration_the_rules_refuse_is_an_error() {
        let played = play_from(
            Board::startpos(),
            &mut Scripted::new(&["win"]),
            512,
            &mut Trace::default(),
        );
        assert!(played.is_err(), "{played:?}");
    }

    /// Sabotage: checking the cap before the outcome turned this red, the
    /// game ending at the cap rather than in 千日手.
    #[test]
    fn the_cap_is_a_draw_and_comes_after_the_outcome() {
        let (outcome, records) = finished(play_from(
            Board::startpos(),
            &mut Scripted::new(&["7g7f", "3c3d", "2g2f", "8c8d", "2f2e", "8d8e"]),
            6,
            &mut Trace::default(),
        ));
        assert_eq!(outcome, Outcome::MaxMoves);
        assert_eq!(records.len(), 6);
        assert!(records.iter().all(|r| r.result == GameResult::Draw));

        let script: Vec<&str> = SHUFFLE.iter().copied().cycle().take(12).collect();
        let (outcome, _) = finished(play_from(
            Board::startpos(),
            &mut Scripted::new(&script),
            12,
            &mut Trace::default(),
        ));
        assert_eq!(outcome, Outcome::Repetition);
    }

    #[test]
    fn an_illegal_move_or_no_move_in_a_live_game_is_an_error() {
        for script in [&["5i5g"][..], &["resign"][..]] {
            let played = play_from(
                Board::startpos(),
                &mut Scripted::new(script),
                512,
                &mut Trace::default(),
            );
            assert!(played.is_err(), "{script:?}: {played:?}");
        }
    }

    const SEED: u64 = 2;
    const PLIES: RangeInclusive<u32> = 8..=16;
    const CAP: usize = 60;

    fn records_of(played: Played) -> Vec<[u8; RECORD_BYTES]> {
        match played {
            Played::Finished { records, .. } => records,
            Played::Void => panic!("the fixture game is void"),
        }
    }

    fn game_one(player: &mut EnginePlayer) -> Vec<[u8; RECORD_BYTES]> {
        records_of(play_game(player, SEED, 1, PLIES, CAP, &mut Trace::default()).expect("plays"))
    }

    /// The fixture's property: game 1 searched again on the table its first
    /// playing left behind labels differently, so the test below can fail.
    #[test]
    fn a_dirty_table_changes_a_label() {
        let mut player = EnginePlayer::new(3, None, 1).expect("a table");
        let fresh = game_one(&mut player);
        let mut stream = crate::rng::game_stream(SEED, 1);
        let board = random_opening(&mut stream, PLIES, &mut Trace::default())
            .expect("plays")
            .expect("not void");
        let dirty =
            records_of(play_from(board, &mut player, CAP, &mut Trace::default()).expect("plays"));
        assert!(dirty != fresh, "the table left behind changed nothing");
    }

    /// A failure in the opening is reported at the trace, which after the
    /// opening names the position its last move was played from.
    ///
    /// Sabotage: leaving the trace unset in the opening turned this red.
    #[test]
    fn the_trace_follows_the_random_opening() {
        let mut trace = Trace::default();
        let board = random_opening(&mut crate::rng::game_stream(SEED, 1), PLIES, &mut trace)
            .expect("plays")
            .expect("not void");
        let last = board.referee.ply() - 1;
        assert_eq!(trace.ply, last);
        assert_eq!(trace.sfen, board.referee.positions()[last].to_sfen_owned());
    }

    /// Sabotage: deleting `player.new_game()` from `play_game` turned this red.
    #[test]
    fn a_game_does_not_depend_on_the_one_before() {
        let mut player = EnginePlayer::new(3, None, 1).expect("a table");
        let fresh = game_one(&mut player);
        assert!(game_one(&mut player) == fresh, "the second playing differs");
    }
}
