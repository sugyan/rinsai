//! One end-to-end run of the real binary.
//!
//! The dialogue suite drives `usi::run` in-process. This covers what that
//! cannot reach: `main`'s argument handling, the real stdin/stdout wiring, and
//! **whether output is flushed when stdout is a pipe rather than a
//! terminal** — an unflushed `bestmove` is the classic USI engine hang, and it
//! is invisible to every in-process test.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use rinsai_nnue::testing::{Raw, Rng, SIMD_SHAPE};

fn engine() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rinsai"))
}

/// The lines `stdout` gives up to and including the first that starts with
/// `marker`, read as they arrive.
fn read_until(marker: &str, stdout: &mut impl BufRead) -> Vec<String> {
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        let read = stdout
            .read_line(&mut line)
            .expect("the engine writes UTF-8");
        assert_ne!(read, 0, "the engine closed stdout before `{marker}`");
        let line = line.trim_end().to_owned();
        let done = line.starts_with(marker);
        lines.push(line);
        if done {
            return lines;
        }
    }
}

#[test]
fn version_is_reported_and_exits_cleanly() {
    let output = engine()
        .arg("--version")
        .output()
        .expect("the engine binary runs");
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        format!("rinsai {}", env!("CARGO_PKG_VERSION"))
    );
}

/// `bench` is a subcommand of the same binary, so `main` has to route it and
/// report its verdict in the exit status — what a CI job or a bisect script
/// reads. **The plumbing, not the counts**: those have their own test beside
/// the table they are frozen in.
///
/// Sabotage: accept a second depth, a second `--eval-file`, or an
/// `--eval-file` with no path, and this fails.
#[test]
fn bench_runs_from_the_command_line_and_reports_its_verdict() {
    let output = engine().arg("bench").output().expect("the engine runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "bench failed:\n{stdout}");
    assert!(stdout.contains("counts match"), "{stdout}");

    // A depth with no baseline still runs and still succeeds — there is
    // nothing for it to disagree with.
    let output = engine()
        .args(["bench", "2"])
        .output()
        .expect("the engine runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains("no frozen counts"), "{stdout}");

    // A network file that cannot be read fails the bench rather than falling
    // back to material.
    let output = engine()
        .args(["bench", "1", "--eval-file", "/nonexistent/rinsai.nnue"])
        .output()
        .expect("the engine runs");
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("/nonexistent/rinsai.nnue"),
        "{:?}",
        String::from_utf8_lossy(&output.stderr)
    );

    // …and a depth that is not a number is refused rather than guessed at, as
    // is a second depth or a second network, or `--eval-file` with no path.
    for (args, refusal) in [
        (&["bench", "deep"][..], "is not a depth"),
        (&["bench", "3", "5"][..], "more than one depth"),
        (
            &["bench", "--eval-file", "a.nnue", "--eval-file", "b.nnue"][..],
            "more than one --eval-file",
        ),
        (&["bench", "--eval-file"][..], "--eval-file needs a path"),
    ] {
        let output = engine().args(args).output().expect("the engine runs");
        assert!(!output.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(refusal), "{args:?}: {stderr:?}");
    }
}

/// `bench --eval-file` counts a network's nodes rather than material's, and
/// at the depth the material counts are frozen at it does not check its own
/// against them. Both runs take the default depth, which the material run's
/// "counts match" shows is that depth.
///
/// Sabotage: have `bench::run` measure by material with a network given, or
/// check a network's counts against the material ones, and this fails.
#[test]
fn bench_searches_with_the_eval_file_network() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("usi-process-bench.nnue");
    let (l1, l2, l3) = SIMD_SHAPE;
    let network = Raw::random(&mut Rng::new(1), l1, l2, l3);
    std::fs::write(&path, network.encode()).expect("the scratch directory is writable");
    let bench = |command: &mut Command| {
        let output = command.output().expect("the engine runs");
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}{stderr}");
        stdout
    };
    let total = |stdout: &str| {
        stdout
            .lines()
            .find_map(|line| line.strip_prefix("total "))
            .and_then(|rest| rest.split_whitespace().next())
            .map(str::to_owned)
            .unwrap_or_else(|| panic!("no total in {stdout}"))
    };
    let material = bench(engine().arg("bench"));
    assert!(material.contains("counts match"), "{material}");
    let searched = bench(engine().args(["bench", "--eval-file"]).arg(&path));
    assert_ne!(
        total(&searched),
        total(&material),
        "the network's bench counted material's nodes"
    );
}

/// Reads the answers *as they arrive*, so an engine that only flushed at exit
/// would hang here rather than passing.
///
/// It also plays several plies the way a GUI does — waiting for each
/// `bestmove` before sending the next `go` — and then requires stderr to be
/// **empty**. ⚠️ An engine that clears its "searching" state only on `stop`
/// believes every completed search is still running and warns about a
/// protocol violation on every move. An in-process
/// dialogue cannot catch it, because there the script is consumed faster than
/// the worker answers and a real overlap is indistinguishable from the bug.
#[test]
fn a_scripted_game_over_real_pipes() {
    let mut child = engine()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the engine binary runs");

    let mut stdin = child.stdin.take().expect("stdin was piped");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout was piped"));

    writeln!(stdin, "usi").expect("the engine is listening");
    let handshake = read_until("usiok", &mut stdout);
    assert_eq!(
        handshake[0],
        format!("id name rinsai {}", env!("CARGO_PKG_VERSION"))
    );

    writeln!(stdin, "isready").expect("the engine is listening");
    read_until("readyok", &mut stdout);

    // Play several plies as a GUI does: one `go` at a time, each answered
    // before the next is sent. `Game` replays the answers, so every move is
    // checked for legality against a position the test builds itself —
    // generation order is not a stability guarantee, so no move may be named.
    writeln!(stdin, "usinewgame").expect("the engine is listening");
    let mut game = rinsai_search::Game::from_startpos();
    let mut moves: Vec<String> = Vec::new();

    for ply in 0..6 {
        let position = if moves.is_empty() {
            "position startpos".to_owned()
        } else {
            format!("position startpos moves {}", moves.join(" "))
        };
        writeln!(stdin, "{position}").expect("the engine is listening");
        // **Alternating a clocked `go` with a bare one, because the two take
        // different paths through `Budget`** — the first derives an allowance
        // from `btime`, the second is the only place the `DEFAULT_DEPTH`
        // fallback is exercised through the real binary rather than in-process.
        if ply % 2 == 0 {
            writeln!(stdin, "go btime 1000 wtime 1000 byoyomi 0").expect("the engine is listening");
        } else {
            writeln!(stdin, "go").expect("the engine is listening");
        }

        let answer = read_until("bestmove", &mut stdout);
        let line = answer.last().expect("read_until returns the marker line");
        let token = line
            .strip_prefix("bestmove ")
            .unwrap_or_else(|| panic!("ply {ply}: `{line}` is not a bestmove line"));
        assert!(
            !matches!(token, "resign" | "win"),
            "ply {ply}: the opening has legal moves and no declaration"
        );

        game.push_usi_move(token)
            .unwrap_or_else(|e| panic!("ply {ply}: the engine answered `{token}`: {e}"));
        moves.push(token.to_owned());
    }

    writeln!(stdin, "quit").expect("the engine is listening");
    drop(stdin);
    let status = child.wait().expect("the engine exits");
    assert!(
        status.success(),
        "the engine did not exit cleanly on `quit`"
    );

    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("stderr was piped")
        .read_to_string(&mut stderr)
        .expect("stderr is UTF-8");
    assert!(
        stderr.is_empty(),
        "a correctly sequenced game must produce no diagnostics, got:\n{stderr}"
    );
}

/// The network a file holds is the one the search evaluates with. It waits
/// for `bestmove` before `quit`, as a GUI does: `quit` stops the search.
///
/// Sabotage: have `NegamaxSearcher::set_network` drop the network and the
/// score is material's.
#[test]
fn the_search_evaluates_with_the_eval_file_network() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("usi-process-search.nnue");
    std::fs::write(&path, Raw::constant(123).encode()).expect("the scratch directory is writable");
    let mut child = engine()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("the engine binary runs");
    let mut stdin = child.stdin.take().expect("stdin was piped");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout was piped"));

    writeln!(stdin, "setoption name EvalFile value {}", path.display())
        .expect("the engine is listening");
    writeln!(stdin, "isready").expect("the engine is listening");
    read_until("readyok", &mut stdout);
    writeln!(stdin, "position startpos").expect("the engine is listening");
    writeln!(stdin, "go depth 1").expect("the engine is listening");
    let answer = read_until("bestmove", &mut stdout);
    let info = answer
        .iter()
        .rfind(|l| l.starts_with("info depth"))
        .expect("an info line");
    assert!(info.contains(" score cp -123 "), "{info}");

    writeln!(stdin, "quit").expect("the engine is listening");
    drop(stdin);
    assert!(child.wait().expect("the engine exits").success());
}

/// An argument that is not UTF-8 is warned about like any other the engine
/// does not know, and the session runs.
///
/// Sabotage: unwrap the argument as UTF-8 in `main`'s catch-all arm and the
/// engine panics.
#[cfg(unix)]
#[test]
fn an_argument_that_is_not_utf8_is_ignored_with_a_warning() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let mut child = engine()
        .arg(OsStr::from_bytes(b"\xFF"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the engine binary runs");
    child
        .stdin
        .take()
        .expect("stdin was piped")
        .write_all(b"usi\nquit\n")
        .expect("the engine is listening");
    let output = child.wait_with_output().expect("the engine exits");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.lines().any(|l| l == "usiok"), "{stdout}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("ignoring unrecognised argument"),
        "{stderr}"
    );
}

/// A non-UTF-8 byte on stdin must not end the engine.
///
/// See `usi::run` for why.
/// Sabotage: restore `for line in input.lines()` and the second `readyok`
/// never arrives.
#[test]
fn a_non_utf8_line_does_not_end_the_session() {
    let mut child = engine()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the engine binary runs");

    let mut stdin = child.stdin.take().expect("stdin was piped");
    // CP932 for 将棋, inside an option value, between two things that must work.
    let mut script: Vec<u8> = b"usi\nisready\nsetoption name EvalFile value C:\\".to_vec();
    script.extend_from_slice(&[0x8f, 0xab, 0x8a, 0xfb]);
    script.extend_from_slice(b"\\eval\nisready\nposition startpos\ngo byoyomi 10\nquit\n");
    stdin.write_all(&script).expect("the engine is listening");
    drop(stdin);

    let output = child.wait_with_output().expect("the engine exits");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "the engine did not exit cleanly");
    assert_eq!(
        stdout.lines().filter(|l| *l == "readyok").count(),
        2,
        "the engine stopped answering after the mis-encoded line:\n{stdout}"
    );
    assert_eq!(
        stdout.lines().filter(|l| l.starts_with("bestmove")).count(),
        1,
        "the engine never moved:\n{stdout}"
    );
    // And it says so, rather than mangling the line in silence.
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("not valid UTF-8"),
        "no diagnostic: {stderr}"
    );
}
