//! The real binary in CSA mode against a scripted server on a loopback port:
//! `main`'s argument handling, the real search, and what the process prints.
//!
//! Every move the engine sends is checked by replaying it, through a
//! conversion written here rather than the client's own, onto a board this
//! test keeps.

use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use rinsai_nnue::testing::Raw;
use rinsai_search::Game;
use shogi_core::Square;

const ID: &str = "wdoor+floodgate-1-0+tester+opponent+20261202120000";
const PASSWORD: &str = "floodgate-1-0,not-for-the-log";

fn engine() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rinsai"))
}

/// The USI spelling of a CSA move played on `game`, worked out here
/// independently of the client's own notation code.
fn usi(game: &Game, token: &str) -> String {
    let b = token.as_bytes();
    let rank = |r: u8| char::from(b'a' + (r - b'1'));
    let to = format!("{}{}", char::from(b[3]), rank(b[4]));
    let code = &token[5..7];
    if &token[1..3] == "00" {
        let letter = match code {
            "FU" => 'P',
            "KY" => 'L',
            "KE" => 'N',
            "GI" => 'S',
            "KI" => 'G',
            "KA" => 'B',
            "HI" => 'R',
            other => panic!("`{other}` is never dropped"),
        };
        return format!("{letter}*{to}");
    }
    let from = Square::new(b[1] - b'0', b[2] - b'0').expect("a square");
    let moving = game.position().piece_at(from).expect("a piece to move");
    let promoted_now = ["TO", "NY", "NK", "NG", "UM", "RY"].contains(&code);
    let promoted_before = moving.piece_kind().unpromote().is_some();
    let promotes = if promoted_now && !promoted_before {
        "+"
    } else {
        ""
    };
    format!("{}{}{to}{promotes}", char::from(b[1]), rank(b[2]))
}

/// Waits for one connection, failing the test rather than hanging it when
/// none comes.
fn accept(listener: &TcpListener) -> TcpStream {
    listener.set_nonblocking(true).expect("a listener can poll");
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).expect("a stream can block");
                return stream;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => panic!("the engine never connected: {e}"),
        }
    }
}

/// Waits for the process, failing the test rather than hanging it.
fn finish(mut child: Child) -> Output {
    let deadline = Instant::now() + Duration::from_secs(60);
    while child
        .try_wait()
        .expect("the process can be polled")
        .is_none()
    {
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("the engine did not exit");
        }
        thread::sleep(Duration::from_millis(20));
    }
    child.wait_with_output().expect("the output can be read")
}

/// The output of one game as Black, the engine started with `extra`
/// arguments, against a server that answers two moves and resigns after the
/// third. The clock is a single second with nothing added, and the margin
/// takes all of it, so each answer comes from the engine's first iteration
/// and the game stays short.
///
/// ⚠️ **The resignation answers a move.** Sent on the engine's turn, it races
/// the search for the next move, which can then arrive where `LOGOUT` is read.
fn one_game(extra: &[&str]) -> Output {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback port");
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let stream = accept(&listener);
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = stream;
        let mut read = move || loop {
            let mut line = String::new();
            assert!(reader.read_line(&mut line).expect("a line") > 0, "closed");
            if !line.trim().is_empty() {
                return line.trim_end().to_owned();
            }
        };
        let mut send = |line: &str| writeln!(writer, "{line}").expect("the engine reads");

        assert_eq!(read(), format!("LOGIN tester {PASSWORD}"));
        send("LOGIN:tester OK");
        let summary = format!(
            "BEGIN Game_Summary\nGame_ID:{ID}\nName+:tester\nName-:opponent\nYour_Turn:+\n\
             BEGIN Time\nTime_Unit:1sec\nTotal_Time:1\nEND Time\nBEGIN Position\nPI\n+\n\
             END Position\nEND Game_Summary"
        );
        for line in summary.lines() {
            send(line);
        }
        assert_eq!(read(), format!("AGREE {ID}"));
        send(&format!("START:{ID}"));

        let mut game = Game::from_startpos();
        let mut moves = Vec::new();
        for reply in ["-3334FU", "-8384FU", "%TORYO"] {
            let ours = read();
            let token = usi(&game, &ours);
            game.push_usi_move(&token)
                .unwrap_or_else(|e| panic!("`{ours}` ({token}) is not legal: {e}"));
            send(&format!("{ours},T0"));
            moves.push(ours);
            if reply != "%TORYO" {
                let token = usi(&game, reply);
                game.push_usi_move(&token)
                    .expect("the scripted reply is legal");
            }
            send(&format!("{reply},T0"));
        }
        send("#RESIGN");
        send("#WIN");
        assert_eq!(read(), "LOGOUT");
        moves
    });

    let child = engine()
        .args(["--csa", "--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--user", "tester", "--games", "1", "--hash", "16"])
        .args(["--margin-ms", "1000"])
        .args(extra)
        .env("RINSAI_CSA_PASSWORD", PASSWORD)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the engine starts");
    let output = finish(child);
    // Before the join: an engine that exited without playing says why here.
    assert!(
        output.status.success(),
        "{:?}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let moves = server.join().expect("the server's script held");
    assert_eq!(moves.len(), 3);
    output
}

/// Sabotage: logging the password in the client's `login` fails this on the
/// stderr assertion. Renaming `PASSWORD_ENV` fails it at once on the exit
/// status, before the join.
#[test]
fn the_binary_plays_a_game_and_keeps_the_password_out_of_its_log() {
    let output = one_game(&[]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // CSA mode never speaks on stdout, which belongs to USI.
    assert!(output.stdout.is_empty(), "{:?}", output.stdout);
    assert!(!stderr.contains("not-for-the-log"), "{stderr}");
    assert!(stderr.contains("LOGIN tester ********"), "{stderr}");
}

/// `--eval-file`'s network is the one the engine plays with: `constant(123)`
/// scores each first iteration at -123, and the log carries the `info` line
/// of every move.
#[test]
fn the_binary_plays_with_the_network_it_is_given() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("csa-process-game.nnue");
    std::fs::write(&path, Raw::constant(123).encode()).expect("the scratch directory is writable");
    let output = one_game(&["--eval-file", path.to_str().expect("a UTF-8 path")]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(" score cp -123 "), "{stderr}");
}

/// A mistyped or missing setting, or one that is not UTF-8, is refused before
/// the client connects: the port it is given has a listener, and nothing may
/// reach it.
///
/// Sabotage: dropping `--hash`'s bounds check fails this on the connection
/// the client then makes. Reading the arguments after `--csa` with
/// replacements fails it on stderr, which names a missing file; unwrapping
/// them fails it on status 101.
#[test]
fn a_setting_the_client_cannot_use_exits_with_status_two() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback port");
    listener.set_nonblocking(true).expect("a listener can poll");
    let port = listener.local_addr().unwrap().port().to_string();
    let base = [
        "--csa",
        "--host",
        "127.0.0.1",
        "--port",
        &port,
        "--user",
        "tester",
    ];
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let junk = scratch.join("csa-process-junk.nnue");
    std::fs::write(&junk, b"not a network").expect("the scratch directory is writable");
    let missing = scratch.join("csa-process-missing.nnue");
    let _ = std::fs::remove_file(&missing);
    let (junk, missing) = (
        junk.to_str().expect("a UTF-8 path"),
        missing.to_str().expect("a UTF-8 path"),
    );
    for (extra, password) in [
        (&["--bogus", "1"][..], Some("pw")),
        (&[][..], None),
        (&["--games", "0"][..], Some("pw")),
        (&["--hash", "0"][..], Some("pw")),
        (&["--eval-file", missing][..], Some("pw")),
        (&["--eval-file", junk][..], Some("pw")),
    ] {
        let mut command = engine();
        command
            .args(base)
            .args(extra)
            .env_remove("RINSAI_CSA_PASSWORD");
        if let Some(password) = password {
            command.env("RINSAI_CSA_PASSWORD", password);
        }
        let output = command.output().expect("the engine runs");
        assert!(
            matches!(listener.accept(), Err(e) if e.kind() == ErrorKind::WouldBlock),
            "{extra:?} {password:?} connected"
        );
        assert_eq!(output.status.code(), Some(2), "{extra:?} {password:?}");
    }

    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let output = engine()
            .args(base)
            .args([OsStr::new("--eval-file"), OsStr::from_bytes(b"\xFF.nnue")])
            .env("RINSAI_CSA_PASSWORD", "pw")
            .output()
            .expect("the engine runs");
        assert!(
            matches!(listener.accept(), Err(e) if e.kind() == ErrorKind::WouldBlock),
            "a path that is not UTF-8 connected"
        );
        assert_eq!(output.status.code(), Some(2), "a path that is not UTF-8");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("is not UTF-8"), "{stderr}");
    }
}
