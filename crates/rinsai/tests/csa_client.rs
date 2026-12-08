//! `rinsai::csa::run` against a scripted CSA server on a loopback port, with a
//! scripted searcher, so that what crosses the socket can be asserted exactly.
//!
//! The searcher's moves are chosen here, never by the engine, and the server
//! echoes whatever arrives.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rinsai::csa::{CONFIG_ERROR_STATUS, Config, run};
use rinsai_search::{BestMove, InfoSink, SearchJob, Searcher};

const ID: &str = "wdoor+floodgate-60-0+tester+opponent+20261202120000";

/// One accepted connection, from the server's side.
struct Conn {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
}

impl Conn {
    /// The next line the client sends that is not a keep-alive. A client that
    /// sends nothing fails the test rather than hanging it.
    fn read(&mut self) -> String {
        loop {
            let mut line = String::new();
            let n = self
                .reader
                .read_line(&mut line)
                .expect("the client answers");
            assert!(n > 0, "the client closed the connection");
            let line = line.trim_end().to_owned();
            if !line.is_empty() {
                return line;
            }
        }
    }

    fn expect(&mut self, prefix: &str) -> String {
        let line = self.read();
        assert!(
            line.starts_with(prefix),
            "expected `{prefix}…`, got `{line}`"
        );
        line
    }

    fn send(&mut self, line: &str) {
        writeln!(self.writer, "{line}").expect("the client reads");
    }

    fn login(&mut self) {
        self.expect("LOGIN tester ");
        self.send("LOGIN:tester OK");
    }

    fn summary(&mut self, us: &str) {
        for line in summary(us).lines() {
            self.send(line);
        }
    }

    fn agree(&mut self) {
        self.expect(&format!("AGREE {ID}"));
        self.send(&format!("START:{ID}"));
    }
}

fn summary(us: &str) -> String {
    format!(
        "BEGIN Game_Summary\nProtocol_Version:1.2\nGame_ID:{ID}\nName+:tester\n\
             Name-:opponent\nYour_Turn:{us}\nTo_Move:+\nBEGIN Time\nTime_Unit:1sec\n\
             Total_Time:60\nIncrement:0\nEND Time\nBEGIN Position\nPI\n+\nEND Position\n\
             END Game_Summary"
    )
}

/// A server that accepts `games` connections, one after another, and plays
/// `script` on each.
fn serve(games: usize, script: impl Fn(&mut Conn) + Send + 'static) -> (u16, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback port");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).expect("a listener can poll");
    let handle = thread::spawn(move || {
        for _ in 0..games {
            let stream = accept(&listener);
            stream
                .set_read_timeout(Some(Duration::from_secs(20)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(20)))
                .unwrap();
            let mut conn = Conn {
                reader: BufReader::new(stream.try_clone().unwrap()),
                writer: stream,
            };
            script(&mut conn);
        }
    });
    (port, handle)
}

/// The next connection, failing the test rather than hanging it when none
/// comes.
fn accept(listener: &TcpListener) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).expect("a stream can block");
                return stream;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("the client did not connect: {e}"),
        }
    }
}

/// Runs the client to its end, failing the test rather than hanging it.
fn play(config: Config, searcher: Scripted) -> ExitCode {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(run(&config, searcher));
    });
    rx.recv_timeout(Duration::from_secs(60))
        .expect("the client returns")
}

fn config(port: u16, games: &str) -> Config {
    let args: Vec<String> = [
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--user",
        "tester",
        "--games",
        games,
        "--hash",
        "1",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    Config::from_args(&args, Some("floodgate-60-0,secret".to_owned())).unwrap()
}

/// Answers every search with the first legal move it finds, or, when told
/// to, holds every search but the depth-1 barrier until it is stopped.
struct Scripted {
    hold: bool,
}

impl Searcher for Scripted {
    fn search(&mut self, job: &SearchJob, _out: &dyn InfoSink) -> BestMove {
        if self.hold && job.limits.depth != Some(1) {
            while !job.signals.stopped() {
                job.signals.wait_until_signalled();
            }
        }
        match job.game.position().legal_moves().first() {
            Some(&mv) => BestMove::Play {
                mv,
                ponder: None,
                completed_depth: 1,
            },
            None => BestMove::Resign,
        }
    }
}

fn same(code: ExitCode, expected: ExitCode) -> bool {
    format!("{code:?}") == format!("{expected:?}")
}

#[test]
fn a_game_is_played_and_the_client_logs_out() {
    let (port, server) = serve(1, |c| {
        c.login();
        c.summary("+");
        c.agree();
        let first = c.expect("+");
        c.send(&format!("{first},T1"));
        c.send("-3334FU,T1");
        let second = c.expect("+");
        c.send(&format!("{second},T1"));
        c.send("%TORYO,T1");
        c.send("#RESIGN");
        c.send("#WIN");
        c.expect("LOGOUT");
    });
    let code = play(config(port, "1"), Scripted { hold: false });
    server.join().expect("the server's script held");
    assert!(same(code, ExitCode::SUCCESS), "{code:?}");
}

/// A game the server ends while the client is searching gets no move: the
/// next thing the client says is `LOGOUT`.
#[test]
fn an_answer_for_a_game_that_ended_is_never_sent() {
    let (port, server) = serve(1, |c| {
        c.login();
        c.summary("+");
        c.agree();
        c.send("#CHUDAN");
        c.expect("LOGOUT");
    });
    let code = play(config(port, "1"), Scripted { hold: true });
    server.join().expect("the server's script held");
    assert!(same(code, ExitCode::SUCCESS), "{code:?}");
}

/// Two games take two connections, each with its own login: a client that
/// plays only one fails the server's second accept.
///
/// Sabotage: `run` stopping one game short fails this, and every other test
/// in this file, at the server's accept.
#[test]
fn each_game_is_a_connection_of_its_own() {
    let (port, server) = serve(2, |c| {
        c.login();
        c.summary("-");
        c.agree();
        c.send("%TORYO,T1");
        c.send("#RESIGN");
        c.send("#WIN");
        c.expect("LOGOUT");
    });
    let code = play(config(port, "2"), Scripted { hold: false });
    server.join().expect("the server's script held");
    assert!(same(code, ExitCode::SUCCESS), "{code:?}");
}

/// A game the server cancels before it starts is one of the games asked for,
/// and the run goes on to the next.
///
/// Sabotage: `not_played` pushing `Action::Fail` fails this, the client
/// closing the first connection without `LOGOUT`; `run` connecting once more
/// than asked fails it on the exit status.
#[test]
fn a_cancelled_game_counts_and_the_run_goes_on() {
    let offers = AtomicUsize::new(0);
    let (port, server) = serve(2, move |c| {
        c.login();
        c.summary("-");
        if offers.fetch_add(1, Ordering::Relaxed) == 0 {
            c.expect(&format!("AGREE {ID}"));
            c.send(&format!("REJECT:{ID} by the Server (timed out)"));
        } else {
            c.agree();
            c.send("%TORYO,T1");
            c.send("#RESIGN");
            c.send("#WIN");
        }
        c.expect("LOGOUT");
    });
    let code = play(config(port, "2"), Scripted { hold: false });
    server.join().expect("the server's script held");
    assert!(same(code, ExitCode::SUCCESS), "{code:?}");
}

#[test]
fn a_refused_login_exits_with_the_configuration_status() {
    let (port, server) = serve(1, |c| {
        c.expect("LOGIN tester ");
        c.send("LOGIN:incorrect");
    });
    let code = play(config(port, "1"), Scripted { hold: false });
    server.join().expect("the server's script held");
    assert!(same(code, ExitCode::from(CONFIG_ERROR_STATUS)), "{code:?}");
}

/// The bound on a line read from the server ends the run rather than
/// growing a buffer. The game offered after the long line is the part that
/// can fail: a client reading past the bound would agree to it.
///
/// Sabotage: passing `usize::MAX / 2` as the bound in `read_lines` fails this
/// on the `AGREE` assertion, once the server's read times out.
#[test]
fn an_over_long_line_ends_the_run() {
    let (port, server) = serve(1, |c| {
        c.login();
        // The client hangs up part-way through, so these writes may fail.
        let _ = writeln!(c.writer, "{}", "x".repeat(1 << 20));
        let _ = writeln!(c.writer, "{}", summary("+"));
        let mut rest = Vec::new();
        let _ = c.reader.read_to_end(&mut rest);
        let rest = String::from_utf8_lossy(&rest);
        assert!(!rest.contains("AGREE"), "{rest}");
    });
    let code = play(config(port, "1"), Scripted { hold: false });
    server.join().expect("the server's script held");
    assert!(same(code, ExitCode::FAILURE), "{code:?}");
}
