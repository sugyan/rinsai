//! The connection around a [`Session`]: TCP, logging in, a thread reading
//! lines, and the loop that feeds the session its events and carries out what
//! it asks for.

use std::fmt;
use std::io::{self, BufReader, ErrorKind, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rinsai_search::{BestMove, DEFAULT_HASH_MB, InfoSink, SearchDriver, Searcher};

use super::session::{Action, Event, Session};
use crate::eval_file;
use crate::line::{self, LineRead};
use crate::usi::spin_bounds;

/// The environment variable the password is read from, rather than an
/// argument, which any user of the machine can read in a process listing.
pub const PASSWORD_ENV: &str = "RINSAI_CSA_PASSWORD";

/// The exit status for a configuration the client cannot run with, or a login
/// the server refused: trying again unchanged cannot help.
pub const CONFIG_ERROR_STATUS: u8 = 2;

const USAGE: &str = "rinsai --csa --host HOST [--port N] --user NAME [--games N] [--hash MB] \
                     [--margin-ms MS] [--eval-file PATH]";

/// The CSA protocol's customary port.
const DEFAULT_PORT: u16 = 4081;

/// ⚠️ Covers the trip to the server and back on every move, where USI's
/// default only covers a pipe: set too small, a move made near the end of the
/// clock arrives after the server has called time.
const DEFAULT_MARGIN_MS: u64 = 1000;

/// How long the client goes without sending before it sends an empty line.
const KEEPALIVE: Duration = Duration::from_secs(60);

/// How often the loop wakes with nothing to do, which bounds how late a
/// keep-alive can be.
const TICK: Duration = Duration::from_secs(1);

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const LOGIN_TIMEOUT: Duration = Duration::from_secs(60);
/// A write that blocks this long means the server stopped reading.
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Where to play, as whom, and how many games.
pub struct Config {
    host: String,
    port: u16,
    user: String,
    password: String,
    games: u32,
    hash_mb: usize,
    margin: Duration,
    /// The network to evaluate with, or `None` for material.
    eval_file: Option<PathBuf>,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("user", &self.user)
            .field("password", &"********")
            .field("games", &self.games)
            .field("hash_mb", &self.hash_mb)
            .field("margin", &self.margin)
            .field("eval_file", &self.eval_file)
            .finish()
    }
}

/// Why the arguments do not make a [`Config`].
#[derive(Debug)]
pub struct ConfigError(String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    /// Reads the arguments that follow `--csa`. The password is a parameter
    /// rather than read here, so that only `main` touches the environment.
    pub fn from_args(args: &[String], password: Option<String>) -> Result<Self, ConfigError> {
        let mut host = None;
        let mut port = DEFAULT_PORT;
        let mut user = None;
        let mut games = 1;
        let mut hash_mb = DEFAULT_HASH_MB;
        let mut margin_ms = DEFAULT_MARGIN_MS;
        let mut eval_file = None;
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| error(format!("`{flag}` needs a value; usage: {USAGE}")))?;
            match flag.as_str() {
                "--host" => host = Some(value.clone()),
                "--port" => port = number(flag, value)?,
                "--user" => user = Some(value.clone()),
                "--games" => games = number(flag, value)?,
                "--hash" => hash_mb = number(flag, value)?,
                "--margin-ms" => margin_ms = number(flag, value)?,
                "--eval-file" => eval_file = Some(PathBuf::from(value)),
                _ => return Err(error(format!("unknown argument `{flag}`; usage: {USAGE}"))),
            }
        }

        let host = host
            .filter(|h| !h.is_empty())
            .ok_or_else(|| error(format!("`--host` is required; usage: {USAGE}")))?;
        // The characters shogi-server accepts in a login name. Anything else,
        // whitespace above all, could add a word to the `LOGIN` line.
        let user = user
            .filter(|u| {
                !u.is_empty()
                    && u.chars()
                        .all(|c| c.is_ascii_alphanumeric() || "@_-.".contains(c))
            })
            .ok_or_else(|| error("`--user` is required, in A-Z a-z 0-9 @ _ - . only".to_owned()))?;
        let password = password
            .filter(|p| !p.is_empty())
            .ok_or_else(|| error(format!("{PASSWORD_ENV} is not set")))?;
        if password
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
        {
            return Err(error(format!(
                "{PASSWORD_ENV} holds whitespace or a control character"
            )));
        }
        if games == 0 {
            return Err(error("`--games` must be at least 1".to_owned()));
        }
        in_bounds("--hash", "USI_Hash", hash_mb as u64)?;
        in_bounds("--margin-ms", "DeliveryMargin", margin_ms)?;
        Ok(Self {
            host,
            port,
            user,
            password,
            games,
            hash_mb,
            margin: Duration::from_millis(margin_ms),
            eval_file,
        })
    }

    /// The transposition table size to build the searcher with.
    pub fn hash_mb(&self) -> usize {
        self.hash_mb
    }
}

fn error(message: String) -> ConfigError {
    ConfigError(message)
}

fn number<T: FromStr>(flag: &str, value: &str) -> Result<T, ConfigError> {
    value
        .parse()
        .map_err(|_| error(format!("`{flag} {value}` is not a number in range")))
}

/// The same bounds the USI option for this setting declares.
fn in_bounds(flag: &str, option: &str, value: u64) -> Result<(), ConfigError> {
    let (min, max) = spin_bounds(option).unwrap_or((0, i64::MAX));
    match i64::try_from(value) {
        Ok(v) if (min..=max).contains(&v) => Ok(()),
        _ => Err(error(format!("`{flag}` must be from {min} to {max}"))),
    }
}

/// Plays `config.games` games, one connection each, and says how it went:
/// success once they are over, [`CONFIG_ERROR_STATUS`] when the network file
/// cannot be read or the server refuses the login, and failure for anything
/// else, which ends the run. A game the server cancels before it starts is
/// one of them.
pub fn run<S: Searcher + 'static>(config: &Config, mut searcher: S) -> ExitCode {
    searcher.set_delivery_margin(config.margin);
    if let Some(path) = &config.eval_file {
        match eval_file::load(path) {
            Ok(network) => searcher.set_network(Some(Arc::new(network))),
            Err(e) => {
                log(&format!("--eval-file {}: {e}", path.display()));
                return ExitCode::from(CONFIG_ERROR_STATUS);
            }
        }
    }
    let (tx, rx) = mpsc::channel();
    let info = Arc::new(LastInfo::default());
    let last = Arc::clone(&info);
    let answers = tx.clone();
    let driver = SearchDriver::spawn(searcher, info, move |id, best| {
        let _ = answers.send(Incoming::Answer {
            id,
            best,
            info: last.take(),
        });
    });

    let mut next_id = 0;
    for number in 1..=config.games {
        log(&format!(
            "game {number} of {}: connecting to {}:{} as {}",
            config.games, config.host, config.port, config.user
        ));
        match connection(config, number, &driver, &tx, &rx, &mut next_id) {
            Ok(()) => log(&format!("game {number} of {} is over", config.games)),
            Err(Failure::Refused(why)) => {
                log(&why);
                return ExitCode::from(CONFIG_ERROR_STATUS);
            }
            Err(Failure::Broken(why)) => {
                log(&format!("stopping: {why}"));
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

enum Failure {
    /// The server refused this client as configured.
    Refused(String),
    Broken(String),
}

/// What reaches the loop, from the reader thread or from the search.
enum Incoming {
    /// `conn` tells a line from the current connection apart from a straggler
    /// of the one before it.
    Line {
        conn: u32,
        text: String,
    },
    Closed {
        conn: u32,
        reason: String,
    },
    Answer {
        id: u64,
        best: BestMove,
        info: Option<String>,
    },
}

/// One connection, which plays at most one game: a CSA server logs a client
/// out when its game ends.
fn connection(
    config: &Config,
    conn: u32,
    driver: &SearchDriver,
    tx: &Sender<Incoming>,
    rx: &Receiver<Incoming>,
    next_id: &mut u64,
) -> Result<(), Failure> {
    fn broken(what: &'static str) -> impl Fn(io::Error) -> Failure {
        move |e| Failure::Broken(format!("{what}: {e}"))
    }
    let stream = connect(&config.host, config.port).map_err(broken("connecting"))?;
    let _ = stream.set_nodelay(true);
    stream
        .set_write_timeout(Some(WRITE_TIMEOUT))
        .map_err(broken("setting up the connection"))?;
    let mut writer = stream
        .try_clone()
        .map_err(broken("setting up the connection"))?;
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(broken("setting up the connection"))?,
    );
    login(config, &stream, &mut writer, &mut reader)?;

    let lines = tx.clone();
    let handle = thread::Builder::new()
        .name("rinsai-csa-reader".to_owned())
        .spawn(move || read_lines(reader, conn, &lines))
        .map_err(broken("starting the reader"))?;
    let mut session = Session::new(*next_id, Instant::now(), KEEPALIVE);
    let outcome = drive(&mut session, conn, driver, rx, &mut writer);
    *next_id = session.next_id();
    if outcome.is_ok() {
        log("> LOGOUT");
        let _ = send(&mut writer, "LOGOUT");
    }
    // Unblocks the reader, which then reports the close and ends.
    let _ = stream.shutdown(Shutdown::Both);
    let _ = handle.join();
    outcome
}

fn connect(host: &str, port: u16) -> io::Result<TcpStream> {
    let mut last = None;
    for address in (host, port).to_socket_addrs()? {
        match TcpStream::connect_timeout(&address, CONNECT_TIMEOUT) {
            Ok(stream) => return Ok(stream),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| io::Error::new(ErrorKind::NotFound, "no address for the host")))
}

fn login(
    config: &Config,
    stream: &TcpStream,
    writer: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
) -> Result<(), Failure> {
    let broken = |e: io::Error| Failure::Broken(format!("logging in: {e}"));
    log(&format!("> LOGIN {} ********", config.user));
    send(
        writer,
        &format!("LOGIN {} {}", config.user, config.password),
    )
    .map_err(broken)?;
    stream
        .set_read_timeout(Some(LOGIN_TIMEOUT))
        .map_err(broken)?;
    let mut buf = Vec::new();
    loop {
        match line::read_line(reader, &mut buf, line::MAX_LINE_BYTES).map_err(broken)? {
            LineRead::Line { text, .. } => {
                log(&format!("< {text}"));
                if let Some(answer) = text.strip_prefix("LOGIN:") {
                    if answer.ends_with(" OK") {
                        break;
                    }
                    return Err(Failure::Refused(format!(
                        "the server refused the login: {text}"
                    )));
                }
            }
            LineRead::TooLong => {
                return Err(Failure::Broken(
                    "an over-long line before the login answer".to_owned(),
                ));
            }
            LineRead::Eof => {
                return Err(Failure::Broken(
                    "the server closed the connection at login".to_owned(),
                ));
            }
        }
    }
    stream.set_read_timeout(None).map_err(broken)?;
    Ok(())
}

fn read_lines(mut reader: BufReader<TcpStream>, conn: u32, tx: &Sender<Incoming>) {
    let mut buf = Vec::new();
    loop {
        let (incoming, last) = match line::read_line(&mut reader, &mut buf, line::MAX_LINE_BYTES) {
            Ok(LineRead::Line { text, .. }) => (Incoming::Line { conn, text }, false),
            Ok(LineRead::TooLong) => (
                Incoming::Closed {
                    conn,
                    reason: format!("a line longer than {} bytes", line::MAX_LINE_BYTES),
                },
                true,
            ),
            Ok(LineRead::Eof) => (
                Incoming::Closed {
                    conn,
                    reason: "the server closed the connection".to_owned(),
                },
                true,
            ),
            Err(e) => (
                Incoming::Closed {
                    conn,
                    reason: e.to_string(),
                },
                true,
            ),
        };
        if tx.send(incoming).is_err() || last {
            return;
        }
    }
}

/// Feeds the session until its game is over or the connection cannot go on.
fn drive(
    session: &mut Session,
    conn: u32,
    driver: &SearchDriver,
    rx: &Receiver<Incoming>,
    writer: &mut TcpStream,
) -> Result<(), Failure> {
    loop {
        let event = match rx.recv_timeout(TICK) {
            Ok(Incoming::Line { conn: from, text }) if from == conn => {
                log(&format!("< {text}"));
                Event::Line(text)
            }
            Ok(Incoming::Closed { conn: from, reason }) if from == conn => Event::Closed(reason),
            Ok(Incoming::Answer { id, best, info }) => Event::Answer { id, best, info },
            Ok(_) => continue,
            Err(RecvTimeoutError::Timeout) => Event::Tick,
            Err(RecvTimeoutError::Disconnected) => {
                return Err(Failure::Broken("the event channel closed".to_owned()));
            }
        };
        for action in session.on(event, Instant::now()) {
            match action {
                Action::Send(text) => {
                    log(&format!("> {text}"));
                    send(writer, &text)
                        .map_err(|e| Failure::Broken(format!("writing to the server: {e}")))?;
                }
                Action::NewGame => {
                    if !driver.new_game() {
                        return Err(Failure::Broken("the search thread is gone".to_owned()));
                    }
                }
                Action::Search(job) => {
                    if !driver.submit(*job) {
                        return Err(Failure::Broken("the search thread is gone".to_owned()));
                    }
                }
                Action::Log(message) => log(&message),
                Action::Finished => return Ok(()),
                Action::Fail(why) => return Err(Failure::Broken(why)),
            }
        }
    }
}

fn send(writer: &mut TcpStream, text: &str) -> io::Result<()> {
    writer.write_all(format!("{text}\n").as_bytes())?;
    writer.flush()
}

/// Every line the client logs, on stderr and stamped with Unix time.
fn log(message: &str) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    eprintln!(
        "{}.{:03} rinsai: csa: {message}",
        now.as_secs(),
        now.subsec_millis()
    );
}

/// Keeps the newest `info` line, to hand over with the answer it led to.
/// ⚠️ Never the server's stream: search output written there would reach the
/// server as moves it cannot read.
#[derive(Default)]
struct LastInfo(Mutex<Option<String>>);

impl LastInfo {
    fn take(&self) -> Option<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

impl InfoSink for LastInfo {
    fn info(&self, line: &str) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(line.to_owned());
    }
}
