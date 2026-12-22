//! The seats of a match as its log records them: how each engine is started,
//! and the SHA-256 of each network its options name, since a path does not say
//! which file was there.

use std::fs;
use std::io::Read as _;
use std::path::Path;

use crate::config::EngineConfig;
use crate::jsonl::JsonObject;

#[path = "../../rinsai-selfplay/src/sha256.rs"]
#[allow(dead_code, reason = "the generator's own, not all of it called here")]
mod sha256;

/// What a network file starts with.
const MAGIC: [u8; 8] = *b"RINSAINN";

#[derive(Debug)]
pub(crate) struct Seat<'a> {
    /// `candidate` or `baseline`.
    role: &'static str,
    engine: &'a EngineConfig,
    /// The SHA-256 of each network an option names, in the options' order.
    networks: Vec<String>,
}

/// Both seats of a match.
///
/// ⚠️ A network is hashed once, here: if its file is replaced during the match,
/// the log names the old one.
pub(crate) fn seats<'a>(
    candidate: &'a EngineConfig,
    baseline: &'a EngineConfig,
) -> Result<[Seat<'a>; 2], String> {
    Ok([
        Seat::new("candidate", candidate)?,
        Seat::new("baseline", baseline)?,
    ])
}

/// The start of a log's `params` line: each seat, under keys that start with
/// its role.
pub(crate) fn params(seats: &[Seat<'_>; 2]) -> JsonObject {
    let line = JsonObject::new().str("type", "params");
    seats.iter().fold(line, |line, seat| seat.log(line))
}

impl<'a> Seat<'a> {
    /// Refuses a network the engine would play without: one in an argument or
    /// in another option than `EvalFile`, and one at a relative path, which the
    /// engine may open from another directory than this process.
    fn new(role: &'static str, engine: &'a EngineConfig) -> Result<Self, String> {
        let refused = |e: String| format!("engine `{}`: {e}", engine.id);
        let ignored = |what: &str, place: &str| {
            refused(format!(
                "{what} in {place}, where a network is ignored: set the option `EvalFile`"
            ))
        };
        for arg in &engine.args {
            if arg.starts_with("--eval-file") || network_path(arg).is_some() {
                return Err(ignored(arg, "its args"));
            }
        }
        let mut networks = Vec::new();
        for (name, value) in &engine.options {
            let given = value.trim();
            if name == "EvalFile"
                && !matches!(given, "" | "<empty>")
                && Path::new(given).is_relative()
            {
                return Err(refused(format!("EvalFile {given} is not an absolute path")));
            }
            let Some(path) = network_path(value) else {
                continue;
            };
            if name != "EvalFile" {
                return Err(ignored(given, &format!("its option `{name}`")));
            }
            let file = fs::read(path).map_err(|e| refused(format!("{}: {e}", path.display())))?;
            networks.push(sha256::hex(&sha256::digest(&file)));
        }
        Ok(Self {
            role,
            engine,
            networks,
        })
    }

    fn log(&self, params: JsonObject) -> JsonObject {
        let Self {
            role,
            engine,
            networks,
        } = self;
        let options: Vec<String> = engine
            .options
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect();
        params
            .str(role, &engine.id)
            .str(&format!("{role}_path"), &engine.path.display().to_string())
            .str_array(&format!("{role}_args"), &engine.args)
            .str_array(&format!("{role}_options"), &options)
            .str_array(&format!("{role}_networks"), networks)
    }

    /// Refuses a network whose digest `NETS.md` and its training run's log
    /// under `nets/`, in the working directory, do not both hold.
    pub(crate) fn check_registered(&self) -> Result<(), String> {
        for network in &self.networks {
            for file in ["NETS.md", &format!("nets/{network}.jsonl")] {
                let refused = |why: &str| {
                    format!(
                        "engine `{}`: network {network} is not registered: {file}: {why}",
                        self.engine.id
                    )
                };
                let text = fs::read_to_string(file).map_err(|e| refused(&e.to_string()))?;
                if !text.contains(network) {
                    return Err(refused("does not hold its digest"));
                }
            }
        }
        Ok(())
    }
}

/// What is worth seeing before the first game: a seat that was meant to have a
/// network and names none is played like any other.
impl std::fmt::Display for Seat<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}: ", self.role, self.engine.id)?;
        match &self.networks[..] {
            [] => f.write_str("no rinsai network"),
            networks => write!(f, "network {}", networks.join(", ")),
        }
    }
}

/// `value`, an argument or an option's, as a path if a network is there, not a
/// file in another format. Trimmed, as the engine trims an option's value.
///
/// ⚠️ What is not a regular file is never opened: opening a FIFO waits for a
/// writer.
pub(crate) fn network_path(value: &str) -> Option<&Path> {
    let path = Path::new(value.trim());
    if !path.is_file() {
        return None;
    }
    let mut start = [0; MAGIC.len()];
    let read = fs::File::open(path).and_then(|mut file| file.read_exact(&mut start));
    (read.is_ok() && start == MAGIC).then_some(path)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// Catches an engine given its network where it does not read one, which
    /// it plays a whole match without: in an argument, in another option than
    /// `EvalFile`, or at a path it may look for elsewhere. No network at all,
    /// in either spelling, is not refused.
    ///
    /// Sabotage: taking a network in an argument turned this red; so did taking
    /// an `--eval-file` argument, a network in another option or a relative
    /// path, and refusing either spelling of none.
    #[test]
    fn a_network_the_engine_would_play_without_is_refused() {
        let path = std::env::temp_dir().join(format!("xtask-seat-{}.nnue", std::process::id()));
        fs::write(&path, MAGIC).expect("writable");
        let network = path.display().to_string();
        let seat = |arg: &str, (option, value): (&str, &str)| {
            let engine = EngineConfig {
                id: "x".to_owned(),
                name: "x".to_owned(),
                path: PathBuf::from("/bin/x"),
                args: vec![arg.to_owned()],
                options: vec![(option.to_owned(), value.to_owned())],
            };
            Seat::new("candidate", &engine).map(|seat| seat.networks.len())
        };
        let refused = [
            (seat(&network, ("USI_Hash", "1")), "in its args"),
            (seat("--eval-file=gone", ("USI_Hash", "1")), "in its args"),
            (seat("-v", ("USI_Hash", &network)), "option `USI_Hash`"),
            (
                seat("-v", ("EvalFile", "gone.nnue")),
                "not an absolute path",
            ),
        ];
        let taken = [(network.as_str(), 1), ("<empty>", 0), ("", 0)]
            .map(|(value, networks)| (seat("-v", ("EvalFile", value)), networks));
        fs::remove_file(&path).expect("written above");
        for (seat, why) in refused {
            assert!(seat.as_ref().is_err_and(|e| e.contains(why)), "{seat:?}");
        }
        for (seat, networks) in taken {
            assert_eq!(seat, Ok(networks));
        }
    }

    /// Catches a pipe opened to look for a network, which waits for as long as
    /// no one writes to it. This one holds a network's first bytes, so that
    /// opening it shows.
    ///
    /// Sabotage: opening whatever is there turned this red.
    #[cfg(unix)]
    #[test]
    fn a_pipe_is_not_opened() {
        use std::io::Write as _;
        use std::os::fd::AsRawFd as _;

        let (reader, mut writer) = std::io::pipe().expect("a pipe");
        writer.write_all(&MAGIC).expect("open");
        let path = format!("/dev/fd/{}", reader.as_raw_fd());
        assert_eq!(network_path(&path), None);
    }

    /// Catches the engine's format opening otherwise than here, after which no
    /// file would be taken for a network.
    #[test]
    fn a_network_starts_as_the_engine_reads_one() {
        let reader = include_str!("../../rinsai-nnue/src/network.rs");
        let magic = String::from_utf8(MAGIC.to_vec()).expect("ASCII");
        assert!(reader.contains(&format!(r#"MAGIC: [u8; 8] = *b"{magic}";"#)));
    }
}
