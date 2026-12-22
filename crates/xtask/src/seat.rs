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
    /// Refuses a network among the arguments: the engine takes one in a match
    /// only as an option, and would play without it, saying so on stderr alone.
    fn new(role: &'static str, engine: &'a EngineConfig) -> Result<Self, String> {
        let refused = |e: String| format!("engine `{}`: {e}", engine.id);
        if let Some(path) = engine.args.iter().find_map(|arg| network_path(arg)) {
            return Err(refused(format!(
                "{} in its args, where a network is ignored: set the option `EvalFile`",
                path.display()
            )));
        }
        let mut networks = Vec::new();
        let options = engine.options.iter();
        for path in options.filter_map(|(_, value)| network_path(value)) {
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
pub(crate) fn network_path(value: &str) -> Option<&Path> {
    let path = Path::new(value.trim());
    let mut start = [0; MAGIC.len()];
    let read = fs::File::open(path).and_then(|mut file| file.read_exact(&mut start));
    (read.is_ok() && start == MAGIC).then_some(path)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// Catches an engine given its network as an argument, which it plays a
    /// whole match without.
    ///
    /// Sabotage: taking such an argument as any other turned this red.
    #[test]
    fn a_network_among_the_arguments_is_refused() {
        let path = std::env::temp_dir().join(format!("xtask-seat-{}.nnue", std::process::id()));
        fs::write(&path, MAGIC).expect("writable");
        let engine = EngineConfig {
            id: "x".to_owned(),
            name: "x".to_owned(),
            path: PathBuf::from("/bin/x"),
            args: vec!["--eval-file".to_owned(), path.display().to_string()],
            options: Vec::new(),
        };
        let seat = Seat::new("candidate", &engine);
        fs::remove_file(&path).expect("written above");
        assert!(seat.is_err_and(|e| e.contains("set the option `EvalFile`")));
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
