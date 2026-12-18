//! A run: shards generated in parallel, a manifest over them, and the two
//! readers — `verify` and `dump`.

use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use rinsai_game::Outcome;
use shogi_core::{Move, ToUsi};

use crate::config::GenConfig;
use crate::manifest::{self, MAX_SHARDS, Manifest, ShardEntry, shard_file};
use crate::play::{EnginePlayer, Played, Trace, play_game};
use crate::record::{self, RECORD_BYTES};
use crate::sha256;

/// Why a run did not finish.
#[derive(Debug, PartialEq, Eq)]
pub enum RunError {
    /// Refused before any search: the arguments or the directory.
    Refused(String),
    /// Something failed once generation had started.
    Failed(String),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(why) => write!(f, "refused: {why}"),
            Self::Failed(why) => write!(f, "failed: {why}"),
        }
    }
}

impl std::error::Error for RunError {}

/// What `generate` is asked for besides the config.
#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub out: PathBuf,
    /// The shard indices to generate, end exclusive.
    pub shards: Range<u64>,
    /// The commit the generator was built from, in full lower-case hex.
    pub rev: String,
    /// Worker threads, each with its own searcher. At least 1; more than
    /// there are shards left to generate is reduced to that.
    pub concurrency: usize,
    /// Continue the unfinished run of exactly `shards` that `out` holds,
    /// keeping the shards it finished; with none there, start one.
    pub resume: bool,
}

/// One finished shard, for the manifest and the progress line.
#[derive(Debug)]
struct ShardDone {
    entry: ShardEntry,
    void: u64,
    nodes: u64,
    /// Checkmate, declaration, repetition, perpetual check, ply cap.
    outcomes: [u64; 5],
}

/// Generates `options.shards` into `options.out` and writes their manifest,
/// which it returns. `progress` gets one line per event; a panic in it is
/// ignored, so a closed stderr cannot end a run.
///
/// Before its first game a run writes its run file, naming its dataset, and
/// it removes the file once the manifest is written. ⚠️ A run that fails
/// leaves the file and the shards it finished, and only a resume of the same
/// range and dataset may keep them.
pub fn generate(
    config: &GenConfig,
    options: &GenerateOptions,
    progress: &(dyn Fn(&str) + Sync),
) -> Result<Manifest, RunError> {
    let progress = |line: &str| {
        let _ = panic::catch_unwind(AssertUnwindSafe(|| progress(line)));
    };
    let range = options.shards.clone();
    let kept = preflight(config, options)?;
    fs::create_dir_all(&options.out)
        .map_err(|e| RunError::Refused(format!("{}: {e}", options.out.display())))?;

    let missing: Vec<u64> = range
        .clone()
        .filter(|index| kept.binary_search_by_key(index, |k| k.index).is_err())
        .collect();
    let players = (0..options.concurrency.min(missing.len()))
        .map(|_| EnginePlayer::new(config.label_depth, config.hash_mb))
        .collect::<Result<Vec<_>, _>>()
        .map_err(RunError::Failed)?;
    let run_path = options.out.join(manifest::run_file(&range));
    write_atomically(
        &run_path,
        manifest::run_text(config, &options.rev, &range).as_bytes(),
    )
    .map_err(|e| RunError::Failed(format!("{}: {e}", run_path.display())))?;
    for entry in &kept {
        progress(&format!(
            "shard {}: kept from the unfinished run, {} records checked",
            entry.index, entry.records
        ));
    }

    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let done: Mutex<Vec<ShardDone>> = Mutex::new(Vec::new());
    let error: Mutex<Option<String>> = Mutex::new(None);
    thread::scope(|scope| {
        for mut player in players {
            let (next, failed, done, error, missing) = (&next, &failed, &done, &error, &missing);
            scope.spawn(move || {
                while !failed.load(Ordering::Relaxed) {
                    let Some(&shard) = missing.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    match run_shard(config, &mut player, shard, &options.out, failed) {
                        Ok(Some(finished)) => {
                            progress(&shard_line(&finished));
                            lock(done).push(finished);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            lock(error).get_or_insert(e);
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = lock(&error).take() {
        return Err(RunError::Failed(e));
    }

    let done = std::mem::take(&mut *lock(&done));
    let mut shards: Vec<ShardEntry> = done.iter().map(|d| d.entry.clone()).collect();
    shards.extend(kept.iter().cloned());
    shards.sort_by_key(|entry| entry.index);
    let manifest = Manifest {
        config: config.clone(),
        rev: options.rev.clone(),
        shards,
    };
    let path = options.out.join(manifest.file_name());
    write_atomically(&path, manifest.render().as_bytes())
        .map_err(|e| RunError::Failed(format!("{}: {e}", path.display())))?;
    fs::remove_file(&run_path)
        .map_err(|e| RunError::Failed(format!("{}: {e}", run_path.display())))?;

    let sum = |f: fn(&ShardDone) -> u64| done.iter().map(f).sum::<u64>();
    progress(&format!(
        "done: {} shards, {} records; {} generated, with {} void games and {} nodes, and {} \
         kept; manifest {}",
        manifest.shards.len(),
        manifest.shards.iter().map(|s| s.records).sum::<u64>(),
        done.len(),
        sum(|d| d.void),
        sum(|d| d.nodes),
        kept.len(),
        path.display()
    ));
    Ok(manifest)
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn shard_line(d: &ShardDone) -> String {
    let [mate, declaration, repetition, perpetual, cap] = d.outcomes;
    format!(
        "shard {}: {} records, {} void games, {} nodes; checkmate {mate}, declaration \
         {declaration}, repetition {repetition}, perpetual check {perpetual}, ply cap {cap}",
        d.entry.index, d.entry.records, d.void, d.nodes
    )
}

fn overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Everything `generate` refuses before it writes. Returns the shards of
/// the range an unfinished run of it left, each read and checked.
fn preflight(config: &GenConfig, options: &GenerateOptions) -> Result<Vec<ShardEntry>, RunError> {
    let refuse = |why: String| Err(RunError::Refused(why));
    let range = &options.shards;
    if range.start >= range.end || range.end > MAX_SHARDS {
        return refuse(format!(
            "shards {}..{} is not a non-empty range below {MAX_SHARDS}",
            range.start, range.end
        ));
    }
    config.check().map_err(RunError::Refused)?;
    if config.games(range.end - 1).is_none() {
        return refuse(format!(
            "shard {} of {} games numbers its games past a u64",
            range.end - 1,
            config.games_per_shard
        ));
    }
    if options.concurrency == 0 {
        return refuse("concurrency must be at least 1".to_owned());
    }
    if !manifest::is_full_rev(&options.rev) {
        return refuse(format!(
            "rev {:?} is not a full lower-case commit hash",
            options.rev
        ));
    }
    let ours = Manifest {
        config: config.clone(),
        rev: options.rev.clone(),
        shards: Vec::new(),
    };
    for (path, manifest) in manifests(&options.out).map_err(RunError::Refused)? {
        if !manifest.same_dataset(&ours) {
            return refuse(format!(
                "{} describes another dataset; one dataset per directory",
                path.display()
            ));
        }
        if overlap(&manifest.range(), range) {
            return refuse(format!(
                "{} already covers part of the range",
                path.display()
            ));
        }
    }
    let mut resuming = false;
    for (path, theirs) in run_files(&options.out).map_err(RunError::Refused)? {
        let text =
            fs::read(&path).map_err(|e| RunError::Refused(format!("{}: {e}", path.display())))?;
        if text != manifest::run_text(config, &options.rev, &theirs).as_bytes() {
            return refuse(format!(
                "{} is a run of another dataset; one dataset per directory",
                path.display()
            ));
        }
        if !overlap(&theirs, range) {
            continue;
        }
        if !options.resume {
            return refuse(format!(
                "{} is an unfinished run over part of the range: resume it, or remove it \
                 and its shards",
                path.display()
            ));
        }
        if theirs != *range {
            return refuse(format!(
                "{} is an unfinished run of shards {}..{}: a resume names exactly its range",
                path.display(),
                theirs.start,
                theirs.end
            ));
        }
        resuming = true;
    }
    let mut kept = Vec::new();
    for index in range.clone() {
        let path = options.out.join(shard_file(index));
        if !path.exists() {
            continue;
        }
        if !resuming {
            let why = if options.resume {
                ", and no run file of this range says which run wrote it"
            } else {
                "; a run does not overwrite a shard"
            };
            return refuse(format!("{} already exists{why}", path.display()));
        }
        let (records, sha256) = check_shard(&path)
            .map_err(|e| RunError::Refused(format!("{}: {e}", path.display())))?;
        kept.push(ShardEntry {
            index,
            records,
            sha256,
        });
    }
    Ok(kept)
}

/// Every file in `dir` whose name starts with `prefix` and ends in `.txt`,
/// in any case. A missing directory holds none.
fn named_like(dir: &Path, prefix: &str) -> Result<Vec<PathBuf>, String> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    let mut found = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        let named = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            n.starts_with(prefix)
                && Path::new(n)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
        });
        if named {
            found.push(path);
        }
    }
    Ok(found)
}

/// Every manifest in `dir`, parsed.
fn manifests(dir: &Path) -> Result<Vec<(PathBuf, Manifest)>, String> {
    let mut found = Vec::new();
    for path in named_like(dir, "manifest-")? {
        let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let manifest = Manifest::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if path.file_name().and_then(|n| n.to_str()) != Some(manifest.file_name().as_str()) {
            return Err(format!(
                "{} should be named {}",
                path.display(),
                manifest.file_name()
            ));
        }
        found.push((path, manifest));
    }
    found.sort_by_key(|(_, m)| m.range().start);
    Ok(found)
}

/// Every run file in `dir`, with the range its name names.
fn run_files(dir: &Path) -> Result<Vec<(PathBuf, Range<u64>)>, String> {
    let mut found = Vec::new();
    for path in named_like(dir, "run-")? {
        let range = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(manifest::run_file_range)
            .ok_or_else(|| format!("{} is not named as a run file is", path.display()))?;
        found.push((path, range));
    }
    Ok(found)
}

/// A shard's games, played and encoded.
#[derive(Debug)]
struct PlayedShard {
    bytes: Vec<u8>,
    void: u64,
    nodes: u64,
    /// Checkmate, declaration, repetition, perpetual check, ply cap.
    outcomes: [u64; 5],
}

/// Plays shard `shard`'s games in index order. `None` when another worker
/// failed first.
fn play_shard(
    config: &GenConfig,
    player: &mut EnginePlayer,
    shard: u64,
    failed: &AtomicBool,
) -> Result<Option<PlayedShard>, String> {
    let games = config
        .games(shard)
        .ok_or_else(|| format!("shard {shard} numbers its games past a u64"))?;
    let nodes_before = player.nodes();
    let mut bytes: Vec<u8> = Vec::new();
    let mut void = 0;
    let mut outcomes = [0; 5];
    for game in games {
        if failed.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let mut trace = Trace::default();
        let played = panic::catch_unwind(AssertUnwindSafe(|| {
            play_game(
                player,
                config.seed,
                game,
                config.random_plies.clone(),
                config.max_plies,
                &mut trace,
            )
        }))
        .unwrap_or_else(|payload| Err(format!("panicked: {}", panic_text(&*payload))))
        .map_err(|e| {
            format!(
                "seed {:#018x} game {game} ply {} sfen {}: {e}",
                config.seed, trace.ply, trace.sfen
            )
        })?;
        match played {
            Played::Void => void += 1,
            Played::Finished { outcome, records } => {
                let slot = match outcome {
                    Outcome::Checkmate { .. } => 0,
                    Outcome::Declaration { .. } => 1,
                    Outcome::Repetition => 2,
                    Outcome::PerpetualCheck { .. } => 3,
                    _ => 4,
                };
                outcomes[slot] += 1;
                for record in records {
                    bytes.extend_from_slice(&record);
                }
            }
        }
    }
    Ok(Some(PlayedShard {
        bytes,
        void,
        nodes: player.nodes() - nodes_before,
        outcomes,
    }))
}

/// Plays shard `shard` and writes it. `None` when another worker failed
/// first.
fn run_shard(
    config: &GenConfig,
    player: &mut EnginePlayer,
    shard: u64,
    out: &Path,
    failed: &AtomicBool,
) -> Result<Option<ShardDone>, String> {
    let Some(played) = play_shard(config, player, shard, failed)? else {
        return Ok(None);
    };
    let path = out.join(shard_file(shard));
    write_atomically(&path, &played.bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(ShardDone {
        entry: ShardEntry {
            index: shard,
            records: (played.bytes.len() / RECORD_BYTES) as u64,
            sha256: sha256::digest(&played.bytes),
        },
        void: played.void,
        nodes: played.nodes,
        outcomes: played.outcomes,
    }))
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a non-string payload".to_owned())
}

/// Writes `bytes` to `path` through a synced `.part` file and a rename, so
/// `path` is either absent or complete.
fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let mut file = fs::File::create(&part)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&part, path)
}

/// Checks a dataset directory: its manifests agree and do not overlap, and
/// each selected shard has its recorded size and SHA-256, and every record
/// decodes with flags and a move that hold in the decoded position.
///
/// `shards` selects which; `None` checks every shard a manifest lists.
/// `replay` is the rev this code was built from: given, each selected shard
/// is generated again and compared, and the manifests must name that rev.
/// Returns a one-line summary.
pub fn verify(
    dir: &Path,
    shards: Option<Range<u64>>,
    replay: Option<&str>,
) -> Result<String, String> {
    if let Some(range) = &shards
        && range.start >= range.end
    {
        return Err(format!("shards {}..{} is empty", range.start, range.end));
    }
    let manifests = manifests(dir)?;
    let Some((first_path, first)) = manifests.first() else {
        return Err(format!("{}: no manifest", dir.display()));
    };
    let mut covered: Vec<&ShardEntry> = Vec::new();
    for (pair, (path, manifest)) in manifests.iter().enumerate() {
        if !manifest.same_dataset(first) {
            return Err(format!(
                "{} and {} describe different datasets",
                first_path.display(),
                path.display()
            ));
        }
        if pair > 0 && manifests[pair - 1].1.range().end > manifest.range().start {
            let before = &manifests[pair - 1].0;
            return Err(format!(
                "{} and {} overlap",
                before.display(),
                path.display()
            ));
        }
        covered.extend(&manifest.shards);
    }
    let selected: Vec<&ShardEntry> = match shards {
        None => covered,
        Some(range) => {
            let picked: Vec<&ShardEntry> = covered
                .into_iter()
                .filter(|s| range.contains(&s.index))
                .collect();
            if picked.len() as u64 != range.end - range.start {
                return Err(format!(
                    "shards {}..{} are not all in a manifest",
                    range.start, range.end
                ));
            }
            picked
        }
    };
    let mut player = match replay {
        None => None,
        Some(rev) if rev != first.rev => {
            return Err(format!(
                "the manifests name rev {}; a replay by code built from {rev} would not \
                 check it",
                first.rev
            ));
        }
        Some(_) => Some(EnginePlayer::new(
            first.config.label_depth,
            first.config.hash_mb,
        )?),
    };

    let mut records = 0;
    for entry in &selected {
        let path = dir.join(shard_file(entry.index));
        let at = |what: String| format!("{}: {what}", path.display());
        let bytes = fs::read(&path).map_err(|e| at(e.to_string()))?;
        if entry.records.checked_mul(RECORD_BYTES as u64) != Some(bytes.len() as u64) {
            return Err(at(format!(
                "{} bytes, not {} records",
                bytes.len(),
                entry.records
            )));
        }
        if sha256::digest(&bytes) != entry.sha256 {
            return Err(at("SHA-256 does not match the manifest".to_owned()));
        }
        check_records(&bytes).map_err(at)?;
        if let Some(player) = &mut player {
            let replayed = play_shard(&first.config, player, entry.index, &AtomicBool::new(false))
                .map_err(at)?
                .expect("the flag is never set")
                .bytes;
            if replayed != bytes {
                return Err(at(format!("replayed, {}", difference(&replayed, &bytes))));
            }
        }
        records += entry.records;
    }
    Ok(format!(
        "{} shards, {records} records verified{}",
        selected.len(),
        if replay.is_some() {
            " and replayed"
        } else {
            ""
        }
    ))
}

/// Where two shards' records first differ.
fn difference(replayed: &[u8], stored: &[u8]) -> String {
    let (ours, theirs) = (
        replayed.as_chunks::<RECORD_BYTES>().0,
        stored.as_chunks::<RECORD_BYTES>().0,
    );
    match ours.iter().zip(theirs).position(|(a, b)| a != b) {
        Some(i) => format!("record {i} differs"),
        None => format!("{} records, not {}", ours.len(), theirs.len()),
    }
}

/// A shard's record count and SHA-256, from its bytes, once every record
/// in them has been checked.
fn check_shard(path: &Path) -> Result<(u64, [u8; 32]), String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    check_records(&bytes)?;
    Ok(((bytes.len() / RECORD_BYTES) as u64, sha256::digest(&bytes)))
}

/// Checks that `bytes` are whole records, each passing [`check_record`].
fn check_records(bytes: &[u8]) -> Result<(), String> {
    let (records, rest) = bytes.as_chunks::<RECORD_BYTES>();
    if !rest.is_empty() {
        return Err(format!(
            "{} bytes is not a whole number of records",
            bytes.len()
        ));
    }
    for (i, record) in records.iter().enumerate() {
        check_record(record).map_err(|e| format!("record {i}: {e}"))?;
    }
    Ok(())
}

/// Decodes one record and recomputes what the record states about its own
/// position, through the search's implementation rather than the one
/// `encode` used.
fn check_record(bytes: &[u8; RECORD_BYTES]) -> Result<(), String> {
    let r = record::decode(bytes).map_err(|e| e.to_string())?;
    let game = rinsai_search::Game::from_partial(r.position.clone()).map_err(|e| e.to_string())?;
    if game.in_check() != r.in_check {
        return Err(format!("in-check flag {} is wrong", r.in_check));
    }
    let board = game.position();
    let capture = matches!(r.mv, Move::Normal { to, .. } if board.piece_at(to).is_some());
    if capture != r.capture {
        return Err(format!("capture flag {} is wrong", r.capture));
    }
    if !rinsai_search::is_legal(board, r.mv) {
        return Err(format!("{} is not legal", r.mv.to_usi_owned()));
    }
    Ok(())
}

/// Writes one tab-separated line per record of the shard at `path`: SFEN
/// (move number 1), score, USI move, result, `check` or `-`, `capture` or
/// `-`. Starts at record `skip`, and stops after `count` when given, or with
/// success at a broken pipe.
///
/// The trainer's parity tests under `train/tests` read these lines.
pub fn dump(
    path: &Path,
    skip: usize,
    count: Option<usize>,
    out: &mut dyn Write,
) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() % RECORD_BYTES != 0 {
        return Err(format!(
            "{}: {} bytes is not a whole number of records",
            path.display(),
            bytes.len()
        ));
    }
    let chunks = bytes
        .as_chunks::<RECORD_BYTES>()
        .0
        .iter()
        .enumerate()
        .skip(skip);
    for (i, chunk) in chunks.take(count.unwrap_or(usize::MAX)) {
        let r =
            record::decode(chunk).map_err(|e| format!("{}: record {i}: {e}", path.display()))?;
        let written = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}",
            r.position.to_sfen_owned(),
            r.label,
            r.mv.to_usi_owned(),
            r.result,
            if r.in_check { "check" } else { "-" },
            if r.capture { "capture" } else { "-" },
        );
        match written {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => return Ok(()),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ops::RangeInclusive;

    use super::*;

    /// Small enough for the dev profile.
    fn tiny() -> GenConfig {
        GenConfig {
            name: "tiny".to_owned(),
            label_depth: 2,
            hash_mb: 1,
            max_plies: 24,
            random_plies: 8..=16,
            games_per_shard: 2,
            seed: 1,
        }
    }

    const REV: &str = "0123456789abcdef0123456789abcdef01234567";

    /// A fresh directory under the system's temporary one, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "rinsai-selfplay-{}-{name}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn options(dir: &Scratch, shards: Range<u64>, concurrency: usize) -> GenerateOptions {
        GenerateOptions {
            out: dir.0.clone(),
            shards,
            rev: REV.to_owned(),
            concurrency,
            resume: false,
        }
    }

    fn resuming(dir: &Scratch, shards: Range<u64>, concurrency: usize) -> GenerateOptions {
        GenerateOptions {
            resume: true,
            ..options(dir, shards, concurrency)
        }
    }

    fn run(config: &GenConfig, options: &GenerateOptions) -> Result<Manifest, RunError> {
        generate(config, options, &|_| {})
    }

    /// Every file in `dir`, by name, with its bytes.
    fn files(dir: &Scratch) -> Vec<(String, Vec<u8>)> {
        let mut files: Vec<(String, Vec<u8>)> = fs::read_dir(&dir.0)
            .expect("exists")
            .map(|e| {
                let path = e.expect("readable").path();
                let name = path
                    .file_name()
                    .expect("named")
                    .to_string_lossy()
                    .into_owned();
                (name, fs::read(&path).expect("readable"))
            })
            .collect();
        files.sort();
        files
    }

    fn shard_bytes(dir: &Scratch, index: u64) -> Vec<u8> {
        fs::read(dir.0.join(shard_file(index))).expect("written")
    }

    /// Sabotage: seeding each game by its index within its shard turned this
    /// red.
    #[test]
    fn a_seed_decides_the_bytes_and_every_shard_differs() {
        let a = Scratch::new("seed-a");
        let b = Scratch::new("seed-b");
        let c = Scratch::new("seed-c");
        run(&tiny(), &options(&a, 0..3, 1)).expect("generates");
        run(&tiny(), &options(&b, 0..3, 1)).expect("generates");
        let other = GenConfig { seed: 2, ..tiny() };
        run(&other, &options(&c, 0..1, 1)).expect("generates");
        assert!(files(&a) == files(&b), "one seed, two outputs");
        assert!(
            shard_bytes(&a, 0) != shard_bytes(&c, 0),
            "another seed, same shard"
        );
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            assert!(
                shard_bytes(&a, i) != shard_bytes(&a, j),
                "shards {i} and {j} are identical"
            );
        }
        assert!(!shard_bytes(&a, 0).is_empty());
    }

    #[test]
    fn the_worker_count_does_not_reach_the_bytes() {
        let one = Scratch::new("one");
        let two = Scratch::new("two");
        run(&tiny(), &options(&one, 2..6, 1)).expect("generates");
        run(&tiny(), &options(&two, 2..6, 2)).expect("generates");
        let files_one = files(&one);
        assert_eq!(files_one.len(), 5, "four shards and a manifest");
        assert!(files_one == files(&two));
    }

    #[test]
    fn the_manifest_states_its_files() {
        let dir = Scratch::new("manifest");
        let manifest = run(&tiny(), &options(&dir, 1..3, 1)).expect("generates");
        let text = fs::read_to_string(dir.0.join("manifest-000001-000003.txt")).expect("written");
        assert_eq!(Manifest::parse(&text), Ok(manifest.clone()));
        for entry in &manifest.shards {
            let bytes = shard_bytes(&dir, entry.index);
            assert_eq!(bytes.len() as u64, entry.records * RECORD_BYTES as u64);
            assert_eq!(sha256::digest(&bytes), entry.sha256);
        }
    }

    #[test]
    fn verify_passes_a_fresh_run_and_fails_a_flipped_byte() {
        let dir = Scratch::new("verify");
        run(&tiny(), &options(&dir, 0..2, 1)).expect("generates");
        let summary = verify(&dir.0, None, None).expect("a fresh run verifies");
        assert!(summary.starts_with("2 shards"), "{summary}");
        assert!(verify(&dir.0, Some(1..2), None).is_ok());
        assert!(
            verify(&dir.0, Some(1..3), None).is_err(),
            "shard 2 is in no manifest"
        );

        let path = dir.0.join(shard_file(1));
        let mut bytes = fs::read(&path).expect("written");
        bytes[45] ^= 0x10;
        fs::write(&path, &bytes).expect("writable");
        assert!(verify(&dir.0, None, None).is_err());
        assert!(
            verify(&dir.0, Some(0..1), None).is_ok(),
            "shard 0 is untouched"
        );
    }

    /// Each refusal comes before any search: the directory is as it was.
    #[test]
    fn a_run_that_would_overwrite_overlap_or_mix_datasets_is_refused() {
        let dir = Scratch::new("refusals");
        run(&tiny(), &options(&dir, 0..2, 1)).expect("generates");
        let before = files(&dir);
        let refused = |config: &GenConfig, options: &GenerateOptions| {
            assert!(
                matches!(run(config, options), Err(RunError::Refused(_))),
                "{options:?}"
            );
        };
        refused(&tiny(), &options(&dir, 1..3, 1));
        refused(&tiny(), &options(&dir, 0..2, 1));
        let other = GenConfig { seed: 9, ..tiny() };
        refused(&other, &options(&dir, 2..3, 1));
        refused(
            &tiny(),
            &GenerateOptions {
                rev: REV.replace('0', "f"),
                ..options(&dir, 2..3, 1)
            },
        );
        refused(&tiny(), &options(&dir, 3..3, 1));
        refused(&tiny(), &options(&dir, 2..3, 0));
        fs::write(dir.0.join(shard_file(5)), b"").expect("writable");
        refused(&tiny(), &options(&dir, 4..6, 1));
        fs::remove_file(dir.0.join(shard_file(5))).expect("removable");
        assert!(files(&dir) == before);

        run(&tiny(), &options(&dir, 2..3, 1)).expect("the next range is the same dataset");
        assert!(verify(&dir.0, None, None).is_ok());
    }

    /// Shards 0..4 at concurrency 1 into `dir`, failing at shard 2, whose
    /// `.part` path is a directory: the run leaves shards 0 and 1 and its run
    /// file.
    fn interrupted(dir: &Scratch) {
        let obstacle = dir.0.join(format!("{}.part", shard_file(2)));
        fs::create_dir_all(&obstacle).expect("creatable");
        assert!(matches!(
            run(&tiny(), &options(dir, 0..4, 1)),
            Err(RunError::Failed(_))
        ));
        fs::remove_dir(&obstacle).expect("removable");
        let names: Vec<String> = files(dir).into_iter().map(|(name, _)| name).collect();
        assert_eq!(
            names,
            [
                "run-000000-000004.txt",
                "shard-000000.bin",
                "shard-000001.bin"
            ]
        );
    }

    /// An interrupted run, resumed, ends file for file as the run does
    /// uninterrupted, with no run file left: the finished shards kept rather
    /// than generated again, and the rest generated over a torn `.part`. A
    /// run that does not resume is refused.
    ///
    /// Sabotage: leaving the run file in place turned this red; so did
    /// generating the kept shards again instead of keeping them, and taking a
    /// run without `resume` over the unfinished one.
    #[test]
    fn a_resumed_run_ends_as_an_uninterrupted_one() {
        let whole = Scratch::new("whole");
        run(&tiny(), &options(&whole, 0..4, 1)).expect("generates");
        let dir = Scratch::new("resumed");
        interrupted(&dir);
        fs::write(dir.0.join(format!("{}.part", shard_file(3))), b"torn").expect("writable");
        let before = files(&dir);
        assert!(matches!(
            run(&tiny(), &options(&dir, 0..4, 1)),
            Err(RunError::Refused(_))
        ));
        assert!(files(&dir) == before);
        let lines = Mutex::new(Vec::new());
        generate(&tiny(), &resuming(&dir, 0..4, 2), &|line| {
            lock(&lines).push(line.to_owned());
        })
        .expect("resumes");
        assert!(files(&dir) == files(&whole));
        assert!(!dir.0.join(manifest::run_file(&(0..4))).exists());
        let mut shards: Vec<String> = lock(&lines)
            .iter()
            .filter(|line| line.starts_with("shard "))
            .cloned()
            .collect();
        shards.sort();
        assert_eq!(shards.len(), 4, "{shards:?}");
        for (index, line) in shards.iter().enumerate() {
            assert_eq!(line.contains("kept"), index < 2, "{line}");
        }
    }

    /// With no unfinished run to continue, a resume is a run.
    ///
    /// Sabotage: refusing a resume with no run file turned this red.
    #[test]
    fn a_resume_with_nothing_to_keep_is_a_run() {
        let plain = Scratch::new("plain");
        let resumed = Scratch::new("from-nothing");
        run(&tiny(), &options(&plain, 0..2, 1)).expect("generates");
        run(&tiny(), &resuming(&resumed, 0..2, 1)).expect("generates");
        assert!(files(&plain) == files(&resumed));
    }

    /// Each refusal comes before anything is written: a run file of another
    /// dataset, a resume of another range than the unfinished run's, a run
    /// over part of it, a misnamed run file, a shard no run file accounts
    /// for, and a kept shard with a record that does not check or a torn
    /// one. A disjoint range of the dataset runs beside the unfinished one.
    ///
    /// Sabotage, each alone and each red at its own case: not comparing the
    /// run file's text, nor the resume's range with the run file's; skipping
    /// a misnamed run file; keeping, on a resume, a shard no run file
    /// accounts for; keeping a shard unchecked; checking a kept shard's
    /// records but not its length.
    #[test]
    fn a_resume_keeps_only_checked_shards_of_its_own_run() {
        let dir = Scratch::new("resume-refusals");
        interrupted(&dir);
        let refused = |config: &GenConfig, options: &GenerateOptions| {
            let before = files(&dir);
            let result = run(config, options);
            assert!(matches!(result, Err(RunError::Refused(_))), "{result:?}");
            assert!(files(&dir) == before, "{options:?}");
        };
        refused(&GenConfig { seed: 2, ..tiny() }, &resuming(&dir, 0..4, 1));
        refused(
            &tiny(),
            &GenerateOptions {
                rev: REV.replace('0', "f"),
                ..resuming(&dir, 0..4, 1)
            },
        );
        refused(&tiny(), &resuming(&dir, 0..3, 1));
        refused(&tiny(), &resuming(&dir, 1..5, 1));
        refused(&tiny(), &options(&dir, 3..6, 1));

        let stray = dir.0.join(manifest::run_file(&(20..30)));
        let other = GenConfig { seed: 2, ..tiny() };
        fs::write(&stray, manifest::run_text(&other, REV, &(20..30))).expect("writable");
        refused(&tiny(), &options(&dir, 6..8, 1));
        fs::rename(&stray, dir.0.join("run-20-30.txt")).expect("renamable");
        refused(&tiny(), &options(&dir, 6..8, 1));
        fs::remove_file(dir.0.join("run-20-30.txt")).expect("removable");

        fs::copy(dir.0.join(shard_file(0)), dir.0.join(shard_file(9))).expect("copyable");
        refused(&tiny(), &resuming(&dir, 8..10, 1));
        fs::remove_file(dir.0.join(shard_file(9))).expect("removable");

        let shard = dir.0.join(shard_file(1));
        let good = fs::read(&shard).expect("written");
        let mut flipped = good.clone();
        flipped[4] ^= 1 << 3;
        fs::write(&shard, &flipped).expect("writable");
        refused(&tiny(), &resuming(&dir, 0..4, 1));
        fs::write(&shard, &good[..good.len() - 1]).expect("writable");
        refused(&tiny(), &resuming(&dir, 0..4, 1));
        fs::write(&shard, &good).expect("writable");

        run(&tiny(), &options(&dir, 4..6, 1)).expect("a disjoint range runs");
        run(&tiny(), &resuming(&dir, 0..4, 1)).expect("the shard restored, it resumes");
        assert!(verify(&dir.0, None, None).is_ok());
    }

    /// A replay checks what the digests cannot, that the header's config and
    /// seed make the shards: a manifest with its depth or its seed edited
    /// verifies without one and fails with one. A replay by code of another
    /// rev is refused.
    ///
    /// Sabotage: dropping the rev check turned this red; so did skipping the
    /// comparison, at the edited depth.
    #[test]
    fn a_replay_checks_the_header_the_digests_do_not() {
        let dir = Scratch::new("replay");
        run(&tiny(), &options(&dir, 0..2, 1)).expect("generates");
        let summary = verify(&dir.0, None, Some(REV)).expect("a fresh run replays");
        assert!(summary.ends_with("replayed"), "{summary}");
        assert!(verify(&dir.0, None, Some(&REV.replace('0', "f"))).is_err());

        let path = dir.0.join("manifest-000000-000002.txt");
        let text = fs::read_to_string(&path).expect("written");
        for (from, to) in [
            ("label-depth 2", "label-depth 3"),
            ("seed 0x0000000000000001", "seed 0x0000000000000002"),
        ] {
            let edited = text.replacen(from, to, 1);
            assert_ne!(edited, text, "{from:?} is not in the text");
            fs::write(&path, edited).expect("writable");
            assert!(verify(&dir.0, None, None).is_ok(), "{to}");
            let replayed = verify(&dir.0, None, Some(REV));
            assert!(
                replayed.as_ref().is_err_and(|e| e.contains("replayed")),
                "{to}: {replayed:?}"
            );
        }
    }

    /// Each flag is recomputed: with the in-check or the capture flag
    /// flipped, the record is refused, naming that flag. The move captures,
    /// so the flipped capture flag reads `false`.
    ///
    /// Sabotage: dropping either flag's check turned this red, at that flag.
    #[test]
    fn a_record_with_a_wrong_flag_is_refused() {
        let game =
            rinsai_game::Game::from_usi_position("startpos moves 7g7f 3c3d").expect("parses");
        let mv = rinsai_game::move_from_usi("8h2b+", shogi_core::Color::Black).expect("USI");
        let bytes = record::encode(
            game.position(),
            rinsai_search::Score::cp(0),
            mv,
            record::GameResult::Draw,
        )
        .expect("a full set");
        assert!(record::decode(&bytes).expect("decodes").capture);
        assert_eq!(check_record(&bytes), Ok(()));
        for (bit, flag) in [(3, "in-check"), (4, "capture")] {
            let mut flipped = bytes;
            flipped[4] ^= 1 << bit;
            let refused = check_record(&flipped);
            assert!(
                refused.as_ref().is_err_and(|e| e.starts_with(flag)),
                "{refused:?}"
            );
        }
    }

    /// What the command line never sends, the library refuses before it
    /// writes: a config `GenConfig::check` refuses, a range whose games a
    /// `u64` does not number, and an empty range to verify.
    ///
    /// Sabotage: dropping `generate`'s call to `check`, its game-index check,
    /// or `verify`'s empty-range check, each alone, turned this red.
    #[test]
    fn what_no_manifest_can_state_is_refused() {
        let dir = Scratch::new("invalid");
        for config in [
            GenConfig {
                random_plies: RangeInclusive::new(16, 8),
                ..tiny()
            },
            GenConfig {
                name: "two words".to_owned(),
                ..tiny()
            },
            GenConfig {
                label_depth: 0,
                ..tiny()
            },
            GenConfig {
                games_per_shard: u64::MAX / 2,
                ..tiny()
            },
        ] {
            let result = run(&config, &options(&dir, 2..3, 1));
            assert!(
                matches!(result, Err(RunError::Refused(_))),
                "{config:?}: {result:?}"
            );
            assert!(!dir.0.exists(), "{config:?}");
        }
        run(&tiny(), &options(&dir, 0..1, 1)).expect("generates");
        assert!(verify(&dir.0, Some(0..0), None).is_err());
    }

    /// A table other than the config states can label differently from the
    /// dataset, so the run fails before its first game: zero still gets a
    /// slot, three MiB rounds down to two, and a size no allocator gives
    /// falls back.
    ///
    /// Sabotage: deleting `EnginePlayer::new`'s size check turned this red;
    /// so did deleting only its refusal of zero.
    #[test]
    fn a_table_the_config_does_not_get_fails_the_run() {
        for hash_mb in [0, 3, usize::MAX] {
            let dir = Scratch::new("table");
            let config = GenConfig { hash_mb, ..tiny() };
            assert!(
                matches!(
                    run(&config, &options(&dir, 0..1, 1)),
                    Err(RunError::Failed(_))
                ),
                "{hash_mb}"
            );
            assert!(files(&dir).is_empty(), "{hash_mb}");
        }
    }

    /// Sabotage: calling `progress` outside `catch_unwind` turned this red.
    #[test]
    fn a_panicking_progress_line_does_not_end_the_run() {
        let dir = Scratch::new("progress");
        let manifest = generate(&tiny(), &options(&dir, 0..2, 2), &|_| {
            panic!("stderr is gone")
        })
        .expect("generates");
        assert_eq!(manifest.shards.len(), 2);
        assert!(verify(&dir.0, None, None).is_ok());
    }

    /// Every write fails as a closed pipe does.
    struct Closed {
        writes: usize,
    }

    impl Write for Closed {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            Err(io::ErrorKind::BrokenPipe.into())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Sabotage: carrying on past the broken pipe turned this red, with 28
    /// writes.
    #[test]
    fn dump_stops_with_success_at_a_broken_pipe() {
        let dir = Scratch::new("pipe");
        let manifest = run(&tiny(), &options(&dir, 0..1, 1)).expect("generates");
        assert!(manifest.shards[0].records > 1, "one record proves no stop");
        let mut closed = Closed { writes: 0 };
        dump(&dir.0.join(shard_file(0)), 0, None, &mut closed).expect("a closed pipe is success");
        assert_eq!(closed.writes, 1);
    }

    #[test]
    fn dump_writes_one_line_per_record() {
        let dir = Scratch::new("dump");
        let manifest = run(&tiny(), &options(&dir, 0..1, 1)).expect("generates");
        let mut out = Vec::new();
        dump(&dir.0.join(shard_file(0)), 1, Some(3), &mut out).expect("dumps");
        let text = String::from_utf8(out).expect("UTF-8");
        let lines: Vec<&str> = text.lines().collect();
        assert!(manifest.shards[0].records >= 4, "the fixture is too short");
        assert_eq!(lines.len(), 3);
        for line in lines {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 6, "{line}");
            assert!(fields[0].ends_with(" 1"), "{line}");
        }
    }

    /// The SHA-256 of one small shard, pinned, so every architecture CI and
    /// a developer's `cargo test` run on checks that the generator's bytes do
    /// not depend on the machine.
    ///
    /// ⚠️ A failure on every architecture after an intended change to the
    /// search, the record format or the game loop means re-pin. A failure on
    /// one architecture only is a determinism bug.
    ///
    /// Sabotage: sorting the opening's legal moves by descending code turned
    /// this red.
    #[test]
    fn a_small_shard_has_its_pinned_checksum() {
        let dir = Scratch::new("pinned");
        let config = GenConfig {
            label_depth: 4,
            max_plies: 40,
            ..tiny()
        };
        let manifest = run(&config, &options(&dir, 0..1, 1)).expect("generates");
        let bytes = shard_bytes(&dir, 0);
        assert!(
            bytes
                .as_chunks::<RECORD_BYTES>()
                .0
                .iter()
                .any(|r| record::decode(r).expect("decodes").capture),
            "the shard holds no capture, so it reaches little of the search"
        );
        assert_eq!(manifest.shards[0].records, 60);
        assert_eq!(
            sha256::hex(&manifest.shards[0].sha256),
            "53fa7cdf519dd3a527c7f16aab0f607e836d6b35be1948d31513154c9e7aaff3"
        );
    }
}
