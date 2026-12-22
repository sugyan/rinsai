//! A run: shards generated in parallel, a manifest over them, and the two
//! readers — `verify` and `dump`.

use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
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
/// A run holds its run file locked from before its first game until its
/// manifest is written, and records each shard there before the shard takes
/// its name. ⚠️ A run that fails leaves the file and its shards, and only a
/// resume of the same range and dataset keeps them, each only as recorded.
/// A run file left once the manifest is written is a progress line, not a
/// failure.
pub fn generate(
    config: &GenConfig,
    options: &GenerateOptions,
    progress: &(dyn Fn(&str) + Sync),
) -> Result<Manifest, RunError> {
    let progress = |line: &str| {
        let _ = panic::catch_unwind(AssertUnwindSafe(|| progress(line)));
    };
    let range = options.shards.clone();
    let (kept, resumed) = preflight(config, options)?;
    fs::create_dir_all(&options.out).map_err(|e| refused_at(&options.out, e))?;

    let missing: Vec<u64> = range
        .clone()
        .filter(|index| kept.binary_search_by_key(index, |k| k.index).is_err())
        .collect();
    let players = (0..options.concurrency.min(missing.len()))
        .map(|_| EnginePlayer::new(config.label_depth, config.label_nodes, config.hash_mb))
        .collect::<Result<Vec<_>, _>>()
        .map_err(RunError::Failed)?;
    let run = RunFile::hold(
        options.out.join(manifest::run_file(&range)),
        resumed,
        &manifest::run_header(config, &options.rev, &range),
    )?;
    for entry in &kept {
        progress(&format!(
            "shard {}: kept from the unfinished run, {} records",
            entry.index, entry.records
        ));
    }

    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let done: Mutex<Vec<ShardDone>> = Mutex::new(Vec::new());
    let error: Mutex<Option<String>> = Mutex::new(None);
    thread::scope(|scope| {
        for mut player in players {
            let (next, failed, done, error, missing, run) =
                (&next, &failed, &done, &error, &missing, &run);
            scope.spawn(move || {
                while !failed.load(Ordering::Relaxed) {
                    let Some(&shard) = missing.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    match run_shard(config, &mut player, shard, &options.out, run, failed) {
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
    write_part(&path, manifest.render().as_bytes())
        .and_then(|part| fs::rename(part, &path))
        .map_err(|e| RunError::Failed(format!("{}: {e}", path.display())))?;
    if let Err(e) = fs::remove_file(&run.path) {
        progress(&format!(
            "{}: {e}; the manifest is written, so it may be removed",
            run.path.display()
        ));
    }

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

/// A run file a resume continues: locked, and `whole` the length of its
/// header and whole lines, or 0 when its header is not whole.
struct Resumed {
    file: fs::File,
    whole: u64,
}

/// Everything `generate` refuses before it writes. Returns the shards of
/// the range an unfinished run of it left, each as its run file records it,
/// and on a resume that run file.
fn preflight(
    config: &GenConfig,
    options: &GenerateOptions,
) -> Result<(Vec<ShardEntry>, Option<Resumed>), RunError> {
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
    // ⚠️ Run files are read before manifests are listed: a run removes its
    // run file only once its manifest is written, so a run file gone by its
    // reading has a manifest the listing below finds.
    let mut listed: Vec<ShardEntry> = Vec::new();
    let mut resumed = None;
    for (path, theirs) in run_files(&options.out).map_err(RunError::Refused)? {
        let to_resume = options.resume && theirs == *range;
        let header = manifest::run_header(config, &options.rev, &theirs);
        let file = match fs::OpenOptions::new()
            .read(true)
            .append(to_resume)
            .open(&path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(refused_at(&path, e)),
        };
        if to_resume {
            take_lock(&file, &path)?;
        }
        let limit = if to_resume {
            u64::MAX
        } else {
            header.len() as u64
        };
        let mut text = Vec::new();
        (&file)
            .take(limit)
            .read_to_end(&mut text)
            .map_err(|e| refused_at(&path, e))?;
        let cut = text.len().min(header.len());
        if !header.as_bytes().starts_with(&text[..cut]) {
            return refuse(format!(
                "{} is a run of another dataset; one dataset per directory",
                path.display()
            ));
        }
        if to_resume {
            let mut whole = 0;
            if cut == header.len() {
                let (entries, lines) =
                    manifest::run_entries(&text[cut..], range).map_err(|e| refused_at(&path, e))?;
                listed = entries;
                whole = cut + lines;
            }
            resumed = Some(Resumed {
                file,
                whole: whole as u64,
            });
        } else if overlap(&theirs, range) {
            return refuse(if options.resume {
                format!(
                    "{} is an unfinished run of shards {}..{}: a resume names exactly its range",
                    path.display(),
                    theirs.start,
                    theirs.end
                )
            } else {
                format!(
                    "{} is an unfinished run over part of the range: resume it, or remove it \
                     and its shards",
                    path.display()
                )
            });
        }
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
    let mut kept = Vec::new();
    for index in range.clone() {
        let path = options.out.join(shard_file(index));
        if !path.exists() {
            continue;
        }
        let Ok(i) = listed.binary_search_by_key(&index, |entry| entry.index) else {
            let why = if options.resume {
                ", and no run file of this range records it"
            } else {
                "; a run does not overwrite a shard"
            };
            return refuse(format!("{} already exists{why}", path.display()));
        };
        let bytes = fs::read(&path).map_err(|e| refused_at(&path, e))?;
        let found = entry_of(index, &bytes);
        if found != listed[i] {
            return refuse(format!(
                "{} is not the shard its run file records; remove it to generate it again",
                path.display()
            ));
        }
        kept.push(found);
    }
    Ok((kept, resumed))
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

/// A run file, locked until it is dropped.
struct RunFile {
    path: PathBuf,
    file: Mutex<fs::File>,
}

impl RunFile {
    /// Holds the run file at `path`, cut back to `header` and the whole lines
    /// after it: `resumed`, or else a new file, locked.
    fn hold(path: PathBuf, resumed: Option<Resumed>, header: &str) -> Result<Self, RunError> {
        let failed = |e: io::Error| RunError::Failed(format!("{}: {e}", path.display()));
        let (mut file, whole) = match resumed {
            Some(Resumed { file, whole }) => {
                file.set_len(whole).map_err(failed)?;
                (file, whole)
            }
            None => {
                let created = fs::OpenOptions::new()
                    .append(true)
                    .create_new(true)
                    .open(&path);
                let file = match created {
                    Ok(file) => file,
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                        return Err(RunError::Refused(format!(
                            "{} was created meanwhile, by another run of this range",
                            path.display()
                        )));
                    }
                    Err(e) => return Err(failed(e)),
                };
                take_lock(&file, &path)?;
                (file, 0)
            }
        };
        if whole == 0 {
            file.write_all(header.as_bytes()).map_err(failed)?;
        }
        file.sync_all().map_err(failed)?;
        Ok(Self {
            path,
            file: Mutex::new(file),
        })
    }

    /// Records `entry`, synced.
    fn record(&self, entry: &ShardEntry) -> Result<(), String> {
        let mut file = lock(&self.file);
        file.write_all(manifest::entry_line(entry).as_bytes())
            .and_then(|()| file.sync_data())
            .map_err(|e| format!("{}: {e}", self.path.display()))
    }
}

/// Takes the lock of `file`, at `path`, without waiting.
fn take_lock(file: &fs::File, path: &Path) -> Result<(), RunError> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(fs::TryLockError::WouldBlock) => Err(RunError::Refused(format!(
            "{} is held by a run under way",
            path.display()
        ))),
        Err(fs::TryLockError::Error(e)) => Err(refused_at(path, e)),
    }
}

/// A refusal naming `path`.
fn refused_at(path: &Path, why: impl fmt::Display) -> RunError {
    RunError::Refused(format!("{}: {why}", path.display()))
}

/// The entry of shard `index`, whose bytes are `bytes`.
fn entry_of(index: u64, bytes: &[u8]) -> ShardEntry {
    ShardEntry {
        index,
        records: (bytes.len() / RECORD_BYTES) as u64,
        sha256: sha256::digest(bytes),
    }
}

/// Plays shard `shard`, records it in `run`, and gives it its name. `None`
/// when another worker failed first.
fn run_shard(
    config: &GenConfig,
    player: &mut EnginePlayer,
    shard: u64,
    out: &Path,
    run: &RunFile,
    failed: &AtomicBool,
) -> Result<Option<ShardDone>, String> {
    let Some(played) = play_shard(config, player, shard, failed)? else {
        return Ok(None);
    };
    let path = out.join(shard_file(shard));
    let at = |e: io::Error| format!("{}: {e}", path.display());
    let part = write_part(&path, &played.bytes).map_err(at)?;
    let entry = entry_of(shard, &played.bytes);
    run.record(&entry)?;
    fs::rename(&part, &path).map_err(at)?;
    Ok(Some(ShardDone {
        entry,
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

/// Writes `bytes` to `path` with `.part` appended and syncs it, so that
/// renaming it to `path` leaves `path` absent or complete. Returns its path.
fn write_part(path: &Path, bytes: &[u8]) -> io::Result<PathBuf> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let mut file = fs::File::create(&part)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(part)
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
            first.config.label_nodes,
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
            label_nodes: None,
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

    /// Runs `options` over `tiny()` with shard `at`'s `.part` path a
    /// directory, which fails the run there.
    fn fail_at(options: &GenerateOptions, at: u64) {
        let obstacle = options.out.join(format!("{}.part", shard_file(at)));
        fs::create_dir_all(&obstacle).expect("creatable");
        let result = run(&tiny(), options);
        assert!(matches!(result, Err(RunError::Failed(_))), "{result:?}");
        fs::remove_dir(&obstacle).expect("removable");
    }

    /// Shards 0..4 at concurrency 1 into `dir`, failed at shard 2: the run
    /// leaves shards 0 and 1 and its run file.
    fn interrupted(dir: &Scratch) {
        fail_at(&options(dir, 0..4, 1), 2);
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

    /// Resumed through what interruptions leave — a run file torn before its
    /// header was whole and after its last whole line, a shard recorded but
    /// not named, a torn `.part` — a run ends file for file as it does
    /// uninterrupted, with no run file left, keeping the shards recorded and
    /// present. A run that does not resume is refused.
    ///
    /// Sabotage, each alone: not writing a torn header again turned this red,
    /// and so did reading a torn last line as a whole one, each at the second
    /// resume, which refused the run file; not cutting that line off, and not
    /// taking identical lines once, at the last resume, likewise; leaving the
    /// run file in place; generating the kept shards again instead of keeping
    /// them; and continuing the unfinished run without `resume`.
    #[test]
    fn a_resumed_run_ends_as_an_uninterrupted_one() {
        let whole = Scratch::new("whole");
        run(&tiny(), &options(&whole, 0..4, 1)).expect("generates");
        let dir = Scratch::new("resumed");
        let run_path = dir.0.join(manifest::run_file(&(0..4)));
        fs::create_dir_all(&dir.0).expect("creatable");
        fs::write(&run_path, "rinsai-selfplay ru").expect("writable");
        fail_at(&resuming(&dir, 0..4, 1), 2);
        let mut left = fs::OpenOptions::new()
            .append(true)
            .open(&run_path)
            .expect("left");
        left.write_all(b"shard 2 records").expect("writable");
        drop(left);
        fs::remove_file(dir.0.join(shard_file(1))).expect("removable");
        fail_at(&resuming(&dir, 0..4, 1), 3);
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
        let mut shards: Vec<String> = lock(&lines)
            .iter()
            .filter(|line| line.starts_with("shard "))
            .cloned()
            .collect();
        shards.sort();
        assert_eq!(shards.len(), 4, "{shards:?}");
        for (index, line) in shards.iter().enumerate() {
            assert_eq!(line.contains("kept"), index < 3, "{line}");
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
    /// over part of it, a misnamed run file, a shard no run file records, a
    /// shard other than its run file records, and a run file line its run
    /// would not write. A disjoint range of the dataset runs beside the
    /// unfinished one.
    ///
    /// Sabotage, each alone and each red at its own case: not comparing the
    /// run file's header on a resume (another seed), nor elsewhere in the
    /// directory (another dataset's run); taking a run file whose range only
    /// overlaps the resume's (a range inside); taking a run over part of the
    /// unfinished one; skipping a misnamed run file; keeping, on a resume, a
    /// shard no run file records (a shard with no run file), and only when a
    /// run file is there (a shard its run file does not record); not comparing
    /// a kept shard with its record (a flag flipped), or checking its records
    /// instead (a record short); keeping a run file line outside the range.
    #[test]
    fn a_resume_keeps_only_what_its_run_file_records() {
        let dir = Scratch::new("resume-refusals");
        interrupted(&dir);
        let refused = |case: &str, config: &GenConfig, options: &GenerateOptions| {
            let before = files(&dir);
            let result = run(config, options);
            assert!(
                matches!(result, Err(RunError::Refused(_))),
                "{case}: {result:?}"
            );
            assert!(files(&dir) == before, "{case}");
        };
        let seed_2 = GenConfig { seed: 2, ..tiny() };
        refused("another seed", &seed_2, &resuming(&dir, 0..4, 1));
        let other_rev = GenerateOptions {
            rev: REV.replace('0', "f"),
            ..resuming(&dir, 0..4, 1)
        };
        refused("another rev", &tiny(), &other_rev);
        refused("a range inside", &tiny(), &resuming(&dir, 0..3, 1));
        refused("a range across", &tiny(), &resuming(&dir, 1..5, 1));
        refused("a run over part", &tiny(), &options(&dir, 3..6, 1));

        let stray = dir.0.join(manifest::run_file(&(20..30)));
        fs::write(&stray, manifest::run_header(&seed_2, REV, &(20..30))).expect("writable");
        refused("another dataset's run", &tiny(), &options(&dir, 6..8, 1));
        fs::rename(&stray, dir.0.join("run-20-30.txt")).expect("renamable");
        refused("a misnamed run file", &tiny(), &options(&dir, 6..8, 1));
        fs::remove_file(dir.0.join("run-20-30.txt")).expect("removable");

        for (case, index, range) in [
            ("a shard with no run file", 9, 8..10),
            ("a shard its run file does not record", 3, 0..4),
        ] {
            let copy = dir.0.join(shard_file(index));
            fs::copy(dir.0.join(shard_file(0)), &copy).expect("copyable");
            refused(case, &tiny(), &resuming(&dir, range, 1));
            fs::remove_file(&copy).expect("removable");
        }

        let shard = dir.0.join(shard_file(1));
        let good = fs::read(&shard).expect("written");
        let mut flipped = good.clone();
        flipped[4] ^= 1 << 3;
        let others: [(&str, &[u8]); 4] = [
            ("a flag flipped", &flipped),
            ("a byte short", &good[..good.len() - 1]),
            ("a record short", &good[..good.len() - RECORD_BYTES]),
            ("empty", &[]),
        ];
        for (case, bytes) in others {
            fs::write(&shard, bytes).expect("writable");
            refused(case, &tiny(), &resuming(&dir, 0..4, 1));
        }
        fs::write(&shard, &good).expect("writable");

        let run_path = dir.0.join(manifest::run_file(&(0..4)));
        let recorded = fs::read(&run_path).expect("left");
        let stranger = ShardEntry {
            index: 4,
            records: 0,
            sha256: sha256::digest(b""),
        };
        let mut edited = recorded.clone();
        edited.extend_from_slice(manifest::entry_line(&stranger).as_bytes());
        fs::write(&run_path, &edited).expect("writable");
        refused(
            "a line outside the range",
            &tiny(),
            &resuming(&dir, 0..4, 1),
        );
        fs::write(&run_path, &recorded).expect("writable");

        run(&tiny(), &options(&dir, 4..6, 1)).expect("a disjoint range runs");
        run(&tiny(), &resuming(&dir, 0..4, 1)).expect("restored, it resumes");
        assert!(verify(&dir.0, None, None).is_ok());
    }

    /// A run under way holds its range: a resume of it, tried at each of the
    /// run's progress lines, is refused, whether the run started fresh or
    /// resumed, and the run finishes and verifies.
    ///
    /// Sabotage: not taking the lock on a resume turned this red; so did not
    /// taking it on a fresh run.
    #[test]
    fn a_run_under_way_holds_its_range() {
        let tried = Mutex::new(Vec::new());
        let under_way = |options: &GenerateOptions| {
            let again = GenerateOptions {
                resume: true,
                concurrency: 1,
                ..options.clone()
            };
            generate(&tiny(), options, &|line| {
                if line.starts_with("shard ") {
                    let result = run(&tiny(), &again);
                    lock(&tried).push(result);
                }
            })
            .expect("the run under way finishes");
            assert!(verify(&options.out, None, None).is_ok());
        };
        let fresh = Scratch::new("held-fresh");
        under_way(&options(&fresh, 0..2, 1));
        let resumed = Scratch::new("held-resumed");
        interrupted(&resumed);
        under_way(&resuming(&resumed, 0..4, 1));
        let tried = tried.into_inner().expect("unpoisoned");
        assert_eq!(
            tried.len(),
            6,
            "two shards generated, then two kept and two"
        );
        for result in &tried {
            assert!(matches!(result, Err(RunError::Refused(_))), "{result:?}");
        }
    }

    /// A run file the run cannot remove once its manifest is written does
    /// not fail the run, which names the file in a progress line. A directory
    /// put in its place stands in for one.
    ///
    /// Sabotage: failing the run at the removal turned this red.
    #[test]
    fn a_run_file_left_after_the_manifest_is_a_progress_line() {
        let dir = Scratch::new("left");
        let run_path = dir.0.join(manifest::run_file(&(0..1)));
        let lines = Mutex::new(Vec::new());
        generate(&tiny(), &options(&dir, 0..1, 1), &|line| {
            if line.starts_with("shard 0:") {
                fs::remove_file(&run_path).expect("held");
                fs::create_dir_all(run_path.join("entry")).expect("creatable");
            }
            lock(&lines).push(line.to_owned());
        })
        .expect("the run is finished");
        assert!(verify(&dir.0, None, None).is_ok());
        let lines = lines.into_inner().expect("unpoisoned");
        let named = run_path.display().to_string();
        assert!(
            lines.iter().any(|line| line.starts_with(&named)),
            "{lines:?}"
        );
    }

    /// A run file listed but gone by its reading is passed over: a dangling
    /// link stands in for one whose run finished in between.
    ///
    /// Sabotage: refusing at the run file's absence turned this red.
    #[cfg(unix)]
    #[test]
    fn a_run_file_gone_by_its_reading_is_passed_over() {
        let dir = Scratch::new("gone");
        fs::create_dir_all(&dir.0).expect("creatable");
        std::os::unix::fs::symlink(
            dir.0.join("finished"),
            dir.0.join(manifest::run_file(&(4..6))),
        )
        .expect("linkable");
        run(&tiny(), &options(&dir, 0..2, 1)).expect("generates");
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

    /// A run with a budget replays, and its manifest with the budget dropped
    /// verifies without a replay and fails with one.
    ///
    /// Sabotage, each alone: generating without the config's budget, and
    /// replaying without the manifest's, turned this red at the fresh run's
    /// replay; `EnginePlayer` searching with no node limit, at the edited
    /// manifest's.
    #[test]
    fn a_replay_searches_within_the_manifests_budget() {
        let dir = Scratch::new("budget");
        let config = GenConfig {
            label_nodes: Some(1),
            ..tiny()
        };
        run(&config, &options(&dir, 0..1, 1)).expect("generates");
        verify(&dir.0, None, Some(REV)).expect("a fresh run replays");

        let path = dir.0.join("manifest-000000-000001.txt");
        let text = fs::read_to_string(&path).expect("written");
        let edited = text.replacen("label-nodes 1\n", "label-nodes none\n", 1);
        assert_ne!(edited, text, "the budget is not in the text");
        fs::write(&path, edited).expect("writable");
        assert!(verify(&dir.0, None, None).is_ok());
        let replayed = verify(&dir.0, None, Some(REV));
        assert!(
            replayed.as_ref().is_err_and(|e| e.contains("replayed")),
            "{replayed:?}"
        );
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

    /// The same pin under a node budget, which the unbudgeted shard never
    /// reaches: where the budget stops each labelling search decides these
    /// bytes too.
    ///
    /// ⚠️ Re-pin as `a_small_shard_has_its_pinned_checksum` says. The first
    /// assertion is what keeps the fixture within the budget's reach.
    ///
    /// Sabotage, each alone: polling every 1000 nodes rather than 1024, and
    /// playing the search's answer with the finished iteration's label,
    /// turned this red.
    #[test]
    fn a_budgeted_shard_has_its_pinned_checksum() {
        let shard = |label_nodes| {
            let dir = Scratch::new("pinned-budget");
            let config = GenConfig {
                label_depth: 6,
                label_nodes: Some(label_nodes),
                max_plies: 40,
                ..tiny()
            };
            let manifest = run(&config, &options(&dir, 0..1, 1)).expect("generates");
            sha256::hex(&manifest.shards[0].sha256)
        };
        let budgeted = shard(10_000);
        assert_ne!(
            budgeted,
            shard(20_000),
            "a larger budget changes nothing, so this one is out of the shard's reach"
        );
        assert_eq!(
            budgeted,
            "90126cc1093e8e90ba70f82d23db345d6f9316a7a40e27895722b85a6e4f5711"
        );
    }
}
