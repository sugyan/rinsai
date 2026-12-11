//! A run: shards generated in parallel, a manifest over them, and the two
//! readers — `verify` and `dump`.

use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use rinsai_game::Outcome;
use shogi_core::{Move, ToUsi};

use crate::config::GenConfig;
use crate::manifest::{MAX_SHARDS, Manifest, ShardEntry, shard_file};
use crate::play::{EnginePlayer, Played, Trace, play_game};
use crate::record::{self, RECORD_BYTES};
use crate::sha256::{self, Sha256};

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
    /// there are shards is reduced to that.
    pub concurrency: usize,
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
/// ⚠️ On failure no manifest is written, and the shards already finished
/// stay on disk, blocking a rerun of their range until they are removed.
pub fn generate(
    config: &GenConfig,
    options: &GenerateOptions,
    progress: &(dyn Fn(&str) + Sync),
) -> Result<Manifest, RunError> {
    let progress = |line: &str| {
        let _ = panic::catch_unwind(AssertUnwindSafe(|| progress(line)));
    };
    let range = options.shards.clone();
    preflight(config, options)?;
    fs::create_dir_all(&options.out)
        .map_err(|e| RunError::Refused(format!("{}: {e}", options.out.display())))?;

    let workers = options
        .concurrency
        .min(usize::try_from(range.end - range.start).unwrap_or(usize::MAX));
    let next = AtomicU64::new(range.start);
    let failed = AtomicBool::new(false);
    let done: Mutex<Vec<ShardDone>> = Mutex::new(Vec::new());
    let error: Mutex<Option<String>> = Mutex::new(None);

    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut player = match EnginePlayer::new(config.label_depth, config.hash_mb) {
                    Ok(player) => player,
                    Err(e) => {
                        failed.store(true, Ordering::Relaxed);
                        lock(&error).get_or_insert(e);
                        return;
                    }
                };
                while !failed.load(Ordering::Relaxed) {
                    let shard = next.fetch_add(1, Ordering::Relaxed);
                    if shard >= range.end {
                        break;
                    }
                    match run_shard(config, &mut player, shard, &options.out, &failed) {
                        Ok(Some(finished)) => {
                            progress(&shard_line(&finished));
                            lock(&done).push(finished);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            lock(&error).get_or_insert(e);
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = lock(&error).take() {
        return Err(RunError::Failed(e));
    }

    let mut done = std::mem::take(&mut *lock(&done));
    done.sort_by_key(|d| d.entry.index);
    let manifest = Manifest {
        config: config.clone(),
        rev: options.rev.clone(),
        shards: done.iter().map(|d| d.entry.clone()).collect(),
    };
    let path = options.out.join(manifest.file_name());
    write_atomically(&path, manifest.render().as_bytes())
        .map_err(|e| RunError::Failed(format!("{}: {e}", path.display())))?;

    let sum = |f: fn(&ShardDone) -> u64| done.iter().map(f).sum::<u64>();
    progress(&format!(
        "done: {} shards, {} records, {} void games, {} nodes; manifest {}",
        done.len(),
        sum(|d| d.entry.records),
        sum(|d| d.void),
        sum(|d| d.nodes),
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

/// Everything `generate` refuses before it searches.
fn preflight(config: &GenConfig, options: &GenerateOptions) -> Result<(), RunError> {
    let refuse = |why: String| Err(RunError::Refused(why));
    let range = &options.shards;
    if range.start >= range.end || range.end > MAX_SHARDS {
        return refuse(format!(
            "shards {}..{} is not a non-empty range below {MAX_SHARDS}",
            range.start, range.end
        ));
    }
    if options.concurrency == 0 {
        return refuse("concurrency must be at least 1".to_owned());
    }
    if !crate::manifest::is_full_rev(&options.rev) {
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
        let theirs = manifest.range();
        if theirs.start < range.end && range.start < theirs.end {
            return refuse(format!(
                "{} already covers part of the range",
                path.display()
            ));
        }
    }
    for index in range.clone() {
        let path = options.out.join(shard_file(index));
        if path.exists() {
            return refuse(format!("{} already exists", path.display()));
        }
    }
    Ok(())
}

/// Every manifest in `dir`, parsed. A missing directory holds none.
fn manifests(dir: &Path) -> Result<Vec<(PathBuf, Manifest)>, String> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    let mut found = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        let is_manifest = path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            n.starts_with("manifest-")
                && Path::new(n)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
        });
        if !is_manifest {
            continue;
        }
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

/// Plays shard `shard`'s games in index order and writes them. `None` when
/// another worker failed first.
fn run_shard(
    config: &GenConfig,
    player: &mut EnginePlayer,
    shard: u64,
    out: &Path,
    failed: &AtomicBool,
) -> Result<Option<ShardDone>, String> {
    let nodes_before = player.nodes();
    let mut bytes: Vec<u8> = Vec::new();
    let mut void = 0;
    let mut outcomes = [0; 5];
    let games = shard * config.games_per_shard..(shard + 1) * config.games_per_shard;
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
    let path = out.join(shard_file(shard));
    write_atomically(&path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(ShardDone {
        entry: ShardEntry {
            index: shard,
            records: (bytes.len() / RECORD_BYTES) as u64,
            sha256: sha256::digest(&bytes),
        },
        void,
        nodes: player.nodes() - nodes_before,
        outcomes,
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
/// Returns a one-line summary.
pub fn verify(dir: &Path, shards: Option<Range<u64>>) -> Result<String, String> {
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
            if picked.len() as u64 != range.end.saturating_sub(range.start) {
                return Err(format!(
                    "shards {}..{} are not all in a manifest",
                    range.start, range.end
                ));
            }
            picked
        }
    };

    let mut records = 0;
    for entry in &selected {
        let path = dir.join(shard_file(entry.index));
        let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let at = |what: String| format!("{}: {what}", path.display());
        if bytes.len() as u64 != entry.records * RECORD_BYTES as u64 {
            return Err(at(format!(
                "{} bytes, not {} records",
                bytes.len(),
                entry.records
            )));
        }
        let mut hasher = Sha256::default();
        hasher.update(&bytes);
        if hasher.finish() != entry.sha256 {
            return Err(at("SHA-256 does not match the manifest".to_owned()));
        }
        for (i, chunk) in bytes.as_chunks::<RECORD_BYTES>().0.iter().enumerate() {
            check_record(chunk).map_err(|e| at(format!("record {i}: {e}")))?;
        }
        records += entry.records;
    }
    Ok(format!(
        "{} shards, {records} records verified",
        selected.len()
    ))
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
    let capture = matches!(r.mv, Move::Normal { to, .. } if r.position.piece_at(to).is_some());
    if capture != r.capture {
        return Err(format!("capture flag {} is wrong", r.capture));
    }
    if !rinsai_search::is_legal(game.position(), r.mv) {
        return Err(format!("{} is not legal", r.mv.to_usi_owned()));
    }
    Ok(())
}

/// Writes one tab-separated line per record of the shard at `path`: SFEN
/// (move number 1), score, USI move, result, `check` or `-`, `capture` or
/// `-`. Starts at record `skip`, and stops after `count` when given, or with
/// success at a broken pipe.
///
/// Caller to come: the trainer's reader, whose parity test compares its
/// decoding against these lines.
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
    use std::sync::atomic::AtomicUsize;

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
        let summary = verify(&dir.0, None).expect("a fresh run verifies");
        assert!(summary.starts_with("2 shards"), "{summary}");
        assert!(verify(&dir.0, Some(1..2)).is_ok());
        assert!(
            verify(&dir.0, Some(1..3)).is_err(),
            "shard 2 is in no manifest"
        );

        let path = dir.0.join(shard_file(1));
        let mut bytes = fs::read(&path).expect("written");
        bytes[45] ^= 0x10;
        fs::write(&path, &bytes).expect("writable");
        assert!(verify(&dir.0, None).is_err());
        assert!(verify(&dir.0, Some(0..1)).is_ok(), "shard 0 is untouched");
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
        assert!(verify(&dir.0, None).is_ok());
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
        assert!(verify(&dir.0, None).is_ok());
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
