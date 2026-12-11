//! Which commit the generator's sources are, for the build script to hand to
//! `generate` as its default `--rev`: the newest commit touching any of
//! [`SOURCES`]. Commits touching nothing else — a dataset's manifest, a
//! document, a crate the generator does not link — leave it where it was.

use std::path::Path;
use std::process::Command;

/// Paths holding everything that compiles into the generator, from the
/// repository's top: its crate, the workspace crates it links, and the
/// workspace's manifest and lock file.
pub(crate) const SOURCES: [&str; 6] = [
    "crates/rinsai-selfplay",
    "crates/rinsai-game",
    "crates/rinsai-search",
    "crates/rinsai-nnue",
    "Cargo.toml",
    "Cargo.lock",
];

/// The commit whose [`SOURCES`] the checkout around `dir` holds. Refused
/// while a file under them is modified, staged or untracked; dotfiles, which
/// compile into nothing, are left out.
pub(crate) fn source_rev(dir: &Path) -> Result<String, String> {
    let mut pathspecs: Vec<String> = SOURCES.iter().map(|p| format!(":(top){p}")).collect();
    pathspecs.push(":(top,exclude,glob)**/.*".to_owned());
    let status = [
        "--no-optional-locks",
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
    ];
    if !git(dir, &status, &pathspecs)?.is_empty() {
        return Err("its sources have uncommitted changes".to_owned());
    }
    let rev = git(dir, &["rev-list", "-1", "HEAD", "--"], &pathspecs)?;
    if rev.is_empty() {
        return Err("no commit holds its sources".to_owned());
    }
    Ok(rev)
}

/// `git -C dir args paths`'s standard output, trimmed. Every inherited `GIT_`
/// variable is dropped: ⚠️ under a git hook they point at another index or
/// repository than the one around `dir`.
pub(crate) fn git(dir: &Path, args: &[&str], paths: &[String]) -> Result<String, String> {
    let output = without_git_env(Command::new("git"))
        .arg("-C")
        .arg(dir)
        .args(args)
        .args(paths)
        .output()
        .map_err(|e| format!("git: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map(|s| s.trim().to_owned())
        .map_err(|e| format!("git {}: {e}", args.join(" ")))
}

fn without_git_env(mut command: Command) -> Command {
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(|k| k.starts_with("GIT_")) {
            command.env_remove(key);
        }
    }
    command
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    /// A throwaway repository, removed on drop, run without the user's git
    /// configuration or the caller's `GIT_` variables.
    struct Repo(PathBuf);

    impl Repo {
        fn new() -> Self {
            let path =
                std::env::temp_dir().join(format!("rinsai-selfplay-rev-{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("creatable");
            let repo = Self(path);
            repo.git(&["init", "--quiet"]);
            repo
        }

        fn git(&self, args: &[&str]) -> String {
            let output = without_git_env(Command::new("git"))
                .arg("-C")
                .arg(&self.0)
                .args(["-c", "user.name=t", "-c", "user.email=t@t"])
                .args(args)
                .env("GIT_CONFIG_GLOBAL", self.0.join("no-such-config"))
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .output()
                .expect("git runs");
            assert!(output.status.success(), "git {args:?}: {output:?}");
            String::from_utf8(output.stdout)
                .expect("UTF-8")
                .trim()
                .to_owned()
        }

        fn write(&self, path: &str, text: &str) {
            let path = self.0.join(path);
            fs::create_dir_all(path.parent().expect("a parent")).expect("creatable");
            fs::write(path, text).expect("writable");
        }

        fn commit(&self, path: &str) -> String {
            self.git(&["add", path]);
            self.git(&["commit", "--quiet", "-m", path]);
            self.git(&["rev-parse", "HEAD"])
        }
    }

    impl Drop for Repo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A manifest, a document or another crate, staged or committed, leaves
    /// the rev where it was, as does an untracked dotfile. A source file —
    /// modified, staged or untracked — is refused until it is committed,
    /// which moves the rev. Asked from the generator's directory, as the build
    /// script asks.
    ///
    /// Sabotage, each red here: `rev-list` without the pathspecs, at the
    /// commits outside the sources; `--untracked-files=no`, at the untracked
    /// source; the dotfile exclusion dropped, at the check after the
    /// `.DS_Store`; `Cargo.lock` dropped from [`SOURCES`], at its modification.
    #[test]
    fn only_a_commit_to_the_sources_moves_the_rev() {
        let repo = Repo::new();
        for path in ["Cargo.toml", "Cargo.lock", "README.md"] {
            repo.write(path, "");
        }
        for krate in ["rinsai-selfplay", "rinsai-search", "xtask"] {
            repo.write(&format!("crates/{krate}/src/lib.rs"), "");
        }
        let mut last = repo.commit(".");
        let dir = repo.0.join("crates/rinsai-selfplay");
        let rev = || source_rev(&dir);
        assert_eq!(rev(), Ok(last.clone()));

        repo.write("data/selfplay/gen0/manifest-000000-000001.txt", "");
        repo.git(&["add", "data"]);
        assert_eq!(rev(), Ok(last.clone()), "a staged manifest");
        repo.commit("data");
        for path in ["README.md", "crates/xtask/src/lib.rs"] {
            repo.write(path, "changed");
            repo.commit(path);
        }
        repo.write("crates/rinsai-search/.DS_Store", "");
        assert_eq!(rev(), Ok(last.clone()), "a manifest, a document, xtask");

        repo.write("crates/rinsai-search/src/new.rs", "");
        assert!(rev().is_err(), "an untracked source");
        fs::remove_file(repo.0.join("crates/rinsai-search/src/new.rs")).expect("removable");
        for path in [
            "Cargo.toml",
            "Cargo.lock",
            "crates/rinsai-search/src/lib.rs",
        ] {
            repo.write(path, "changed");
            assert!(rev().is_err(), "a modified {path}");
            repo.git(&["add", path]);
            assert!(rev().is_err(), "a staged {path}");
            let next = repo.commit(path);
            assert_ne!(next, last);
            last = next;
            assert_eq!(rev(), Ok(last.clone()), "a committed {path}");
        }
    }

    /// Every workspace crate a source crate links, outside its
    /// dev-dependencies, is a source too, so a new dependency cannot fall out
    /// of the rev unnoticed.
    ///
    /// Sabotage: dropping `crates/rinsai-nnue` from [`SOURCES`] turned this
    /// red.
    #[test]
    fn the_sources_hold_every_crate_the_generator_links() {
        let top = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for source in SOURCES.iter().filter_map(|s| s.strip_prefix("crates/")) {
            let manifest = top.join("crates").join(source).join("Cargo.toml");
            let text = fs::read_to_string(&manifest).expect("a source crate's manifest");
            let mut linked = false;
            for line in text.lines().map(str::trim) {
                if let Some(section) = line.strip_prefix('[') {
                    linked = section.contains("dependencies") && !section.contains("dev-");
                    continue;
                }
                let name = line.split(['.', ' ', '=']).next().unwrap_or_default();
                if linked && name.starts_with("rinsai") {
                    assert!(
                        SOURCES.contains(&format!("crates/{name}").as_str()),
                        "{source} links {name}, which is not among the sources"
                    );
                }
            }
        }
    }
}
