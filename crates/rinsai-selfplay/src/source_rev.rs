//! Which commit the generator's sources are, for the build script to hand to
//! `generate` as its default `--rev`: the newest commit touching any path
//! that compiles into the binary. Commits touching nothing else — a dataset's
//! manifest, a document — leave it where it was.

use std::path::Path;
use std::process::Command;

/// Everything that compiles into the generator, from the repository's top.
pub(crate) const SOURCES: [&str; 3] = ["crates", "Cargo.toml", "Cargo.lock"];

/// The commit whose [`SOURCES`] the checkout around `dir` holds. Refused
/// while a tracked source differs from it, staged or not.
pub(crate) fn source_rev(dir: &Path) -> Result<String, String> {
    let sources: Vec<String> = SOURCES.iter().map(|p| format!(":(top){p}")).collect();
    let status = [
        "--no-optional-locks",
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
    ];
    if !git(dir, &status, &sources)?.is_empty() {
        return Err("the sources it was built from were modified".to_owned());
    }
    let rev = git(dir, &["rev-list", "-1", "HEAD", "--"], &sources)?;
    if rev.is_empty() {
        return Err("no commit holds its sources".to_owned());
    }
    Ok(rev)
}

/// `git -C dir args paths`'s standard output, trimmed.
pub(crate) fn git(dir: &Path, args: &[&str], paths: &[String]) -> Result<String, String> {
    let output = Command::new("git")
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    /// A throwaway repository, removed on drop, run without the user's git
    /// configuration.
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
            let output = Command::new("git")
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

    /// A manifest or a document, staged or committed, leaves the rev where it
    /// was; a modified source is refused, staged or not, until it is
    /// committed. Asked from a crate's directory, as the build script asks.
    #[test]
    fn only_a_commit_to_the_sources_moves_the_rev() {
        let repo = Repo::new();
        repo.write("Cargo.toml", "[workspace]\n");
        repo.write("Cargo.lock", "");
        repo.write("crates/a/src/lib.rs", "");
        repo.write("README.md", "");
        let first = repo.commit(".");
        let crate_dir = repo.0.join("crates/a");
        let rev = || source_rev(&crate_dir);
        assert_eq!(rev(), Ok(first.clone()));

        repo.write("data/selfplay/gen0/manifest-000000-000001.txt", "");
        repo.git(&["add", "data"]);
        assert_eq!(rev(), Ok(first.clone()), "a staged manifest");
        repo.commit("data");
        repo.write("README.md", "docs");
        repo.commit("README.md");
        assert_eq!(
            rev(),
            Ok(first.clone()),
            "a committed manifest and document"
        );

        repo.write("crates/a/src/lib.rs", "pub fn f() {}");
        assert!(rev().is_err(), "a modified source");
        repo.git(&["add", "crates"]);
        assert!(rev().is_err(), "a staged source");
        let second = repo.commit("crates");
        assert_ne!(second, first);
        assert_eq!(rev(), Ok(second));
    }
}
