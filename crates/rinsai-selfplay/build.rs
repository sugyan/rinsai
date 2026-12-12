//! Hands `generate` the commit this binary is built from, as its default
//! `--rev`, through `RINSAI_SELFPLAY_REV` — or, empty, with the reason in
//! `RINSAI_SELFPLAY_NO_REV`.

#![allow(
    clippy::print_stdout,
    reason = "cargo reads a build script's directives from its stdout"
)]

use std::path::{Path, PathBuf};

#[path = "src/source_rev.rs"]
mod source_rev;

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    // ⚠️ A rev only with its watches: without them cargo reruns this for this
    // crate's own files alone, and a binary rebuilt after a commit elsewhere
    // would keep the old rev.
    let built = watched(&dir).and_then(|paths| {
        for path in paths {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        source_rev::source_rev(&dir)
    });
    let (rev, why) = match built {
        Ok(rev) => (rev, String::new()),
        Err(why) => (String::new(), why.replace(['\r', '\n'], " ")),
    };
    println!("cargo:rustc-env=RINSAI_SELFPLAY_REV={rev}");
    println!("cargo:rustc-env=RINSAI_SELFPLAY_NO_REV={why}");
}

/// What the rev depends on: the commit checked out, the index, the refs in
/// either storage format, and the sources themselves.
fn watched(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let args = [
        "rev-parse",
        "--absolute-git-dir",
        "--git-common-dir",
        "--show-toplevel",
    ];
    let out = source_rev::git(dir, &args, &[])?;
    let lines: Vec<&str> = out.lines().collect();
    let [git_dir, common, top] = lines[..] else {
        return Err(format!("git rev-parse printed {out:?}"));
    };
    if !Path::new(git_dir).is_absolute() {
        return Err(format!("git rev-parse printed {out:?}"));
    }
    let (git_dir, common, top) = (PathBuf::from(git_dir), dir.join(common), PathBuf::from(top));
    let mut paths = vec![
        git_dir.join("HEAD"),
        git_dir.join("index"),
        git_dir.join("reftable"),
        common.join("refs"),
        common.join("packed-refs"),
        common.join("reftable"),
    ];
    paths.extend(source_rev::SOURCES.iter().map(|p| top.join(p)));
    paths.retain(|p| p.exists());
    Ok(paths)
}
