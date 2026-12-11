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
    // ⚠️ Without these, cargo reruns this only when this crate's own files
    // change, and a binary rebuilt after a commit elsewhere keeps the old rev.
    for path in watched(&dir) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let (rev, why) = match source_rev::source_rev(&dir) {
        Ok(rev) => (rev, String::new()),
        Err(why) => (String::new(), why.replace(['\r', '\n'], " ")),
    };
    println!("cargo:rustc-env=RINSAI_SELFPLAY_REV={rev}");
    println!("cargo:rustc-env=RINSAI_SELFPLAY_NO_REV={why}");
}

/// What the rev depends on: the commit checked out, the index, and the
/// sources themselves. Empty outside a checkout.
fn watched(dir: &Path) -> Vec<PathBuf> {
    let args = [
        "rev-parse",
        "--path-format=absolute",
        "--git-dir",
        "--git-common-dir",
        "--show-toplevel",
    ];
    let Ok(out) = source_rev::git(dir, &args, &[]) else {
        return Vec::new();
    };
    let lines: Vec<PathBuf> = out.lines().map(PathBuf::from).collect();
    let Ok([git_dir, common, top]) = <[PathBuf; 3]>::try_from(lines) else {
        return Vec::new();
    };
    let mut paths = vec![
        git_dir.join("HEAD"),
        git_dir.join("index"),
        common.join("refs"),
        common.join("packed-refs"),
    ];
    paths.extend(source_rev::SOURCES.iter().map(|p| top.join(p)));
    paths.retain(|p| p.exists());
    paths
}
