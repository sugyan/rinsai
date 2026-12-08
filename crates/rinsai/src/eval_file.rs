//! Reading a network file, for both front ends.

use std::io;
use std::path::Path;

use rinsai_nnue::{Network, load_network};

/// The network in the file at `path`. A file the loader refuses is
/// [`io::ErrorKind::InvalidData`], with the loader's reason.
pub(crate) fn load(path: &Path) -> io::Result<Network> {
    let bytes = std::fs::read(path)?;
    load_network(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
