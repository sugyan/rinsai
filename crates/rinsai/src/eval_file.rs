//! Reading a network file, for both front ends.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;

use rinsai_nnue::{MAX_FILE_BYTES, Network, load_network};

/// The network in the file at `path`. A file the loader refuses is
/// [`io::ErrorKind::InvalidData`], with the loader's reason.
///
/// ⚠️ What is not a regular file is refused before it is opened: opening a
/// FIFO waits for a writer.
pub(crate) fn load(path: &Path) -> io::Result<Network> {
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    check_length(metadata.len())?;
    let capacity = usize::try_from(metadata.len()).unwrap_or(MAX_FILE_BYTES);
    let bytes = read_at_most(File::open(path)?, MAX_FILE_BYTES as u64, capacity)?;
    load_network(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Refuses a length past [`MAX_FILE_BYTES`].
fn check_length(len: u64) -> io::Result<()> {
    if len > MAX_FILE_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::FileTooLarge,
            format!("{len} bytes, longer than any network"),
        ));
    }
    Ok(())
}

/// What `reader` holds, cut one byte past `limit` so that a reader longer than
/// the limit still reads as too long, into a buffer of `capacity`.
fn read_at_most(reader: impl Read, limit: u64, capacity: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(capacity);
    reader.take(limit + 1).read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// A file under the temporary directory, removed when this drops.
    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    /// A directory is refused for what it is, not for what reading it does.
    ///
    /// Sabotage: skip the regular-file check and this fails on `IsADirectory`.
    #[test]
    fn a_directory_is_refused_as_not_a_regular_file() {
        let e = load(Path::new(env!("CARGO_MANIFEST_DIR"))).expect_err("a directory is no network");
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
    }

    /// A device is refused without being read: this one never runs out.
    ///
    /// Sabotage: skip the regular-file check and this fails on `InvalidData`.
    #[cfg(unix)]
    #[test]
    fn a_device_is_refused_as_not_a_regular_file() {
        let e = load(Path::new("/dev/zero")).expect_err("a device is no network");
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
    }

    /// A file longer than any network is refused for its length. Sparse, so
    /// the test writes none of it.
    ///
    /// Sabotage: skip the length check and this fails on `InvalidData`.
    #[test]
    fn a_file_longer_than_any_network_is_refused_for_its_length() {
        let scratch = Scratch(
            std::env::temp_dir().join(format!("rinsai-eval-file-{}.nnue", std::process::id())),
        );
        File::create(&scratch.0)
            .and_then(|file| file.set_len(MAX_FILE_BYTES as u64 + 1))
            .expect("the temporary directory takes a sparse file");
        let e = load(&scratch.0).expect_err("a file that long is no network");
        assert_eq!(e.kind(), io::ErrorKind::FileTooLarge, "{e}");
    }

    /// The longest network's length passes, and one a byte longer is refused.
    ///
    /// Sabotage: refuse the longest network's length too and the first
    /// assertion fails.
    #[test]
    fn the_length_check_passes_the_longest_network_and_refuses_one_byte_more() {
        let longest = MAX_FILE_BYTES as u64;
        assert!(check_length(longest).is_ok());
        let e = check_length(longest + 1).expect_err("longer than any network");
        assert_eq!(e.kind(), io::ErrorKind::FileTooLarge, "{e}");
    }

    /// The read stops one byte past its limit.
    ///
    /// Sabotage: cut at `limit` instead, or not at all, and this fails.
    #[test]
    fn a_read_stops_one_byte_past_its_limit() {
        let bytes = read_at_most(io::repeat(0).take(100), 16, 0).expect("a repeat never fails");
        assert_eq!(bytes.len(), 17);
    }
}
