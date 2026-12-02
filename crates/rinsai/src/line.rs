//! One protocol line at a time, with a bound on how much a peer can make the
//! engine buffer.

use std::io::{self, BufRead, ErrorKind};

/// The longest line, newline excluded, that a protocol reader accepts.
///
/// ⚠️ Set too small, it refuses a legitimate line: the longest a peer really
/// sends is a USI `position … moves …` for a long game, a few kilobytes. The
/// bound exists so that a peer which never sends a newline cannot grow the
/// buffer until the process dies.
pub(crate) const MAX_LINE_BYTES: usize = 64 * 1024;

/// What one call to [`read_line`] found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LineRead {
    /// End of input, with nothing pending.
    Eof,
    /// One line without its `\n` or `\r\n`. A last line with no newline before
    /// end of input is one too.
    Line {
        text: String,
        /// Bytes that are not UTF-8 were replaced. Not exotic: a Japanese
        /// Windows GUI speaks CP932.
        lossy: bool,
    },
    /// More than `max` bytes arrived before a newline. ⚠️ Only those bytes are
    /// consumed, so the next call returns the rest of the same line — as more
    /// `TooLong`, or as a `Line` that is really its tail. A caller that goes on
    /// reading has to discard that tail itself.
    TooLong,
}

/// Reads the next line from `input`, buffering at most `max` bytes of it in
/// `buf`, which is scratch space the caller keeps across calls.
pub(crate) fn read_line<R: BufRead>(
    input: &mut R,
    buf: &mut Vec<u8>,
    max: usize,
) -> io::Result<LineRead> {
    buf.clear();
    loop {
        let available = match input.fill_buf() {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            return Ok(if buf.is_empty() {
                LineRead::Eof
            } else {
                finish(buf)
            });
        }
        let newline = available.iter().position(|&b| b == b'\n');
        let wanted = newline.map_or(available.len(), |i| i + 1);
        // The newline itself does not count against the bound.
        let room = max + 1 - buf.len();
        if wanted > room || (newline.is_none() && wanted == room) {
            let take = wanted.min(room);
            input.consume(take);
            return Ok(LineRead::TooLong);
        }
        buf.extend_from_slice(&available[..wanted]);
        input.consume(wanted);
        if newline.is_some() {
            return Ok(finish(buf));
        }
    }
}

fn finish(buf: &[u8]) -> LineRead {
    let mut end = buf.len();
    if buf[..end].ends_with(b"\n") {
        end -= 1;
    }
    if buf[..end].ends_with(b"\r") {
        end -= 1;
    }
    let text = String::from_utf8_lossy(&buf[..end]);
    LineRead::Line {
        lossy: matches!(text, std::borrow::Cow::Owned(_)),
        text: text.into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor};

    use super::*;

    fn lines(input: &[u8], max: usize, chunk: usize) -> Vec<LineRead> {
        // A tiny `BufReader` capacity makes `fill_buf` hand out a few bytes at
        // a time, so the bound is crossed in the middle of a refill as well as
        // at its edge.
        let mut reader = BufReader::with_capacity(chunk, Cursor::new(input.to_vec()));
        let mut buf = Vec::new();
        let mut out = Vec::new();
        loop {
            let read = read_line(&mut reader, &mut buf, max).unwrap();
            assert!(buf.len() <= max + 1, "buffered {} bytes", buf.len());
            if read == LineRead::Eof {
                return out;
            }
            out.push(read);
        }
    }

    fn line(text: &str) -> LineRead {
        LineRead::Line {
            text: text.to_owned(),
            lossy: false,
        }
    }

    /// A line of exactly `max` bytes is accepted and one byte more is not,
    /// however the input happens to be chunked.
    #[test]
    fn the_bound_is_exact_at_every_chunking() {
        for chunk in [1, 2, 3, 5, 64] {
            assert_eq!(lines(b"abcd\n", 4, chunk), vec![line("abcd")], "{chunk}");
            // The refusal consumes `max + 1` bytes, so what comes back next
            // is the tail of the same line: here only its newline.
            assert_eq!(
                lines(b"abcde\nok\n", 4, chunk),
                vec![LineRead::TooLong, line(""), line("ok")],
                "{chunk}"
            );
        }
    }

    /// The case the bound exists for: no newline ever arrives, and the reader
    /// still returns with a bounded buffer instead of growing it.
    #[test]
    fn a_line_that_never_ends_is_refused_in_bounded_pieces() {
        let endless = vec![b'x'; 10_000];
        let read = lines(&endless, 64, 7);
        assert!(
            read.iter()
                .all(|r| r == &LineRead::TooLong || matches!(r, LineRead::Line { .. }))
        );
        assert!(read.iter().filter(|r| **r == LineRead::TooLong).count() >= 10_000 / 65);
    }

    #[test]
    fn crlf_and_a_missing_final_newline_are_lines() {
        assert_eq!(lines(b"one\r\ntwo", 16, 4), vec![line("one"), line("two")]);
        assert_eq!(lines(b"\n\n", 16, 4), vec![line(""), line("")]);
    }

    #[test]
    fn bytes_that_are_not_utf8_are_replaced_and_reported() {
        assert_eq!(
            lines(b"a\xffb\n", 16, 4),
            vec![LineRead::Line {
                text: "a\u{fffd}b".to_owned(),
                lossy: true
            }]
        );
    }
}
