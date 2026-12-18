"""Record format 1, decoded in bulk.

The format's only specification is the module doc of `rinsai-selfplay`'s
`record.rs`; this module reads what it writes and refuses what its `decode`
refuses.
"""

import mmap
import os
import stat
from dataclasses import dataclass

import numpy as np

RECORD_BYTES = 40
STREAM_BITS = 8 * (RECORD_BYTES - 4)
MAX_ON_BOARD = 40

# The format's kind codes; a piece's code is its kind's OR'd with `colour << 4`.
KING = 8

# A full set of each hand kind, pawn to rook.
SET = np.array([18, 4, 4, 4, 4, 2, 2])

# Each kind code's hand kind, pawn 0 to rook 6, or -1 for a king and for the
# two codes no kind has.
_HAND_KIND = np.array([-1, 0, 1, 2, 3, 4, 5, 6, -1, 0, 1, 2, 3, 5, 6, -1])

MATE = 32000
# The largest |score| that is centipawns.
EVALUATION_MAX = 29999

_OCCUPANCY = 5
_PIECES = _OCCUPANCY + 81

_REASONS = [
    None,
    "result code 3",
    "more than 40 pieces on the board",
    "a piece code no kind has",
    "census: not one king per colour and one full set",
    "owner bits not in canonical order",
    "non-zero bits after the stream",
    "score in no band",
    "malformed move code",
]


@dataclass
class Records:
    """Decoded records, one row per record."""

    score: np.ndarray
    """int16: the stored score, from the side to move."""
    move: np.ndarray
    """uint16: the move code."""
    side_to_move: np.ndarray
    """uint8: 0 for Black, 1 for White."""
    result: np.ndarray
    """uint8: the game's result for the side to move, 0 loss, 1 draw, 2 win."""
    in_check: np.ndarray
    capture: np.ndarray
    board: np.ndarray
    """uint8 (n, 81): 0 for an empty square, else its piece's code. Square
    code `c` is at column `c - 1`."""
    hands: np.ndarray
    """uint8 (n, 2, 7): Black's hand, then White's, pawn to rook."""

    def __len__(self) -> int:
        return len(self.score)


def read_shard(path: str | os.PathLike) -> np.ndarray:
    """The records of the shard at `path`, a regular file, as uint8
    (n, RECORD_BYTES), mapped without holding a file descriptor."""
    status = os.stat(path)
    if not stat.S_ISREG(status.st_mode):
        raise ValueError(f"{path}: not a regular file")
    size = status.st_size
    if size % RECORD_BYTES:
        raise ValueError(f"{path}: {size} bytes is not a whole number of records")
    if size == 0:
        return np.zeros((0, RECORD_BYTES), dtype=np.uint8)
    with open(path, "rb") as file:
        mapped = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_READ, trackfd=False)
    return np.frombuffer(mapped, dtype=np.uint8).reshape(-1, RECORD_BYTES)


def decode(raw: np.ndarray) -> Records:
    """Decodes uint8 (n, RECORD_BYTES) records; refuses another type rather
    than converting it.

    Raises `ValueError` naming the first record the format refuses, short of
    an illegal move or a wrong flag, which need a position to check.
    """
    raw = np.asarray(raw)
    if raw.dtype != np.uint8:
        raise TypeError(f"records are uint8, not {raw.dtype}")
    if raw.ndim != 2 or raw.shape[1] != RECORD_BYTES:
        raise ValueError(f"records are (n, {RECORD_BYTES}), not {raw.shape}")
    n = len(raw)
    rows = np.arange(n)
    score = np.ascontiguousarray(raw[:, 0:2]).view("<i2").reshape(n)
    move = np.ascontiguousarray(raw[:, 2:4]).view("<u2").reshape(n)
    bits = np.unpackbits(raw[:, 4:], axis=1, bitorder="little")

    result = bits[:, 1] | bits[:, 2] << 1
    occupied = bits[:, _OCCUPANCY:_PIECES].astype(bool)
    on_board = occupied.sum(axis=1)
    too_many = on_board > MAX_ON_BOARD

    # The j-th occupied square in ascending code holds the j-th 5-bit code.
    slots = bits[:, _PIECES : _PIECES + 5 * MAX_ON_BOARD].reshape(n, MAX_ON_BOARD, 5)
    slot_codes = (slots << np.arange(5, dtype=np.uint8)).sum(axis=2, dtype=np.uint8)
    nth = np.cumsum(occupied, axis=1) - occupied
    r, c = np.nonzero(occupied & ~too_many[:, None])
    board = np.zeros((n, 81), dtype=np.uint8)
    board[r, c] = slot_codes[r, nth[r, c]]

    kind = board & 15
    bad_kind = (occupied & ((kind == 0) | (kind == 15))).any(axis=1)
    hand_kind = _HAND_KIND[kind]
    hand_kind[~occupied] = -1
    counts = np.stack([(hand_kind == k).sum(axis=1) for k in range(7)], axis=1)
    kings = np.stack(
        [((kind == KING) & (board >> 4 == colour)).sum(axis=1) for colour in (0, 1)],
        axis=1,
    )
    missing = SET - counts
    census = (kings != 1).any(axis=1) | (missing < 0).any(axis=1)

    # Owner bits follow the pieces: per kind, Black's zeros then White's ones.
    missing = np.maximum(missing, 0)
    starts = _PIECES + 5 * on_board[:, None] + np.cumsum(missing, axis=1) - missing
    ends = starts + missing
    prefix = np.zeros((n, STREAM_BITS + 1), dtype=np.uint16)
    np.cumsum(bits, axis=1, out=prefix[:, 1:])

    def ones(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        start = np.minimum(start, STREAM_BITS)
        end = np.minimum(end, STREAM_BITS)
        return prefix[rows[:, None], end] - prefix[rows[:, None], start]

    white = ones(starts, ends)
    black = missing - white
    owner_order = (ones(starts, starts + black) != 0).any(axis=1)
    tail = ones(ends[:, -1:], np.full((n, 1), STREAM_BITS))[:, 0] != 0

    bad_score = np.abs(score.astype(np.int32)) >= MATE
    origin = move & 0x7F
    to = move >> 7 & 0x7F
    promote = (move >> 14 & 1).astype(bool)
    well_formed = (
        (move >> 15 == 0)
        & (to >= 1)
        & (to <= 81)
        & (((origin >= 1) & (origin <= 81)) | ((origin >= 82) & (origin <= 88) & ~promote))
    )

    # The first reason `decode` in record.rs would stop at.
    reason = np.zeros(n, dtype=np.uint8)
    checks = [
        result == 3,
        too_many,
        bad_kind,
        census,
        owner_order,
        tail,
        bad_score,
        ~well_formed,
    ]
    for code in range(len(checks), 0, -1):
        reason[checks[code - 1]] = code
    if reason.any():
        first = int(np.flatnonzero(reason)[0])
        raise ValueError(f"record {first}: {_REASONS[reason[first]]}")

    return Records(
        score=score.copy(),
        move=move.copy(),
        side_to_move=bits[:, 0].copy(),
        result=result,
        in_check=bits[:, 3].astype(bool),
        capture=bits[:, 4].astype(bool),
        board=board,
        hands=np.stack([black, white], axis=1).astype(np.uint8),
    )
