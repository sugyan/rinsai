import os
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from rinsai_train.records import (
    KING,
    RECORD_BYTES,
    SET,
    STREAM_BITS,
    Records,
    decode,
    read_shard,
)
from tests.support import cargo_run, dump, positions, stored_score, usi_move

STARTPOS = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
MATSURI = "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1"
PAWN, GOLD, BISHOP, ROOK, WHITE = 1, 5, 6, 7, 16

# `record.rs`'s golden records.
# fmt: off
STARTPOS_RECORD = bytes([
    0x25, 0x00, 0x3d, 0x1e, 0xa4, 0xe8, 0xf1, 0xa2, 0x45, 0x8b, 0x16, 0x2d, 0x7a, 0xbc,
    0xa8, 0x8c, 0x41, 0x4c, 0x1b, 0xc3, 0x19, 0x34, 0x06, 0x52, 0x63, 0x28, 0x38, 0x06,
    0x54, 0x63, 0x28, 0x34, 0x06, 0x32, 0x6f, 0x0c, 0x66, 0xc8, 0x18, 0x04,
])
MATSURI_RECORD = bytes([
    0x85, 0xff, 0x54, 0x0a, 0x61, 0xe5, 0x56, 0xb8, 0x06, 0x00, 0xd0, 0x60, 0x01, 0x32,
    0xb9, 0xc4, 0x31, 0x88, 0x59, 0x43, 0x24, 0x88, 0x84, 0x62, 0x13, 0x89, 0xc1, 0xce,
    0x18, 0xc2, 0x90, 0x31, 0x1c, 0xf1, 0x17, 0x00, 0x00, 0x00, 0x00, 0x00,
])
# fmt: on


def one(record: bytes) -> np.ndarray:
    return np.frombuffer(record, dtype=np.uint8).reshape(1, RECORD_BYTES)


def flip(record: bytes, *bits: int) -> bytes:
    """`record` with each of its stream's `bits` flipped."""
    out = bytearray(record)
    for k in bits:
        out[4 + k // 8] ^= 1 << (k % 8)
    return bytes(out)


def piece_bit(i: int) -> int:
    """The first bit of the `i`-th piece's code."""
    return 5 + 81 + 5 * i


def with_score(record: bytes, score: int) -> bytes:
    return score.to_bytes(2, "little", signed=True) + record[2:]


def with_move(record: bytes, code: int) -> bytes:
    return record[:2] + code.to_bytes(2, "little") + record[4:]


def expected_from_dump(lines: list[list[str]]) -> dict[str, np.ndarray]:
    boards, hands, sides = positions([line[0] for line in lines])
    return {
        "board": boards,
        "hands": hands,
        "side_to_move": sides,
        "score": np.array([stored_score(line[1]) for line in lines]),
        "result": np.array([["loss", "draw", "win"].index(line[3]) for line in lines]),
        "in_check": np.array([line[4] == "check" for line in lines]),
        "capture": np.array([line[5] == "capture" for line in lines]),
    }


def assert_reads_as_dump(records: Records, lines: list[list[str]]) -> None:
    assert len(records) == len(lines)
    for field, expected in expected_from_dump(lines).items():
        np.testing.assert_array_equal(getattr(records, field), expected, err_msg=field)
    assert [usi_move(int(code)) for code in records.move] == [line[2] for line in lines]


def test_a_generated_shard_reads_as_dump_reads_it(small_records, small_dump):
    """Every field of every record of real generator output, against the
    engine's own decoder.

    ⚠️ The fixture is what makes this able to fail, so what it holds is
    asserted: both sides to move, checks, captures, drops, promotions,
    promoted pieces, both hands holding pieces at once, all three results,
    and mate scores of both signs.

    Sabotage: swapping the check and capture bits turned this red; so did
    stacking the hands White first."""
    records = small_records
    assert_reads_as_dump(records, small_dump)

    assert set(np.unique(records.side_to_move)) == {0, 1}
    assert records.in_check.any() and records.capture.any()
    assert ((records.move & 0x7F) > 81).any(), "no drop"
    assert (records.move >> 14 & 1).any(), "no promotion"
    assert ((records.board & 15) > 8).any(), "no promoted piece on the board"
    both = (records.hands[:, 0].sum(axis=1) > 0) & (records.hands[:, 1].sum(axis=1) > 0)
    assert both.any(), "no position with both hands holding pieces"
    assert set(np.unique(records.result)) == {0, 1, 2}
    mates = records.score[np.abs(records.score.astype(np.int32)) > 30000]
    assert (mates > 0).any() and (mates < 0).any(), "no mate of each sign"


def test_the_golden_records_decode_to_their_fields():
    """`record.rs`'s golden bytes, read field by field.

    Sabotage: reading piece codes most significant bit first turned this red;
    so did stacking the hands White first."""
    boards, hands, sides = positions([STARTPOS, MATSURI])
    startpos = decode(one(STARTPOS_RECORD))
    np.testing.assert_array_equal(startpos.board[0], boards[0])
    np.testing.assert_array_equal(startpos.hands[0], hands[0])
    assert (startpos.side_to_move[0], startpos.score[0], startpos.result[0]) == (sides[0], 37, 2)
    assert usi_move(int(startpos.move[0])) == "7g7f"
    assert not startpos.in_check[0] and not startpos.capture[0]

    matsuri = decode(one(MATSURI_RECORD))
    np.testing.assert_array_equal(matsuri.board[0], boards[1])
    np.testing.assert_array_equal(matsuri.hands[0], hands[1])
    assert (matsuri.side_to_move[0], matsuri.score[0], matsuri.result[0]) == (sides[1], -123, 0)
    assert usi_move(int(matsuri.move[0])) == "N*3b"


def test_each_score_bands_edges_read_as_dump_reads_them(tmp_path: Path):
    """Each score band's edges and both 連続王手 scores.

    Sabotage: refusing ±31999 turned this red."""
    scores = [0, 29999, -29999, 30000, -30000, 30001, -30001, 31999, -31999]
    shard = tmp_path / "bands.bin"
    shard.write_bytes(b"".join(with_score(STARTPOS_RECORD, v) for v in scores))
    records = decode(read_shard(shard))
    np.testing.assert_array_equal(records.score, scores)
    assert_reads_as_dump(records, dump(shard))


def piece_codes(record: bytes) -> np.ndarray:
    """The codes of `record`'s pieces, read from its bytes."""
    bits = np.unpackbits(np.frombuffer(record, dtype=np.uint8)[4:], bitorder="little")
    on_board = int(bits[5 : piece_bit(0)].sum())
    return np.array(
        [bits[piece_bit(i) : piece_bit(i) + 5] @ (1 << np.arange(5)) for i in range(on_board)]
    )


def recode(record: bytes, which: Callable[[int], bool], new: Callable[[int], int]) -> bytes:
    """`record` with each piece whose code `which` picks given the code `new`
    makes of it."""
    for i, code in enumerate(piece_codes(record).tolist()):
        if which(code):
            change = code ^ new(code)
            record = flip(record, *(piece_bit(i) + b for b in range(5) if change >> b & 1))
    return record


def as_rooks(record: bytes, which: Callable[[int], bool]) -> bytes:
    """`record` with each piece whose code `which` picks made a rook of its
    colour."""
    return recode(record, which, lambda code: ROOK | code & WHITE)


def every_piece_a_rook() -> bytes:
    """`record.rs`'s `a_surplus_is_refused_before_any_owner_bit_is_read` record."""
    record = as_rooks(STARTPOS_RECORD, lambda code: code & 15 != KING)
    codes = piece_codes(record)
    assert not (codes & 15 == PAWN).any(), "a pawn is left"
    assert piece_bit(len(codes)) + SET[0] > STREAM_BITS, "the pawns' owner bits fit in the stream"
    return record


# Each kind code's hand kind, pawn 1 to rook 7, or 0.
UNPROMOTED = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 6, 7, 0])


def gold_owner_bits_swapped() -> bytes:
    """The matsuri record, whose hands hold one gold each, with its gold owner
    bits `0 1` swapped to `1 0`."""
    codes = piece_codes(MATSURI_RECORD)
    in_hand = SET - np.bincount(UNPROMOTED[codes & 15], minlength=8)[1:]
    gold = piece_bit(len(codes)) + int(in_hand[:4].sum())
    return flip(MATSURI_RECORD, gold, gold + 1)


def kings_alone(record: bytes) -> bytes:
    """`record`, asserting that only its kings fail the census."""
    codes = piece_codes(record)
    kings = [int((codes == KING | colour << 4).sum()) for colour in (0, 1)]
    assert kings != [1, 1], "one king of each colour"
    counts = np.bincount(UNPROMOTED[codes & 15], minlength=8)[1:]
    assert (counts <= SET).all(), "a kind past its count"
    return record


def both(base: bytes, first: bytes, second: bytes) -> bytes:
    """`base` with the changes `first` and `second` each make to it, which
    share no byte."""
    a, b, c = (np.frombuffer(r, dtype=np.uint8) for r in (base, first, second))
    assert not ((b != a) & (c != a)).any(), "the two change a byte in common"
    return (a ^ b ^ c).tobytes()


def is_black_king(code: int) -> bool:
    return code == KING


def as_white(code: int) -> int:
    return code | WHITE


TO_7F = 60 << 7
RESULT_3 = flip(STARTPOS_RECORD, 1)
KIND_0 = flip(STARTPOS_RECORD, piece_bit(0) + 1)
TWO_WHITE_KINGS = kings_alone(recode(STARTPOS_RECORD, is_black_king, as_white))
FORTY_ONE = flip(STARTPOS_RECORD, 5 + 3)
OWNER_ORDER = gold_owner_bits_swapped()
TAIL = flip(STARTPOS_RECORD, 287)
MATSURI_TAIL = flip(MATSURI_RECORD, 287)
NO_BAND = with_score(STARTPOS_RECORD, 32000)
NO_SQUARE = with_move(STARTPOS_RECORD, 61)
REFUSED = [
    ("result code 3", RESULT_3),
    ("piece code", KIND_0),
    ("piece code", flip(STARTPOS_RECORD, piece_bit(0), piece_bit(0) + 2, piece_bit(0) + 3)),
    ("census", flip(STARTPOS_RECORD, piece_bit(0), piece_bit(0) + 1, piece_bit(0) + 2)),
    ("census", flip(STARTPOS_RECORD, piece_bit(0) + 1, piece_bit(0) + 3)),
    ("census", every_piece_a_rook()),
    # Rooks over their count behind gold owner bits out of order.
    ("census", as_rooks(OWNER_ORDER, lambda code: code == BISHOP | WHITE)),
    ("census", kings_alone(recode(MATSURI_RECORD, is_black_king, lambda _: GOLD))),
    ("census", TWO_WHITE_KINGS),
    ("pieces on the board", FORTY_ONE),
    ("owner bits", OWNER_ORDER),
    ("non-zero bits", TAIL),
    ("non-zero bits", MATSURI_TAIL),
    ("score", NO_BAND),
    *[("score", with_score(STARTPOS_RECORD, v)) for v in (-32000, 32767, -32768)],
    ("move code", NO_SQUARE),
    *[
        ("move code", with_move(STARTPOS_RECORD, code))
        for code in (61 | TO_7F | 1 << 15, 82 | TO_7F | 1 << 14, 61 | 82 << 7, TO_7F, 89 | TO_7F)
    ],
    # Two of the records above at once.
    ("result code 3", both(STARTPOS_RECORD, RESULT_3, FORTY_ONE)),
    ("piece code", both(STARTPOS_RECORD, KIND_0, TWO_WHITE_KINGS)),
    ("owner bits", both(MATSURI_RECORD, OWNER_ORDER, MATSURI_TAIL)),
    ("non-zero bits", both(STARTPOS_RECORD, TAIL, NO_BAND)),
    ("score", both(STARTPOS_RECORD, NO_BAND, NO_SQUARE)),
]


@pytest.mark.parametrize(("reason", "record"), REFUSED, ids=[reason for reason, _ in REFUSED])
def test_a_record_rust_refuses_is_refused(reason: str, record: bytes, tmp_path: Path):
    """Corrupt records, each refused for the same reason here and by `dump`,
    behind a valid record so the refusal names the second; a record with two
    faults, for the one `record.rs` checks first.

    Sabotage: dropping the owner-order check turned its two owner-bits cases
    red; taking the score's absolute value in int16, its -32768 case; dropping
    the more-than-40 check, its pieces-on-the-board case; checking each kind's
    count in `record.rs`'s `decode` just before reading that kind's owner
    bits, its two rook cases; refusing only a second king, its king made a
    gold; counting kings without their colours, its recoloured king. Swapping
    any two adjacent checks here turned red a case that both refuse; so did
    checking the score first in `record.rs`, or the move before the score."""
    with pytest.raises(ValueError, match=f"record 1: .*{reason}"):
        decode(np.vstack([one(STARTPOS_RECORD), one(record)]))
    shard = tmp_path / "refused.bin"
    shard.write_bytes(STARTPOS_RECORD + record)
    done = cargo_run("rinsai-selfplay", ["dump", str(shard)], check=False)
    assert done.returncode == 1, done.stderr
    assert re.search(f"record 1: .*{reason}", done.stderr), done.stderr


def test_a_shard_of_no_whole_number_of_records_is_refused(tmp_path: Path):
    """A shard cut mid-record is refused here and by `dump`; an empty one is no
    records.

    Sabotage: dropping the whole-number check turned this red; so did
    memory-mapping the empty shard."""
    shard = tmp_path / "short.bin"
    shard.write_bytes(STARTPOS_RECORD + b"\0")
    with pytest.raises(ValueError, match="whole number"):
        read_shard(shard)
    assert cargo_run("rinsai-selfplay", ["dump", str(shard)], check=False).returncode == 1
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert len(decode(read_shard(empty))) == 0


def test_a_shard_that_is_not_a_regular_file_is_refused(tmp_path: Path):
    """Catches a pipe, whose size reads as zero, taken for an empty shard.

    Sabotage: dropping the regular-file check turned this red."""
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        read_shard(fifo)


def test_a_read_shard_holds_no_file_descriptor(small_shard: Path):
    """Catches a read shard holding its file open, which fails a run on more
    shards than the process may open files: the process holds as many
    descriptors after reading the shard eight times, keeping each, as
    before.

    ⚠️ An empty shard is not mapped at all, so the shard is asserted to hold
    records.

    Sabotage: mapping the shard with `np.memmap` turned this red; so did
    leaving `mmap`'s `trackfd` on."""
    before = len(os.listdir("/dev/fd"))
    shards = [read_shard(small_shard) for _ in range(8)]
    assert len(os.listdir("/dev/fd")) == before
    assert all(len(shard) for shard in shards)


def test_records_of_another_type_are_refused():
    """Catches a wider array converted, wrapping a value past 255 into a byte.

    Sabotage: converting to uint8 in `decode` again turned this red."""
    wide = one(STARTPOS_RECORD).astype(np.int64)
    wide[0, 10] += 256
    with pytest.raises(TypeError, match="uint8"):
        decode(wide)
