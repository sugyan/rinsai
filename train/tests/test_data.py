import re
import tracemalloc
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from rinsai_train import data
from rinsai_train.data import Filter, Shards
from rinsai_train.features import halfkp
from rinsai_train.records import MATE, Records, read_shard

EVERY = Filter(in_check=False, capture=False, max_score=MATE)


@pytest.fixture
def parts(small_shard: Path, tmp_path: Path) -> list[Path]:
    """The small shard in two files, each record's score rewritten to its
    position in the small shard, so that a row names the record it came
    from."""
    raw = read_shard(small_shard).copy()
    raw[:, 0:2] = np.arange(len(raw), dtype="<i2")[:, None].view(np.uint8)
    paths = [tmp_path / "first.bin", tmp_path / "second.bin"]
    for path, part in zip(paths, np.array_split(raw, len(paths)), strict=True):
        path.write_bytes(part.tobytes())
    return paths


def order(shards: Shards, seed: int, epoch: int, size: int) -> np.ndarray:
    """The records an epoch reads, in its order, by their place in the small
    shard."""
    return np.concatenate([b.score.numpy() for b in shards.batches(seed, epoch, size)])


def rows(records: Records, index: np.ndarray) -> Records:
    """The records at `index`, every field."""
    return Records(**{field.name: getattr(records, field.name)[index] for field in fields(Records)})


def test_each_filter_skips_exactly_the_records_it_names(small_records):
    """Catches a filter skipping a record it does not name, or keeping one it
    does: each alone keeps exactly the records without its property, the
    score's limit itself kept on both sides of zero, and the default skips
    all three, keeping ±29 999 and skipping ±30 000.

    ⚠️ A property the small shard's records all have or all lack could not
    tell, so each is asserted to split them, and the default's each to skip
    a record the other two keep.

    Sabotage: keeping the score's sign turned this red; so did skipping the
    limit itself, ignoring either flag, inverting the in-check one, and a
    default that keeps positions in check, captures, or every score past the
    evaluations, or whose limit is a unit off either way."""
    score = small_records.score.astype(np.int32)
    limit = int(np.sort(np.abs(score))[len(score) // 2])
    assert (score == limit).any() and (score == -limit).any()
    assert (score > limit).any() and (score < -limit).any()
    past = np.abs(score) >= 30_000
    named = {"in_check": small_records.in_check, "capture": small_records.capture}
    cases = [
        (Filter(in_check=True, capture=False, max_score=MATE), ~named["in_check"]),
        (Filter(in_check=False, capture=True, max_score=MATE), ~named["capture"]),
        (Filter(in_check=False, capture=False, max_score=limit), np.abs(score) <= limit),
        (Filter(), ~named["in_check"] & ~named["capture"] & ~past),
    ]
    for filter, kept in cases:
        assert kept.any() and not kept.all()
        np.testing.assert_array_equal(filter.keep(small_records), kept)
    properties = [named["in_check"], named["capture"], past]
    for alone in properties:
        others = np.logical_or.reduce([p for p in properties if p is not alone])
        assert (alone & ~others).any()

    quiet = np.flatnonzero(~named["in_check"] & ~named["capture"])[:4]
    edge = np.array([29_999, -29_999, 30_000, -30_000], dtype=np.int16)
    np.testing.assert_array_equal(
        Filter().keep(replace(rows(small_records, quiet), score=edge)), [True, True, False, False]
    )


def test_an_epoch_reads_each_kept_record_once_as_it_is(small_records, parts, monkeypatch):
    """Catches `Shards` dropping, repeating or filtering otherwise a record,
    or building a row from more than one: over one epoch of two shards, the
    rows are the records the filter keeps, each once, every field of a row
    its record's, and every batch but the last is full.

    ⚠️ A shard read in one chunk would hide an error in where a chunk starts,
    so the chunks are made smaller than a shard, as is asserted. A filter
    that skips nothing would hide one ignored, and a last batch as full as
    the rest one dropped, so the shard is asserted to hold positions in check
    and the records kept not to fill the last batch.

    Sabotage: numbering the kept records without their chunk's start turned
    this red; so did leaving out their shard's start, ignoring the filter,
    leaving each full chunk's last record out, dropping the last batch,
    taking a batch of 0, reading every row from the first shard, finding a
    row's shard from the left, filling White's view with Black's or the side
    to move with the result, and taking the scores or the results a row
    late."""
    monkeypatch.setattr(data, "CHUNK", 100)
    assert all(len(read_shard(path)) > data.CHUNK for path in parts)
    shards = Shards(parts, Filter(in_check=True, capture=False, max_score=MATE))
    kept = np.flatnonzero(~small_records.in_check)
    assert small_records.in_check.any() and len(kept) % 50 != 0
    assert len(shards) == len(kept)
    views = [np.sort(halfkp(small_records, view), axis=1) for view in (0, 1)]
    batches = list(shards.batches(seed=1, epoch=0, size=50))
    assert all(len(batch) == 50 for batch in batches[:-1]) and 0 < len(batches[-1]) <= 50
    for batch in batches:
        index = batch.score.numpy().astype(np.int64)
        np.testing.assert_array_equal(np.sort(batch.black.numpy(), axis=1), views[0][index])
        np.testing.assert_array_equal(np.sort(batch.white.numpy(), axis=1), views[1][index])
        np.testing.assert_array_equal(batch.side_to_move.numpy(), small_records.side_to_move[index])
        np.testing.assert_array_equal(batch.result.numpy(), small_records.result[index])
    read = np.concatenate([batch.score.numpy() for batch in batches])
    np.testing.assert_array_equal(np.sort(read), kept)
    with pytest.raises(ValueError, match="a batch of 0"):
        next(shards.batches(seed=1, epoch=0, size=0))


def test_an_epochs_order_is_drawn_from_its_seed_and_epoch(parts):
    """Catches an order that the same seed and epoch do not repeat, that one
    of them does not move, or that the batch size moves: the same pair reads
    in the same order from a fresh `Shards`, at another batch size too, and
    another epoch or another seed in another. `agreement` relies on the
    batch size not moving it.

    Sabotage: drawing the order from the seed alone turned this red; so did
    drawing it from numpy's global generator, or from the batch size too,
    and not shuffling."""
    first = order(Shards(parts, EVERY), 1, 0, 64)
    np.testing.assert_array_equal(order(Shards(parts, EVERY), 1, 0, 64), first)
    np.testing.assert_array_equal(order(Shards(parts, EVERY), 1, 0, 50), first)
    assert not np.array_equal(order(Shards(parts, EVERY), 1, 1, 64), first)
    assert not np.array_equal(order(Shards(parts, EVERY), 2, 0, 64), first)


def test_a_batch_draws_from_across_every_shard(parts):
    """Catches a shuffle that keeps a shard's records together or in their
    order: the first batch of an epoch holds records of both shards, and of
    each, records more than half of it apart.

    Sabotage: shuffling within each shard and joining them turned this red;
    so did shuffling whole batches, interleaving the shards in their order,
    and not shuffling."""
    index = next(Shards(parts, EVERY).batches(seed=1, epoch=0, size=32)).score.numpy()
    lengths = [len(read_shard(path)) for path in parts]
    for start, length in ((0, lengths[0]), (lengths[0], lengths[1])):
        picked = index[(index >= start) & (index < start + length)]
        assert len(picked) > 1 and picked.max() - picked.min() > length // 2


def test_shards_refuse_a_record_decode_refuses_naming_its_shard(parts):
    """Catches `Shards` taking a shard whose last record `decode` refuses, or
    refusing one without naming it: a score past the mates in the second
    shard's last record is refused, for that shard.

    Sabotage: skipping a chunk that fails to decode turned this red; so did
    refusing without the path."""
    raw = read_shard(parts[1]).copy()
    raw[-1, 0:2] = np.array([MATE], dtype="<i2").view(np.uint8)
    parts[1].write_bytes(raw.tobytes())
    with pytest.raises(ValueError, match=f"^{re.escape(str(parts[1]))}, .*score in no band"):
        Shards(parts, EVERY)


def test_an_epoch_holds_one_more_index_of_four_bytes_a_record(small_shard, tmp_path):
    """Catches `Shards` keeping eight-byte indices where four hold every one,
    or an epoch holding more than one copy of them: starting an epoch and
    reading its first batch holds less than six bytes more a kept record.

    ⚠️ A copy shows only beside a batch it dwarfs, so the small shard is
    repeated past 200 000 records and the batch is one record.

    Sabotage: numbering the records in int64 at every count turned this red;
    so did drawing the order as a `permutation` and indexing by it."""
    raw = read_shard(small_shard)
    path = tmp_path / "repeated.bin"
    path.write_bytes(np.tile(raw, (200_000 // len(raw) + 1, 1)).tobytes())
    shards = Shards([path], EVERY)
    assert len(shards) > 200_000
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        held, _ = tracemalloc.get_traced_memory()
        next(shards.batches(seed=1, epoch=0, size=1))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if started:
            tracemalloc.stop()
    assert peak - held < 6 * len(shards)


def test_indices_are_four_bytes_wherever_four_hold_them():
    """Catches `Shards` numbering records in four bytes past where they hold
    every index, which would wrap silently: up to 2³² records are uint32, and
    one more is int64.

    Sabotage: uint32 at every count turned this red; so did switching to
    int64 a record early, and a record late."""
    assert data._index_type(2**32) is np.uint32
    assert data._index_type(2**32 + 1) is np.int64
