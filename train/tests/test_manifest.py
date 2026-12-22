import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from rinsai_train.manifest import shards
from rinsai_train.records import read_shard
from tests.support import write_dataset


@pytest.fixture
def copied(small_manifest: Path, tmp_path: Path) -> Path:
    """The manifest of a copy of the small dataset."""
    return Path(shutil.copytree(small_manifest.parent, tmp_path / "copy")) / small_manifest.name


def test_the_shards_are_those_beside_their_manifest(small_manifest, small_shard, copied):
    """Catches a shard looked for elsewhere than beside its manifest, or under
    another name than the generator gives it: the generator's own manifest
    lists the shard it wrote, and a copy of the two lists the copy.

    Sabotage: looking in the working directory turned this red."""
    assert shards([small_manifest])[0] == [small_shard]
    assert shards([copied])[0] == [copied.parent / small_shard.name]


def test_several_manifests_give_their_shards_in_the_order_given(small_shard, tmp_path):
    """Catches other shards than the first of the first manifest given being
    held out, or one refused for its seed or its index alone: the manifests'
    shards come in the order given, every one.

    Sabotage: sorting the manifests by path turned this red; so did sorting
    the shards, and refusing one for another's index alone or seed alone."""
    datasets = [tmp_path / "b", tmp_path / "a"]
    records = iter(np.array_split(read_shard(small_shard), 4))
    manifests = []
    for seed, directory in enumerate(datasets):
        directory.mkdir()
        manifests.append(write_dataset(directory, [next(records), next(records)], seed))
    assert shards(manifests)[0] == [
        directory / f"shard-{index:06d}.bin" for directory in datasets for index in range(2)
    ]


def test_a_shard_other_than_the_one_listed_is_refused(copied, small_shard):
    """Catches a shard its manifest does not vouch for taken all the same, or
    waited for: one without its last record, one with a bit changed, one
    missing and one that is not a regular file are each refused, by name.

    Sabotage: not comparing the digest turned this red; so did comparing the
    length in its place, and opening whatever is there."""
    shard = copied.parent / small_shard.name
    whole = shard.read_bytes()
    changed = bytes([whole[0] ^ 1]) + whole[1:]
    for other in (whole[:-40], changed):
        shard.write_bytes(other)
        with pytest.raises(ValueError, match=f"^{re.escape(str(shard))}: not the shard"):
            shards([copied])
    shard.unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(str(shard))):
        shards([copied])
    shard.symlink_to(os.devnull)
    with pytest.raises(ValueError, match=f"^{re.escape(str(shard))}: not a regular file"):
        shards([copied])


def test_a_shard_listed_twice_is_refused(small_manifest, small_shard, copied):
    """Catches training on a shard twice, its manifest given twice or a copy of
    the dataset beside it.

    Sabotage: taking a shard however often it is listed turned this red."""
    for again in (small_manifest, copied):
        twice = f"{again.parent / small_shard.name}: listed twice, first as {small_shard}"
        with pytest.raises(ValueError, match=f"^{re.escape(twice)}$"):
            shards([small_manifest, again])


def test_a_shard_played_from_the_seed_and_index_of_another_is_refused(small_shard, tmp_path):
    """Catches one seed's datasets by two builds taken together, whose games
    are largely the same: no two shards have the same bytes, so what is held
    out would be trained on as well.

    Sabotage: taking such a shard turned this red."""
    records = read_shard(small_shard)
    manifests, written = [], []
    for directory, kept in ((tmp_path / "one", records), (tmp_path / "other", records[1:])):
        directory.mkdir()
        manifests.append(write_dataset(directory, [kept]))
        written.append(directory / "shard-000000.bin")
    again = f"{written[1]}: played from the seed and index of {written[0]}"
    with pytest.raises(ValueError, match=f"^{re.escape(again)}$"):
        shards(manifests)


def test_a_file_that_is_not_a_whole_manifest_is_refused(small_manifest, small_shard, copied):
    """Catches a file taken for a manifest that is not one, a shard being the
    likeliest, is of a format this reader does not know, or has lost a line,
    whose shard would go missing unnoticed. Each is refused by name.

    Sabotage: not reading the header turned this red; so did not reading the
    format, not reading the last line, asking of it only that it is there, and
    reading nothing but UTF-8."""
    text = small_manifest.read_text()
    shard, total = text.index("shard 0"), text.rindex("records")
    unequal = "its last line is not its shards' total"
    for other, reason in (
        ("", "not a manifest"),
        (text.partition("\n")[2], "not a manifest"),
        (text.replace("format 1", "format 2"), "not a manifest of format 1"),
        (text[:total], unequal),
        (text[:shard], unequal),
        (text[:shard] + text[total:], unequal),
    ):
        copied.write_text(other)
        with pytest.raises(ValueError, match=f"^{re.escape(str(copied))}: {reason}"):
            shards([copied])
    with pytest.raises(ValueError, match=f"^{re.escape(str(small_shard))}: not a manifest"):
        shards([small_shard])
