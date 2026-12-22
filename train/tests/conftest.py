from pathlib import Path

import pytest

from rinsai_train.records import Records, decode, read_shard
from tests.support import cargo_run, dump, evaluate, random_network


@pytest.fixture(scope="session")
def small_shard(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The shard `rinsai-selfplay`'s `small-dataset` example writes."""
    out = tmp_path_factory.mktemp("small-dataset")
    cargo_run("rinsai-selfplay", ["--out", str(out)], example="small-dataset")
    shard = out / "shard-000000.bin"
    assert shard.stat().st_size > 0, "the small-dataset shard holds no records"
    return shard


@pytest.fixture(scope="session")
def small_manifest(small_shard: Path) -> Path:
    """The manifest the example writes beside the small shard."""
    (manifest,) = small_shard.parent.glob("manifest-*.txt")
    return manifest


@pytest.fixture(scope="session")
def small_dump(small_shard: Path) -> list[list[str]]:
    return dump(small_shard)


@pytest.fixture(scope="session")
def small_records(small_shard: Path) -> Records:
    return decode(read_shard(small_shard))


SHAPES = {"distinct widths": (40, 24, 16), "256x2-32-32": (256, 32, 32)}
assert len(set(SHAPES["distinct widths"])) == 3


@pytest.fixture(scope="session", params=list(SHAPES))
def evaluated(request, tmp_path_factory, small_dump):
    """A random network of each shape, written by `rinsai_train.network` and
    read by `rinsai-nnue`'s `evaluate` example on every position of the small
    shard: the network, then the example's centipawns and inputs per view."""
    network = random_network(1, *SHAPES[request.param])
    path = tmp_path_factory.mktemp("network") / "random.nnue"
    path.write_bytes(network.to_bytes())
    return network, *evaluate(path, [line[0] for line in small_dump])
