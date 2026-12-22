"""The shards of a dataset, read off the manifests `rinsai-selfplay` writes
beside them."""

import hashlib
import stat
from collections.abc import Iterable
from pathlib import Path

MAGIC = "rinsai-selfplay manifest"


def sha256(path: Path) -> str:
    """The SHA-256 of the regular file at `path`, as `sha256sum` prints it."""
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"{path}: not a regular file")
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def shards(manifests: Iterable[Path]) -> tuple[list[Path], list[str]]:
    """The shards `manifests` list, each beside its manifest, in their order,
    and the SHA-256 of each manifest as it was read. Refuses a manifest with a
    shard line missing, a shard that is not the file listed, and one listed
    twice or played from the seed and index of another, naming it."""
    listed, played, digests = {}, {}, []
    for manifest in manifests:
        raw = manifest.read_bytes()
        digests.append(hashlib.sha256(raw).hexdigest())
        lines = raw.decode(errors="replace").splitlines()
        if lines[:2] != [MAGIC, "format 1"]:
            raise ValueError(f"{manifest}: not a manifest of format 1")
        seed, total = None, 0
        for line in lines:
            match line.split(" "):
                case ["seed", value]:
                    seed = value
                case ["shard", index, "records", records, "sha256", digest]:
                    shard = manifest.parent / f"shard-{int(index):06d}.bin"
                    if digest in listed:
                        raise ValueError(f"{shard}: listed twice, first as {listed[digest]}")
                    if (seed, index) in played:
                        first = played[seed, index]
                        raise ValueError(f"{shard}: played from the seed and index of {first}")
                    if sha256(shard) != digest:
                        raise ValueError(f"{shard}: not the shard {manifest} lists")
                    listed[digest] = played[seed, index] = shard
                    total += int(records)
        if lines[-1] != f"records {total}":
            raise ValueError(f"{manifest}: its last line is not its shards' total")
    return list(listed.values()), digests
