"""The shards of a dataset, read off the manifests `rinsai-selfplay` writes
beside them."""

import hashlib
from collections.abc import Iterable
from pathlib import Path

MAGIC = "rinsai-selfplay manifest"


def sha256(path: Path) -> str:
    """The SHA-256 of the file at `path`, as `sha256sum` prints it."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def shards(manifests: Iterable[Path]) -> list[Path]:
    """The shards `manifests` list, each beside its manifest, in their order.
    Refuses a manifest with a shard line missing, a shard that is not the file
    listed, and one listed twice, naming it."""
    listed = {}
    for manifest in manifests:
        lines = manifest.read_text(errors="replace").splitlines()
        if lines[:2] != [MAGIC, "format 1"]:
            raise ValueError(f"{manifest}: not a manifest of format 1")
        total = 0
        for line in lines:
            match line.split(" "):
                case ["shard", index, "records", records, "sha256", digest]:
                    shard = manifest.parent / f"shard-{int(index):06d}.bin"
                    if digest in listed:
                        raise ValueError(f"{shard}: listed twice, first as {listed[digest]}")
                    if sha256(shard) != digest:
                        raise ValueError(f"{shard}: not the shard {manifest} lists")
                    listed[digest] = shard
                    total += int(records)
        if lines[-1] != f"records {total}":
            raise ValueError(f"{manifest}: its last line is not its shards' total")
    return list(listed.values())
