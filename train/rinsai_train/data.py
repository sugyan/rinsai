"""Training positions: shards read in place, filtered, shuffled across shards
and cut into batches of the model's inputs."""

import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from rinsai_train.features import halfkp
from rinsai_train.records import EVALUATION_MAX, RECORD_BYTES, Records, decode, read_shard

# Records decoded at once while a shard is checked and filtered.
CHUNK = 1 << 16


def _index_type(records: int) -> type:
    """What `Shards` numbers `records` records in: uint32 where it holds every
    index, int64 past that.

    ⚠️ Not uint64, which numpy promotes to float64 against the int64 shard
    starts a batch subtracts."""
    return np.uint32 if records <= 2**32 else np.int64


@dataclass(frozen=True)
class Filter:
    """The records training skips."""

    in_check: bool = True
    """Skips a position whose side to move is in check."""
    capture: bool = True
    """Skips a position whose best move captures."""
    max_score: int = EVALUATION_MAX
    """Skips a position whose score is past this, either way."""

    def keep(self, records: Records) -> np.ndarray:
        """bool (n,): the records this filter keeps."""
        keep = np.abs(records.score.astype(np.int32)) <= self.max_score
        if self.in_check:
            keep &= ~records.in_check
        if self.capture:
            keep &= ~records.capture
        return keep


@dataclass
class Batch:
    """Positions as the model takes them, with their labels."""

    black: torch.Tensor
    """int32 (n, MAX_ACTIVE): the active inputs in Black's view."""
    white: torch.Tensor
    """int32 (n, MAX_ACTIVE): the active inputs in White's view."""
    side_to_move: torch.Tensor
    """uint8 (n,): as `Records.side_to_move`."""
    score: torch.Tensor
    """int16 (n,): as `Records.score`."""
    result: torch.Tensor
    """uint8 (n,): as `Records.result`."""

    def __len__(self) -> int:
        return len(self.score)


class Shards:
    """The records of the shards at `paths` that `filter` keeps, read in
    place. Refuses a shard holding a record `decode` refuses, naming it."""

    def __init__(self, paths: Sequence[str | os.PathLike], filter: Filter):
        self._shards = [read_shard(path) for path in paths]
        self._starts = np.cumsum([0] + [len(shard) for shard in self._shards])
        index = _index_type(int(self._starts[-1]))
        kept = [np.zeros(0, dtype=index)]
        for path, shard, first in zip(paths, self._shards, self._starts[:-1], strict=True):
            for start in range(0, len(shard), CHUNK):
                try:
                    records = decode(shard[start : start + CHUNK])
                except ValueError as error:
                    raise ValueError(f"{path}, from record {start}: {error}") from None
                found = first + start + np.flatnonzero(filter.keep(records))
                kept.append(found.astype(index))
        self._kept = np.concatenate(kept)

    def __len__(self) -> int:
        return len(self._kept)

    def batches(self, seed: int, epoch: int, size: int) -> Iterator[Batch]:
        """One epoch: every kept record once, across all the shards in an
        order drawn from `seed` and `epoch` alone, `size` at a time, the last
        batch holding what is left."""
        if size < 1:
            raise ValueError(f"a batch of {size}")
        order = self._kept.copy()
        np.random.default_rng([seed, epoch]).shuffle(order)
        for start in range(0, len(order), size):
            yield self._batch(order[start : start + size])

    def _batch(self, indices: np.ndarray) -> Batch:
        shard = np.searchsorted(self._starts, indices, side="right") - 1
        rows = np.argsort(shard, kind="stable")
        raw = np.empty((len(indices), RECORD_BYTES), dtype=np.uint8)
        for group in np.split(rows, np.flatnonzero(np.diff(shard[rows])) + 1):
            s = shard[group[0]]
            raw[group] = self._shards[s][indices[group] - self._starts[s]]
        records = decode(raw)
        return Batch(
            black=torch.from_numpy(halfkp(records, 0)),
            white=torch.from_numpy(halfkp(records, 1)),
            side_to_move=torch.from_numpy(records.side_to_move),
            score=torch.from_numpy(records.score),
            result=torch.from_numpy(records.result),
        )
