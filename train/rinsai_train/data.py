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
    """uint8 (n,): 0 for Black, 1 for White."""
    score: torch.Tensor
    """int16 (n,): the stored score, from the side to move."""
    result: torch.Tensor
    """uint8 (n,): the game's result for the side to move, 0 loss, 1 draw,
    2 win."""

    def __len__(self) -> int:
        return len(self.score)


class Shards:
    """The records of the shards at `paths` that `filter` keeps, read in
    place. Refuses a shard holding a record `decode` refuses, naming it."""

    def __init__(self, paths: Sequence[str | os.PathLike], filter: Filter):
        self._shards = [read_shard(path) for path in paths]
        self._starts = np.cumsum([0] + [len(shard) for shard in self._shards])
        kept = [np.zeros(0, dtype=np.int64)]
        for path, shard, first in zip(paths, self._shards, self._starts[:-1], strict=True):
            for start in range(0, len(shard), CHUNK):
                try:
                    records = decode(shard[start : start + CHUNK])
                except ValueError as error:
                    raise ValueError(f"{path}, from record {start}: {error}") from None
                kept.append(first + start + np.flatnonzero(filter.keep(records)))
        self._kept = np.concatenate(kept)

    def __len__(self) -> int:
        return len(self._kept)

    def batches(self, seed: int, epoch: int, size: int) -> Iterator[Batch]:
        """One epoch: every kept record once, across all the shards in an
        order drawn from `seed` and `epoch` alone, `size` at a time, the last
        batch holding what is left."""
        if size < 1:
            raise ValueError(f"a batch of {size}")
        order = self._kept[np.random.default_rng([seed, epoch]).permutation(len(self._kept))]
        for start in range(0, len(order), size):
            yield self._batch(order[start : start + size])

    def _batch(self, indices: np.ndarray) -> Batch:
        shard = np.searchsorted(self._starts, indices, side="right") - 1
        raw = np.empty((len(indices), RECORD_BYTES), dtype=np.uint8)
        for s in np.unique(shard):
            here = shard == s
            raw[here] = self._shards[s][indices[here] - self._starts[s]]
        records = decode(raw)
        return Batch(
            black=torch.from_numpy(halfkp(records, 0)),
            white=torch.from_numpy(halfkp(records, 1)),
            side_to_move=torch.from_numpy(records.side_to_move),
            score=torch.from_numpy(records.score),
            result=torch.from_numpy(records.result),
        )
