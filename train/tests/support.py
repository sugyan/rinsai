"""What the tests share: the repository's Rust tools, and readers of the lines
they print."""

import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LETTERS = "PLNSGBRK"
PROMOTED = {"P": 9, "L": 10, "N": 11, "S": 12, "B": 13, "R": 14}
FILES_RANKS = "abcdefghi"
REPETITION = 30000
MATE = 32000


def cargo_run(
    package: str,
    args: list[str],
    *,
    example: str | None = None,
    stdin: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Runs a binary or example of the workspace through cargo. A missing
    cargo raises, so a test that needs one fails rather than skips."""
    command = ["cargo", "run", "--locked", "--quiet", "--package", package]
    if example is not None:
        command += ["--example", example]
    command += ["--", *args]
    done = subprocess.run(
        command, cwd=ROOT, input=stdin, capture_output=True, text=True, check=False
    )
    if check and done.returncode != 0:
        raise AssertionError(f"{' '.join(command)} exited {done.returncode}:\n{done.stderr}")
    return done


def dump(shard: Path) -> list[list[str]]:
    """`rinsai-selfplay dump`'s lines, split into their fields."""
    out = cargo_run("rinsai-selfplay", ["dump", str(shard)]).stdout
    return [line.split("\t") for line in out.splitlines()]


def evaluate(network: Path, sfens: list[str]) -> tuple[np.ndarray, list, list]:
    """`rinsai-nnue`'s `evaluate` example: each position's centipawns, and its
    inputs in Black's view and in White's."""
    out = cargo_run(
        "rinsai-nnue",
        [str(network)],
        example="evaluate",
        stdin="".join(f"{sfen}\n" for sfen in sfens),
    ).stdout
    rows = [line.split("\t") for line in out.splitlines()]
    assert len(rows) == len(sfens)
    centipawns = np.array([int(row[0]) for row in rows], dtype=np.int64)
    views = [[[int(i) for i in row[k].split(",") if i] for row in rows] for k in (1, 2)]
    return centipawns, views[0], views[1]


def square(name: str) -> int:
    """A square's column, `5i` → 44."""
    return 9 * (int(name[0]) - 1) + FILES_RANKS.index(name[1])


def parse_sfen(sfen: str) -> tuple[np.ndarray, np.ndarray, int]:
    """An SFEN, with or without its leading `sfen`, as a board of piece codes,
    hands and the side to move, laid out as `rinsai_train.records` lays them."""
    fields = sfen.split()
    if fields[0] == "sfen":
        fields = fields[1:]
    rows, side, hands_text = fields[:3]
    board = np.zeros(81, dtype=np.uint8)
    for rank, row in enumerate(rows.split("/"), start=1):
        file = 9
        promoted = False
        for ch in row:
            if ch.isdigit():
                file -= int(ch)
            elif ch == "+":
                promoted = True
            else:
                kind = PROMOTED[ch.upper()] if promoted else LETTERS.index(ch.upper()) + 1
                board[9 * (file - 1) + rank - 1] = kind | (ch.islower() << 4)
                file -= 1
                promoted = False
    hands = np.zeros((2, 7), dtype=np.uint8)
    count = 0
    for ch in "" if hands_text == "-" else hands_text:
        if ch.isdigit():
            count = 10 * count + int(ch)
        else:
            hands[int(ch.islower()), LETTERS.index(ch.upper())] += max(count, 1)
            count = 0
    return board, hands, {"b": 0, "w": 1}[side]


def stored_score(label: str) -> int:
    """`dump`'s label as the stored score it was read from."""
    kind, value = label.split(" ")
    if kind == "cp":
        return int(value)
    if kind == "repetition":
        return REPETITION if value == "win" else -REPETITION
    plies = int(value)
    return MATE - plies if plies > 0 else -(MATE + plies)


def usi_move(code: int) -> str:
    """A move code in USI, as `dump` prints it."""
    origin, to, promote = code & 0x7F, code >> 7 & 0x7F, code >> 14 & 1

    def name(c: int) -> str:
        return f"{(c - 1) // 9 + 1}{FILES_RANKS[(c - 1) % 9]}"

    if origin > 81:
        return f"{LETTERS[origin - 82]}*{name(to)}"
    return name(origin) + name(to) + ("+" if promote else "")


def random_network(seed: int, l1: int, l2: int, l3: int):
    """A network far inside the engine's loading bounds, with activations
    spread across each clip and its output bias set against its weights at the
    middle of the clip, so outputs take both signs."""
    from rinsai_train.features import INPUT_DIM
    from rinsai_train.network import ACTIVATION_MAX, Network

    rng = np.random.default_rng(seed)

    def draw(low: int, high: int, shape, dtype) -> np.ndarray:
        return rng.integers(low, high, shape, endpoint=True).astype(dtype)

    out_weights = draw(-64, 64, l3, np.int8)
    return Network(
        scale=(100, 81),
        ft_bias=draw(16, 112, l1, np.int16),
        ft_weights=draw(-6, 6, (INPUT_DIM, l1), np.int16),
        h1_bias=draw(2048, 6144, l2, np.int32),
        h1_weights=draw(-8, 8, (l2, 2 * l1), np.int8),
        h2_bias=draw(2048, 6144, l3, np.int32),
        h2_weights=draw(-8, 8, (l3, l2), np.int8),
        out_bias=-(ACTIVATION_MAX // 2) * int(out_weights.sum(dtype=np.int64)),
        out_weights=out_weights,
    )
