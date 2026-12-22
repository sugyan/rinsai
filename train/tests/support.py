"""What the tests share: the repository's Rust tools, and readers of the lines
they print."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

LETTERS = "PLNSGBRK"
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


def write_dataset(directory: Path, shards: list[np.ndarray], seed: int = 1) -> Path:
    """Writes `shards`, each records as `read_shard` gives them, into
    `directory` with a manifest that lists them as `seed`'s, and returns the
    manifest."""
    lines = ["rinsai-selfplay manifest", "format 1", f"seed {seed:#018x}"]
    for index, raw in enumerate(shards):
        written = raw.tobytes()
        (directory / f"shard-{index:06d}.bin").write_bytes(written)
        digest = hashlib.sha256(written).hexdigest()
        lines.append(f"shard {index} records {len(raw)} sha256 {digest}")
    lines.append(f"records {sum(map(len, shards))}")
    manifest = directory / "manifest.txt"
    manifest.write_text("".join(f"{line}\n" for line in lines))
    return manifest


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


def positions(sfens: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`rinsai-selfplay`'s `position-codes` example: each SFEN's board of piece
    codes, hands and side to move, laid out as `rinsai_train.records` lays
    them."""
    out = cargo_run(
        "rinsai-selfplay",
        [],
        example="position-codes",
        stdin="".join(f"{sfen}\n" for sfen in sfens),
    ).stdout
    rows = [line.split("\t") for line in out.splitlines()]
    assert len(rows) == len(sfens)

    def field(k: int) -> np.ndarray:
        return np.array([[int(c) for c in row[k].split(",")] for row in rows], dtype=np.uint8)

    sides = np.array([int(row[0]) for row in rows], dtype=np.uint8)
    return field(1).reshape(len(rows), 81), field(2).reshape(len(rows), 2, 7), sides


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


def spread_model(seed: int, l1: int, l2: int, l3: int):
    """A float model that the integer network reaches exactly: `quantize`
    rounds none of its values, each hidden weight is -1, 0 or 1, and each
    hidden bias is a whole number of activation steps, so every hidden sum is
    too."""
    import torch

    from rinsai_train.model import SUM_SCALE, WEIGHT_SCALE, Model
    from rinsai_train.network import ACTIVATION_MAX

    generator = torch.Generator().manual_seed(seed)

    def uniform(shape, low: float, high: float) -> torch.Tensor:
        return torch.rand(shape, generator=generator, dtype=torch.float64) * (high - low) + low

    def on(values: torch.Tensor, steps: int) -> torch.Tensor:
        return torch.round(values * steps) / steps

    model = Model(l1, l2, l3).double()
    with torch.no_grad():
        model.ft_bias.copy_(on(uniform(l1, 0.2, 0.8), ACTIVATION_MAX))
        noise = torch.randn(model.ft.weight.shape, generator=generator, dtype=torch.float64)
        model.ft.weight.copy_(on(noise * 0.05, ACTIVATION_MAX))
        for layer in (model.h1, model.h2):
            layer.weight.zero_()
            for row in layer.weight:
                picked = torch.randperm(layer.in_features, generator=generator)[:2]
                row[picked] = torch.randint(0, 2, (2,), generator=generator).double() * 2 - 1
            centre = 0.5 * layer.weight.sum(dim=1)
            layer.bias.copy_(on(uniform(layer.out_features, 0.3, 0.7) - centre, ACTIVATION_MAX))
        model.out.weight.copy_(on(uniform(model.out.weight.shape, -1.9, 1.9), WEIGHT_SCALE))
        model.out.bias.copy_(on(-0.5 * model.out.weight.sum(dim=1), SUM_SCALE))
    return model
