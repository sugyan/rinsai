"""Trains a network on shards and writes it as the engine reads it.

    uv run python -m rinsai_train.train --shards SHARD... --out DIR ...

writes into DIR `model.pt`, the float model's state, on the CPU whatever
device trained it; `network.nnue`, the network file; and `log.jsonl`, one JSON
object a line: the run's settings, shards and filter and how many records the
filter keeps, each epoch's mean loss, then the network's SHA-256 and how far
its evaluations lie from the float model's.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from rinsai_train.data import Filter, Shards
from rinsai_train.model import SUM_SCALE, Model, quantize
from rinsai_train.network import MAX_HIDDEN, MAX_L1, Network, forward
from rinsai_train.records import EVALUATION_MAX

OUTPUTS = ("model.pt", "network.nnue", "log.jsonl")
# The most positions the log compares the network's evaluations with the
# model's on.
AGREEMENT_POSITIONS = 4096
# The largest learning rate whose first Adam step, `lr / (1 - 0.9)` at the
# default β1, float32 holds; past it torch fails the step.
LR_MAX = float(np.finfo(np.float32).max) * (1 - 0.9)


@dataclass(frozen=True)
class Config:
    """A run's settings, besides its data."""

    l1: int
    l2: int
    l3: int
    batch: int
    epochs: int
    lr: float
    seed: int
    scale: int
    lam: float
    device: str


def target(score: torch.Tensor, result: torch.Tensor, scale: int, lam: float) -> torch.Tensor:
    """The probability training moves the model's toward: `lam` of the
    score's, read at `scale` centipawns per unit of logit, and the rest the
    result's, 0 for a loss, 1/2 for a draw and 1 for a win."""
    return lam * torch.sigmoid(score.float() / scale) + (1 - lam) * result.float() / 2


def train(config: Config, shards: Shards, log: Callable[[dict], None]) -> Model:
    """A model trained on `shards`, logging each epoch's mean loss."""
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    model = Model(config.l1, config.l2, config.l3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    for epoch in range(config.epochs):
        total = 0.0
        for batch in shards.batches(config.seed, epoch, config.batch):
            logit = model(
                batch.black.to(device), batch.white.to(device), batch.side_to_move.to(device)
            )
            wanted = target(
                batch.score.to(device), batch.result.to(device), config.scale, config.lam
            )
            loss = functional.binary_cross_entropy_with_logits(logit, wanted)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.clip_()
            total += loss.item() * len(batch)
        log({"epoch": epoch, "loss": total / len(shards)})
    return model


def agreement(model: Model, network: Network, shards: Shards, config: Config) -> dict:
    """How far `network`'s centipawns lie from the model's, on the first
    positions the run's first epoch reads."""
    batch = next(shards.batches(config.seed, 0, AGREEMENT_POSITIONS))
    device = next(model.parameters()).device
    with torch.no_grad():
        logit = model(batch.black.to(device), batch.white.to(device), batch.side_to_move.to(device))
    passed = forward(network, batch.black.numpy(), batch.white.numpy(), batch.side_to_move.numpy())
    error = np.abs(logit.cpu().double().numpy() * config.scale - passed.centipawns)
    return {"positions": len(batch), "mean_cp": float(error.mean()), "max_cp": float(error.max())}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m rinsai_train.train",
        description="Trains a network on shards and writes it as the engine reads it.",
    )
    parser.add_argument("--shards", type=Path, nargs="+", required=True, metavar="SHARD")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    parser.add_argument("--l1", type=int, default=256, help="each view's width")
    parser.add_argument("--l2", type=int, default=32)
    parser.add_argument("--l3", type=int, default=32)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scale", type=int, required=True, help="centipawns per unit of the output's logit"
    )
    parser.add_argument(
        "--lambda", dest="lam", type=float, required=True, help="the score's share of the target"
    )
    parser.add_argument("--device", default="cpu", help="the torch device to train on")
    parser.add_argument("--keep-in-check", action="store_true")
    parser.add_argument("--keep-captures", action="store_true")
    parser.add_argument("--max-score", type=int, default=EVALUATION_MAX)
    args = parser.parse_args(argv)
    for name, most in (("l1", MAX_L1), ("l2", MAX_HIDDEN), ("l3", MAX_HIDDEN)):
        if not 1 <= getattr(args, name) <= most:
            parser.error(f"--{name} must be 1 to {most}")
    for name in ("batch", "epochs"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    if not 0 < args.lr <= LR_MAX:
        parser.error(f"--lr must be positive and at most {LR_MAX!r}")
    if not 0 <= args.seed < 2**64:
        parser.error(f"--seed must be 0 to {2**64 - 1}")
    # Up to `SUM_SCALE` the output's sum bound keeps it within the scaled
    # bound, which `to_bytes` would otherwise find only after training.
    if not 1 <= args.scale <= SUM_SCALE:
        parser.error(f"--scale must be 1 to {SUM_SCALE}")
    if not 0 <= args.lam <= 1:
        parser.error("--lambda must be 0 to 1")
    try:
        torch.zeros(1, device=args.device).item()
    except (RuntimeError, AssertionError, ImportError) as error:
        reason = str(error).partition("\n")[0]
        parser.error(f"--device {args.device}: {reason}")
    held = [name for name in OUTPUTS if (args.out / name).exists()]
    if held:
        parser.error(f"{args.out} already holds {', '.join(held)}")

    config = Config(
        l1=args.l1,
        l2=args.l2,
        l3=args.l3,
        batch=args.batch,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        scale=args.scale,
        lam=args.lam,
        device=args.device,
    )
    keep = Filter(
        in_check=not args.keep_in_check,
        capture=not args.keep_captures,
        max_score=args.max_score,
    )
    try:
        shards = Shards(args.shards, keep)
    except (OSError, ValueError) as error:
        sys.exit(f"train: {error}")
    if not len(shards):
        sys.exit("train: the filter keeps no record")

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        (args.out / "log.jsonl").touch(exist_ok=False)
    except FileExistsError:
        parser.error(f"another run started into {args.out}")
    with open(args.out / "log.jsonl", "w") as file:

        def log(entry: dict) -> None:
            file.write(json.dumps(entry) + "\n")
            file.flush()

        log(
            {
                "config": asdict(config),
                "shards": [str(path) for path in args.shards],
                "filter": asdict(keep),
                "records": len(shards),
            }
        )
        model = train(config, shards, log)
        state = {name: value.cpu() for name, value in model.state_dict().items()}
        torch.save(state, args.out / "model.pt")
        network = quantize(model, config.scale)
        written = network.to_bytes()
        (args.out / "network.nnue").write_bytes(written)
        log(
            {
                "network": "network.nnue",
                "sha256": hashlib.sha256(written).hexdigest(),
                "agreement": agreement(model, network, shards, config),
            }
        )


if __name__ == "__main__":
    main()
