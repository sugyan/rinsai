"""Trains a network on a dataset and writes it as the engine reads it.

    uv run python -m rinsai_train.train --manifests MANIFEST... --out DIR ...

trains on the shards the manifests list and writes into DIR `model.pt`, the
float model's state, on the CPU whatever device trained it; `network.nnue`, the
network file; and `log.jsonl`, one JSON object a line: the trainer's commit,
what git answers for it, torch's and numpy's versions, the run's settings, its
manifests by SHA-256, the filter and how many records it keeps; each epoch's
mean loss, and those on the records held out of the float model and of its
quantization; the epoch kept, where records were held out; then the network's
SHA-256 and how far its evaluations lie from the float model's and from its
quantization's.

⚠️ A held-out loss compares runs that share λ, the scale, the filter and the
shards held out, and no others.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from rinsai_train import manifest
from rinsai_train.data import Batch, Filter, Shards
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
    lr_final: float
    """The learning rate the last step takes, from `lr` at the first along
    half a cosine's period."""
    quantized_epochs: int
    """How many of the last epochs train on `Model.quantized_layers`."""


def target(score: torch.Tensor, result: torch.Tensor, scale: int, lam: float) -> torch.Tensor:
    """The probability training moves the model's toward: `lam` of the
    score's, read at `scale` centipawns per unit of logit, and the rest the
    result's, 0 for a loss, 1/2 for a draw and 1 for a win."""
    return lam * torch.sigmoid(score.float() / scale) + (1 - lam) * result.float() / 2


def batch_loss(model: Model, batch: Batch, config: Config, quantized: bool) -> torch.Tensor:
    """The model's mean loss on `batch`, quantized if `quantized`."""
    device = torch.device(config.device)
    views = (batch.black.to(device), batch.white.to(device), batch.side_to_move.to(device))
    logit = model(*views, quantized=quantized)
    wanted = target(batch.score.to(device), batch.result.to(device), config.scale, config.lam)
    return functional.binary_cross_entropy_with_logits(logit, wanted)


@torch.no_grad()
def mean_loss(model: Model, shards: Shards, config: Config, quantized: bool) -> float:
    """The model's mean loss on `shards`, quantized if `quantized`."""
    batches = shards.batches(config.seed, 0, config.batch)
    total = sum(batch_loss(model, b, config, quantized).item() * len(b) for b in batches)
    return total / len(shards)


def learning_rate(config: Config, step: int, steps: int) -> float:
    """The learning rate of step `step` of `steps`, counting from 0."""
    done = step / (steps - 1) if steps > 1 else 1.0
    return config.lr_final + (config.lr - config.lr_final) * (1 + math.cos(math.pi * done)) / 2


def train(
    config: Config, shards: Shards, log: Callable[[dict], None], held_out: Shards | None = None
) -> Model:
    """A model trained on `shards`, logging each epoch's mean loss, and the
    loss on `held_out` of the model the epoch ends with and of its
    quantization. With `held_out`, the model is the epoch's whose quantization
    lost least there, and the last entry logged names it."""
    torch.manual_seed(config.seed)
    model = Model(config.l1, config.l2, config.l3).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    per_epoch = math.ceil(len(shards) / config.batch)
    best = None
    for epoch in range(config.epochs):
        quantized = epoch >= config.epochs - config.quantized_epochs
        total = 0.0
        for i, batch in enumerate(shards.batches(config.seed, epoch, config.batch)):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(
                    config, epoch * per_epoch + i, config.epochs * per_epoch
                )
            loss = batch_loss(model, batch, config, quantized)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.clip_()
            total += loss.item() * len(batch)
        entry = {"epoch": epoch, "loss": total / len(shards)}
        if held_out:
            entry["held_out_loss"] = mean_loss(model, held_out, config, False)
            entry["held_out_quantized_loss"] = mean_loss(model, held_out, config, True)
            if best is None or entry["held_out_quantized_loss"] < best[0]:
                state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                best = (entry["held_out_quantized_loss"], epoch, state)
        log(entry)
    if best is not None:
        model.load_state_dict(best[2])
        log({"best_epoch": best[1]})
    return model


def agreement(
    model: Model, network: Network, shards: Shards, config: Config, quantized: bool = False
) -> dict:
    """How far `network`'s centipawns lie from the model's, quantized if
    `quantized`, on the first positions the run's first epoch reads."""
    batch = next(shards.batches(config.seed, 0, AGREEMENT_POSITIONS))
    device = next(model.parameters()).device
    views = (batch.black.to(device), batch.white.to(device), batch.side_to_move.to(device))
    with torch.no_grad():
        logit = model(*views, quantized=quantized)
    passed = forward(network, batch.black.numpy(), batch.white.numpy(), batch.side_to_move.numpy())
    error = np.abs(logit.cpu().double().numpy() * config.scale - passed.centipawns)
    return {"positions": len(batch), "mean_cp": float(error.mean()), "max_cp": float(error.max())}


def source_rev(directory: Path) -> str:
    """The newest commit touching `directory`, with a note on stderr while no
    remote-tracking branch holds it. Refused while a file in there, dotfiles
    aside, is modified, staged or untracked."""
    # Under a git hook these can name another index or repository.
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}

    def git(*args: str) -> str:
        paths = ("--", ".", ":(exclude,glob)**/.*")
        command = ["git", "--no-optional-locks", "-C", str(directory), *args, *paths]
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        if done.returncode:
            raise ValueError(done.stderr.strip())
        return done.stdout.strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("its sources have uncommitted changes")
    rev = git("rev-list", "-1", "HEAD")
    if not rev:
        raise ValueError("no commit holds its sources")
    if git("rev-list", "-1", rev, "--not", "--remotes"):
        print(f"train: the trainer's commit {rev} is on no remote branch: push it", file=sys.stderr)
    return rev


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m rinsai_train.train",
        description="Trains a network on a dataset and writes it as the engine reads it.",
    )
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        action="extend",
        required=True,
        metavar="MANIFEST",
        help="the dataset's manifests, each with the shards it lists beside it",
    )
    parser.add_argument(
        "--held-out",
        type=int,
        required=True,
        metavar="N",
        help="keep the first N shards out of training, and log each epoch's loss on them",
    )
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    parser.add_argument("--l1", type=int, default=256, help="each view's width")
    parser.add_argument("--l2", type=int, default=32)
    parser.add_argument("--l3", type=int, default=32)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True, help="the first step's learning rate")
    parser.add_argument(
        "--lr-final",
        type=float,
        metavar="LR",
        help="the last step's learning rate; --lr if not given",
    )
    parser.add_argument(
        "--quantized-epochs",
        type=int,
        default=0,
        metavar="N",
        help="train the last N epochs on the network as quantized",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scale", type=int, required=True, help="centipawns per unit of the output's logit"
    )
    parser.add_argument(
        "--lambda", dest="lam", type=float, required=True, help="the score's share of the target"
    )
    parser.add_argument("--device", default="cpu", help="the torch device to train on")
    parser.add_argument(
        "--rev", metavar="SHA", help="the commit that holds the trainer, where git does not say"
    )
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
    if args.lr_final is None:
        args.lr_final = args.lr
    elif not 0 <= args.lr_final <= args.lr:
        parser.error("--lr-final must be 0 to --lr")
    if not 0 <= args.quantized_epochs <= args.epochs:
        parser.error("--quantized-epochs must be 0 to --epochs")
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
    try:
        rev_by_git = source_rev(Path(__file__).parent)
    except (OSError, ValueError) as error:
        if args.rev is None:
            parser.error(
                f"no commit describes this trainer: {error}; commit and push, or pass --rev"
            )
        rev_by_git = str(error)
    if args.rev is None:
        args.rev = rev_by_git
    elif not re.fullmatch("[0-9a-f]{40}", args.rev):
        parser.error(f"--rev {args.rev} is not a full lower-case commit hash")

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
        lr_final=args.lr_final,
        quantized_epochs=args.quantized_epochs,
    )
    keep = Filter(
        in_check=not args.keep_in_check,
        capture=not args.keep_captures,
        max_score=args.max_score,
    )
    try:
        paths, digests = manifest.shards(args.manifests)
        if not 0 <= args.held_out < len(paths):
            parser.error(f"--held-out must be 0 to {len(paths) - 1}, of {len(paths)} shards")
        held_out = Shards(paths[: args.held_out], keep)
        shards = Shards(paths[args.held_out :], keep)
    except (OSError, ValueError) as error:
        sys.exit(f"train: {error}")
    if not shards or args.held_out and not held_out:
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
                "rev": args.rev,
                "rev_by_git": rev_by_git,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "config": asdict(config),
                "manifests": [
                    {"path": str(path), "sha256": digest}
                    for path, digest in zip(args.manifests, digests, strict=True)
                ],
                "filter": asdict(keep),
                "records": len(shards),
                "held_out": {"shards": args.held_out, "records": len(held_out)},
            }
        )
        model = train(config, shards, log, held_out)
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
                "quantized_agreement": agreement(model, network, shards, config, True),
            }
        )


if __name__ == "__main__":
    main()
