import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional

from rinsai_train import train as trainer
from rinsai_train.data import Filter, Shards
from rinsai_train.features import halfkp
from rinsai_train.model import SUM_MAX, SUM_SCALE, WEIGHT_MAX, WEIGHT_MIN, Model, quantize
from rinsai_train.network import forward
from rinsai_train.records import MATE, decode, read_shard
from rinsai_train.train import LR_MAX, OUTPUTS, Config, agreement, main, source_rev, target, train
from tests.support import ROOT, cargo_run, evaluate, spread_model, write_dataset

SCALE = 600
SHAPE = (16, 8, 8)
SCORE = 300
EPOCHS = 10
REV = "0123456789abcdef0123456789abcdef01234567"
EVERY = Filter(in_check=False, capture=False, max_score=MATE)


def settings(**changes) -> Config:
    """A run of `SHAPE` at batch 64, seed 1, `SCALE` and λ 1/2, at a
    constant learning rate on the float model, with `changes`."""
    l1, l2, l3 = SHAPE
    lr = changes.get("lr", 1e-2)
    fixed = Config(l1, l2, l3, 64, 1, lr, 1, SCALE, 0.5, "cpu", lr, 0)
    return replace(fixed, **changes)


def run(*args) -> subprocess.CompletedProcess:
    """The trainer's command line, from the directory it runs in."""
    command = [sys.executable, "-m", "rinsai_train.train", *map(str, args)]
    return subprocess.run(command, cwd=ROOT / "train", capture_output=True, text=True, check=False)


def arguments(manifest: Path, out: Path) -> list[str]:
    """A small run on the shards `manifest` lists into `out`, positions in
    check and captures kept and the score the whole target."""
    l1, l2, l3 = SHAPE
    return [
        *("--manifests", str(manifest), "--held-out", "0", "--out", str(out)),
        *("--l1", str(l1), "--l2", str(l2), "--l3", str(l3)),
        *("--batch", "64", "--epochs", str(EPOCHS), "--lr", "1e-2", "--seed", "1"),
        *("--scale", str(SCALE), "--lambda", "1", "--keep-in-check", "--keep-captures"),
        *("--rev", REV),
    ]


@pytest.fixture(scope="module")
def constant(small_shard: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The command line's output directory after a run on the small shard with
    every score rewritten to `SCORE`; the dataset is beside it, its manifest
    `manifest.txt`."""
    raw = read_shard(small_shard).copy()
    raw[:, 0:2] = np.array([SCORE], dtype="<i2").view(np.uint8)
    base = tmp_path_factory.mktemp("constant")
    done = run(*arguments(write_dataset(base, [raw]), base / "run"))
    assert done.returncode == 0, done.stderr
    return base / "run"


def test_the_target_weighs_the_score_by_lambda_and_the_result_by_the_rest():
    """Catches the target reading the score at another scale or with another
    sign, the result at another scale, or giving either the other's share: at
    λ 1 it is the score's probability, at λ 0 the result's, and between them
    their mix.

    Sabotage: swapping the two shares turned this red; so did reading the
    score at twice the scale, flipping its sign, and not halving the
    result."""
    score = torch.tensor([0, 300, -300, 1200, -1200, 0], dtype=torch.int16)
    result = torch.tensor([2, 0, 1, 2, 0, 1], dtype=torch.uint8)
    for lam in (1.0, 0.0, 0.25):
        wanted = [
            lam / (1 + math.exp(-s / SCALE)) + (1 - lam) * r / 2
            for s, r in zip(score.tolist(), result.tolist(), strict=True)
        ]
        np.testing.assert_allclose(target(score, result, SCALE, lam), wanted, rtol=0, atol=1e-6)


def test_training_lowers_the_loss_each_epoch_alike_each_run(small_shard):
    """Catches training that does not descend, or that a second run in the
    same process does not repeat: on the small shard each epoch's mean loss
    is below the one before, and a second run logs the same losses and
    makes the same network.

    Sabotage: dropping the optimizer's step turned this red; so did not
    seeding the model."""
    config = settings(epochs=4, lr=1e-2, seed=1)

    def once() -> tuple[list[float], bytes]:
        losses = []
        model = train(config, Shards([small_shard], Filter()), lambda e: losses.append(e["loss"]))
        return losses, quantize(model, SCALE).to_bytes()

    losses, written = once()
    assert once() == (losses, written)
    assert len(losses) == config.epochs
    assert all(later < earlier for earlier, later in itertools.pairwise(losses))


def test_an_epochs_loss_is_the_models_on_every_record_read_as_it_is(small_shard, small_records):
    """Catches training giving the model another record's inputs or another
    side to move, the target other labels or settings, or an epoch's loss
    averaged otherwise: at a learning rate of 0, an epoch logs the mean loss
    of the model it returns over every record of the small shard, each with
    its own views, side to move, score and result.

    ⚠️ It can fail only on a model whose loss moves when a record is read
    otherwise, so swapping the views and reading the scores a record late
    are asserted to move it. A mean taken as if every batch were full shows
    only beside a last batch that is not, and Black always to move only on
    White's moves, so the shard is asserted to leave the last batch short
    and to hold White's moves.

    Sabotage: swapping the views turned this red; so did giving the model
    Black to move always, swapping the score and the result, giving the
    score the whole target, and averaging the loss as if every batch were
    full."""
    config = settings(epochs=1, lr=0.0, seed=1)
    assert len(small_records) % config.batch != 0 and small_records.side_to_move.any()
    logged = []
    model = train(config, Shards([small_shard], EVERY), lambda e: logged.append(e["loss"]))
    views = [torch.from_numpy(halfkp(small_records, view)) for view in (0, 1)]
    side = torch.from_numpy(small_records.side_to_move)
    score = small_records.score.astype(np.float64)
    result = small_records.result.astype(np.float64)

    def loss(black, white, score) -> float:
        with torch.no_grad():
            logit = model(black, white, side).double()
        wanted = torch.from_numpy(0.5 / (1 + np.exp(-score / SCALE)) + 0.5 * result / 2)
        return functional.binary_cross_entropy_with_logits(logit, wanted).item()

    read = loss(*views, score)
    assert logged == [pytest.approx(read, rel=1e-6)]
    for otherwise in (loss(views[1], views[0], score), loss(*views, np.roll(score, 1))):
        assert otherwise != pytest.approx(read, rel=1e-4)


def test_training_keeps_every_hidden_and_output_weight_inside_int8(small_shard):
    """Catches training leaving a hidden or output weight past what `int8`
    holds, which `quantize` refuses: at a learning rate that drives weights
    past it, the hidden and output weights end inside it, and the model is
    taken.

    ⚠️ It can fail only if training reaches past `int8`, so each hidden and
    output layer is asserted to hold a weight at one of its ends.

    Sabotage: dropping the clip turned this red; so did clipping before the
    step rather than after it."""
    config = settings(epochs=2, lr=1.0, seed=1)
    model = train(config, Shards([small_shard], Filter()), lambda e: None)
    for layer in (model.h1, model.h2, model.out):
        assert ((layer.weight == WEIGHT_MIN) | (layer.weight == WEIGHT_MAX)).any()
    quantize(model, SCALE)


def test_a_run_at_the_largest_learning_rate_writes_every_output(small_manifest, tmp_path):
    """Catches a run the command line takes failing after it has begun to
    write: at the largest learning rate it takes, a run writes all three
    outputs.

    ⚠️ A bias left unclamped shows only if training drives one past what the
    loader takes, so a hidden or output bias is asserted to end within a unit
    of its clip's bound.

    Sabotage: dropping `clip_`'s bias clamp turned this red; so did clamping
    the biases to `SUM_MAX` alone, doubling `LR_MAX`, and refusing `LR_MAX`
    itself."""
    out = tmp_path / "run"
    args = arguments(small_manifest, out)
    args[args.index("--lr") + 1] = repr(LR_MAX)
    args[args.index("--epochs") + 1] = "2"
    main(args)
    assert sorted(path.name for path in out.iterdir()) == sorted(OUTPUTS)
    state = torch.load(out / "model.pt")
    model = Model(*SHAPE)
    model.load_state_dict(state)
    near = [
        (layer.bias.abs() > SUM_MAX + WEIGHT_MIN * layer.in_features - 1).any()
        for layer in (model.h1, model.h2, model.out)
    ]
    assert any(near)


def test_shards_held_out_are_measured_and_not_trained_on(small_shard, tmp_path):
    """Catches a held-out shard reaching the training, or an epoch's loss on
    it measured on other records or on another epoch's model: a run holding
    out the first of its shards makes the network a run without that shard
    logs, epoch by epoch, and the epoch it keeps logs the mean loss on that
    shard of the model in `model.pt`.

    ⚠️ One shard's loss is told from the other's only where they differ, and a
    shard read without the filter only where it holds what the filter skips,
    so both are asserted.

    Sabotage: training on every shard turned this red; so did holding out the
    last shard, measuring the loss on the shards trained on, before the epoch
    or as the mean of the batches' means, training on it, and leaving either
    side's shards unfiltered."""
    raw = read_shard(small_shard)
    parts = np.array_split(raw, [len(raw) // 3])
    kept = [part[Filter().keep(decode(part))] for part in parts]
    assert all(len(some) < len(part) for some, part in zip(kept, parts, strict=True))
    both, second = tmp_path / "both", tmp_path / "second"
    networks, logs = [], []
    for directory, shards, extra in ((both, parts, ["--held-out", "1"]), (second, parts[1:], [])):
        directory.mkdir()
        args = arguments(write_dataset(directory, shards), directory / "run") + extra
        args = [arg for arg in args if arg not in ("--keep-in-check", "--keep-captures")]
        args[args.index("--epochs") + 1] = "2"
        main(args)
        networks.append((directory / "run" / "network.nnue").read_bytes())
        logs.append([json.loads(x) for x in (directory / "run" / "log.jsonl").open()])
    held, alone = logs
    assert [e["loss"] for e in held[1:-2]] == [e["loss"] for e in alone[1:-1]]
    kept_epoch = held[-2]["best_epoch"]
    assert held[0]["records"] == len(kept[1])
    assert held[0]["held_out"] == {"shards": 1, "records": len(kept[0])}

    model = Model(*SHAPE)
    model.load_state_dict(torch.load(both / "run" / "model.pt"))
    losses = []
    for part in kept:
        records = decode(part)
        views = [torch.from_numpy(halfkp(records, view)) for view in (0, 1)]
        with torch.no_grad():
            logit = model(*views, torch.from_numpy(records.side_to_move)).double()
        wanted = torch.sigmoid(torch.from_numpy(records.score).double() / SCALE)
        losses.append(functional.binary_cross_entropy_with_logits(logit, wanted).item())
    assert losses[0] != pytest.approx(losses[1], rel=1e-3)
    assert held[1 + kept_epoch]["held_out_loss"] == pytest.approx(losses[0], rel=1e-6)


def test_agreement_is_the_networks_distance_from_the_model_on_the_first_reads(
    small_shard, monkeypatch
):
    """Catches the log's agreement measuring other positions, reading the
    model at another scale, or giving the mean as the largest: it is the
    mean and the largest distance between the network's centipawns and the
    model's, over the first positions the run's first epoch reads.

    ⚠️ Distances all alike would hide the two swapped, and every position
    read would hide which come first, so the distances are asserted to vary
    and the shard to hold more positions than are compared.

    Sabotage: comparing the second epoch's first positions turned this red;
    so did reading the model at one more centipawn a unit, and swapping the
    mean and the largest."""
    monkeypatch.setattr(trainer, "AGREEMENT_POSITIONS", 100)
    shards = Shards([small_shard], Filter())
    assert len(shards) > trainer.AGREEMENT_POSITIONS
    config = settings(epochs=1, lr=1e-2, seed=3)
    model = spread_model(1, *SHAPE)
    network = quantize(model, SCALE)
    batch = next(shards.batches(config.seed, 0, trainer.AGREEMENT_POSITIONS))
    with torch.no_grad():
        logit = model(batch.black, batch.white, batch.side_to_move).numpy()
    passed = forward(network, batch.black.numpy(), batch.white.numpy(), batch.side_to_move.numpy())
    error = np.abs(logit * SCALE - passed.centipawns)
    assert error.max() > error.mean()
    assert agreement(model, network, shards, config) == pytest.approx(
        {"positions": len(batch), "mean_cp": error.mean(), "max_cp": error.max()}
    )


def test_a_network_trained_to_one_score_evaluates_every_position_at_it(
    constant, small_records, small_dump
):
    """Catches the target and the network file reading the score at different
    scales, or the score read from the other side: the engine evaluates every
    position of the small shard at the one score its network was trained to,
    to within what training and quantizing leave.

    ⚠️ A sign lost for one side shows only on that side's moves, so the shard
    is asserted to hold both sides'.

    Sabotage: quantizing at twice the scale turned this red; so did reading
    the score at twice the scale or with its sign flipped, swapping the
    score and the result, dropping the optimizer's step or its clearing of
    the gradients, and writing the file a byte short."""
    assert set(np.unique(small_records.side_to_move)) == {0, 1}
    centipawns, _, _ = evaluate(constant / "network.nnue", [line[0] for line in small_dump])
    assert np.abs(centipawns - SCORE).max() <= 15


def test_the_log_holds_the_run_and_its_networks_digest(constant, small_records):
    """Catches the log disagreeing with the run it records: it opens with the
    settings, the shards, the filter and the records kept, logs each epoch,
    and closes with the network file's SHA-256 and how far the file's
    evaluations lie from those of the model in `model.pt`, which quantizes to
    the file, and of its quantization.

    ⚠️ A flag taken the wrong way round moves the records kept only on a
    shard holding what it names, so the shard is asserted to hold positions
    in check and captures.

    Sabotage: taking the digest of all but the file's first byte turned this
    red; so did writing the file a byte short, quantizing at twice the scale,
    reading the agreement's model at one more centipawn a unit, taking
    `--keep-in-check` or `--keep-captures` the wrong way round, logging the
    manifests by path alone or by a path cut to its name, leaving the commit,
    torch's or numpy's version or the filter out of the log, a
    `--max-score` default a unit past the evaluations, and logging the float
    model's agreement as the quantization's."""
    lines = [json.loads(line) for line in (constant / "log.jsonl").read_text().splitlines()]
    first, last = lines[0], lines[-1]
    l1, l2, l3 = SHAPE
    assert first["config"] == {
        "l1": l1,
        "l2": l2,
        "l3": l3,
        "batch": 64,
        "epochs": EPOCHS,
        "lr": 1e-2,
        "seed": 1,
        "scale": SCALE,
        "lam": 1.0,
        "device": "cpu",
        "lr_final": 1e-2,
        "quantized_epochs": 0,
    }
    manifest = constant.parent / "manifest.txt"
    assert first["manifests"] == [
        {"path": str(manifest), "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    ]
    assert first["rev"] == REV
    assert (first["torch"], first["numpy"]) == (torch.__version__, np.__version__)
    assert first["filter"] == {"in_check": False, "capture": False, "max_score": 29_999}
    assert small_records.in_check.any() and small_records.capture.any()
    assert first["records"] == len(small_records)
    assert first["held_out"] == {"shards": 0, "records": 0}
    assert [line["epoch"] for line in lines[1:-1]] == list(range(EPOCHS))
    written = (constant / "network.nnue").read_bytes()
    assert last["sha256"] == hashlib.sha256(written).hexdigest()

    model = Model(*SHAPE)
    model.load_state_dict(torch.load(constant / "model.pt"))
    network = quantize(model, SCALE)
    assert network.to_bytes() == written
    black, white = halfkp(small_records, 0), halfkp(small_records, 1)
    side = small_records.side_to_move
    with torch.no_grad():
        logit = model(torch.from_numpy(black), torch.from_numpy(white), torch.from_numpy(side))
    centipawns = forward(network, black, white, side).centipawns
    error = np.abs(logit.double().numpy() * SCALE - centipawns)
    assert last["agreement"] == pytest.approx(
        {"positions": len(small_records), "mean_cp": error.mean(), "max_cp": error.max()}
    )
    with torch.no_grad():
        views = (torch.from_numpy(black), torch.from_numpy(white), torch.from_numpy(side))
        logit = model(*views, quantized=True)
    error = np.abs(logit.double().numpy() * SCALE - centipawns)
    assert last["quantized_agreement"] == pytest.approx(
        {"positions": len(small_records), "mean_cp": error.mean(), "max_cp": error.max()}
    )


def test_the_trainers_rev_is_the_newest_commit_that_touched_its_sources(
    tmp_path, monkeypatch, capsys
):
    """Catches a run recorded under a commit that does not hold what ran: the
    commit given is the newest that touched the directory, whatever has changed
    beside it, and there is none while a file in there is modified, staged or
    new, where git keeps no file of it, or outside a repository. A `.DS_Store`
    is no such file, and a repository the environment names is not the one
    asked about. One no remote branch holds is given with a note on stderr.

    Sabotage: giving the commit checked out turned this red; so did passing
    over any change, a new file or a staged one, refusing for a change beside
    the directory or for the `.DS_Store`, passing over git's failure or its
    naming no commit, leaving git the environment's `GIT_DIR`, and noting no
    commit or every one."""
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args: str) -> str:
        who = ("-c", "user.name=t", "-c", "user.email=t")
        command = ["git", "-C", str(tmp_path), *who, *args]
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    sources, ignored = tmp_path / "sources", tmp_path / "ignored"
    for directory in (sources, ignored):
        directory.mkdir()
        (directory / "a.py").write_text("1\n")
    with pytest.raises(ValueError, match="not a git repository"):
        source_rev(sources)
    git("init", "-q")
    (tmp_path / ".gitignore").write_text("ignored\n")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    rev = git("rev-parse", "HEAD")
    (tmp_path / "beside.py").write_text("1\n")
    git("add", ".")
    git("commit", "-q", "-m", "two")
    (tmp_path / "beside.py").write_text("2\n")
    (sources / ".DS_Store").touch()
    assert rev != git("rev-parse", "HEAD")
    assert source_rev(sources) == rev
    assert f"{rev} is on no remote branch" in capsys.readouterr().err
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    assert source_rev(sources) == rev
    assert capsys.readouterr().err == ""
    with pytest.raises(ValueError, match="no commit holds its sources"):
        source_rev(ignored)
    (sources / "a.py").write_text("2\n")
    for _ in ("modified", "staged"):
        with pytest.raises(ValueError, match="uncommitted changes"):
            source_rev(sources)
        git("add", ".")
    git("reset", "-q", "--hard")
    assert source_rev(sources) == rev
    (sources / "b.py").write_text("1\n")
    with pytest.raises(ValueError, match="uncommitted changes"):
        source_rev(sources)


def test_a_run_that_is_given_no_rev_asks_git_for_its_trainers(
    small_manifest, tmp_path, monkeypatch, capsys
):
    """Catches a run logging no commit, or one of another directory's, and one
    going on where there is none to log; and a run given one logging it without
    what git answers, a commit or why there is none.

    Sabotage: going on without one turned this red; so did asking about the
    working directory, leaving the commit or git's answer out of the log,
    asking git only where none is given, and logging its answer in place of
    the one given."""

    def revs(out: str, *given: str) -> tuple[str, str]:
        """The commit a run into `out` logs, and git's answer."""
        args = arguments(small_manifest, tmp_path / out)
        at = args.index("--rev")
        args[at : at + 2] = given
        args[args.index("--epochs") + 1] = "1"
        main(args)
        with open(tmp_path / out / "log.jsonl") as log:
            first = json.loads(log.readline())
        return first["rev"], first["rev_by_git"]

    def none(directory: Path) -> str:
        raise ValueError("no such commit")

    monkeypatch.setattr(trainer, "source_rev", none)
    with pytest.raises(SystemExit) as refused:
        revs("none")
    assert refused.value.code == 2
    assert "no such commit; commit and push, or pass --rev" in capsys.readouterr().err
    assert not (tmp_path / "none").exists()
    assert revs("given", "--rev", REV) == (REV, "no such commit")

    package, found = Path(trainer.__file__).parent, REV[::-1]
    monkeypatch.setattr(trainer, "source_rev", {package: found}.__getitem__)
    assert revs("found") == (found, found)
    assert revs("both", "--rev", REV) == (REV, found)


def test_the_log_names_every_manifest_as_it_was_read(small_shard, tmp_path, monkeypatch):
    """Catches the log naming other manifests than the run read: one given by
    a second `--manifests`, and one changed or gone by the time the shards are
    read, are logged as they were.

    Sabotage: letting a second `--manifests` replace the first turned this
    red; so did hashing the manifests once the shards are read."""
    manifests = []
    for seed, records in enumerate(np.array_split(read_shard(small_shard), 2)):
        directory = tmp_path / str(seed)
        directory.mkdir()
        manifests.append(write_dataset(directory, [records], seed))
    wanted = [
        {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in manifests
    ]

    def meanwhile(paths, keep) -> Shards:
        manifests[0].write_text("another branch's\n")
        manifests[1].unlink(missing_ok=True)
        return Shards(paths, keep)

    monkeypatch.setattr(trainer, "Shards", meanwhile)
    args = arguments(manifests[0], tmp_path / "run") + ["--manifests", str(manifests[1])]
    args[args.index("--epochs") + 1] = "1"
    main(args)
    with open(tmp_path / "run" / "log.jsonl") as log:
        assert json.loads(log.readline())["manifests"] == wanted


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_model_pt_holds_its_state_on_the_cpu_whatever_trained_it(small_manifest, tmp_path, device):
    """Catches `model.pt` keeping the device that trained it, which a bare
    `torch.load` fails on where that device is missing: after a run on the
    device, every tensor `model.pt` holds loads on the CPU. Runs only where
    the device is."""
    if not {"cuda": torch.cuda.is_available, "mps": torch.backends.mps.is_available}[device]():
        pytest.skip(f"no {device} here")
    args = arguments(small_manifest, tmp_path / "run") + ["--device", device]
    args[args.index("--epochs") + 1] = "1"
    main(args)
    state = torch.load(tmp_path / "run" / "model.pt")
    assert {value.device.type for value in state.values()} == {"cpu"}


def test_the_engine_searches_with_the_trained_network(constant):
    """Catches the command line writing a network the engine refuses to
    search with: `rinsai bench` runs on it.

    Sabotage: writing the file a byte short turned this red."""
    done = cargo_run("rinsai", ["bench", "3", "--eval-file", str(constant / "network.nnue")])
    assert "total" in done.stdout


def test_the_command_line_refuses_to_overwrite_a_run(constant, tmp_path, capsys):
    """Catches a second run into a directory overwriting the first's
    outputs: one into the first run's directory, or into one holding its
    network alone, is refused before it trains, and the outputs are as they
    were.

    Sabotage: dropping the check turned this red."""
    before = {name: (constant / name).read_bytes() for name in OUTPUTS}
    done = run(*arguments(constant.parent / "manifest.txt", constant))
    assert done.returncode == 2 and "already holds" in done.stderr
    assert {name: (constant / name).read_bytes() for name in OUTPUTS} == before
    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "network.nnue").write_bytes(before["network.nnue"])
    with pytest.raises(SystemExit) as refused:
        main(arguments(constant.parent / "manifest.txt", alone))
    assert refused.value.code == 2
    assert f"{alone} already holds network.nnue" in capsys.readouterr().err
    assert [path.name for path in alone.iterdir()] == ["network.nnue"]
    assert (alone / "network.nnue").read_bytes() == before["network.nnue"]


def test_the_command_line_refuses_a_log_another_run_makes_meanwhile(
    small_manifest, tmp_path, monkeypatch, capsys
):
    """Catches two runs into one directory both passing the overwrite check
    and writing over each other: a log another run makes while this one
    reads its shards is refused, and left as it was.

    ⚠️ The log is made after the overwrite check, while the shards are read,
    so the refusal asserted is the exclusive create's, by its own message.

    Sabotage: opening the log for writing without first creating it
    exclusively turned this red; so did creating it with `exist_ok=True`, and
    checking for outputs after reading the shards."""
    out = tmp_path / "run"

    def meanwhile(paths, keep) -> Shards:
        out.mkdir(exist_ok=True)
        (out / "log.jsonl").write_text("another run\n")
        return Shards(paths, keep)

    monkeypatch.setattr(trainer, "Shards", meanwhile)
    with pytest.raises(SystemExit) as refused:
        main(arguments(small_manifest, out))
    assert refused.value.code == 2
    assert f"another run started into {out}" in capsys.readouterr().err
    assert [path.name for path in out.iterdir()] == ["log.jsonl"]
    assert (out / "log.jsonl").read_text() == "another run\n"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (("--l1", "0"), "--l1 must be 1 to 2048"),
        (("--l2", "129"), "--l2 must be 1 to 128"),
        (("--l3", "0"), "--l3 must be 1 to 128"),
        (("--batch", "0"), "--batch must be positive"),
        (("--epochs", "0"), "--epochs must be positive"),
        (("--lr", "0"), f"--lr must be positive and at most {LR_MAX!r}"),
        (("--lr", "nan"), f"--lr must be positive and at most {LR_MAX!r}"),
        (("--lr", "inf"), f"--lr must be positive and at most {LR_MAX!r}"),
        (
            ("--lr", repr(float(np.nextafter(LR_MAX, math.inf)))),
            f"--lr must be positive and at most {LR_MAX!r}",
        ),
        (("--scale", "0"), f"--scale must be 1 to {SUM_SCALE}"),
        (("--scale", str(SUM_SCALE + 1)), f"--scale must be 1 to {SUM_SCALE}"),
        (("--seed", "-1"), f"--seed must be 0 to {2**64 - 1}"),
        (("--seed", str(2**64)), f"--seed must be 0 to {2**64 - 1}"),
        (("--lambda", "1.5"), "--lambda must be 0 to 1"),
        (("--lambda", "-0.5"), "--lambda must be 0 to 1"),
        (("--held-out", "1"), "--held-out must be 0 to 0, of 1 shards"),
        (("--held-out", "-1"), "--held-out must be 0 to 0, of 1 shards"),
        (("--rev", "main"), "--rev main is not a full lower-case commit hash"),
        (("--device", "cdua"), "--device cdua: "),
        (("--device", "cuda:99"), "--device cuda:99: "),
        (("--device", "meta"), "--device meta: "),
        (("--device", "hpu"), "--device hpu: "),
    ],
)
def test_the_command_line_refuses_a_setting_it_cannot_run_with(
    small_manifest, tmp_path, capsys, change, reason
):
    """Catches a setting the run cannot use going through to it: each is
    refused before the run starts, with its reason.

    Sabotage: checking `--l2` against the feature transformer's limit turned
    its case red; so did leaving `--l3` or `--batch` unchecked, taking an
    `--lr` of 0, a `--seed` of -1 or a `--scale` of 0, dropping the upper bound
    of `--seed`, `--scale` or λ, or λ's lower bound, taking `--scale` up to
    i32, letting `--held-out` name every shard or fewer than none, and taking
    any `--rev`. Dropping `--lr`'s upper bound turned its infinity case and the
    one past `LR_MAX` red; checking `--lr` as `<= 0`, those and its NaN case;
    dropping the device probe, all four device cases; probing without reading
    the tensor back, the meta case; catching `RuntimeError` alone, the cuda:99
    and hpu cases; leaving `AssertionError` uncaught, the cuda:99 case; and
    leaving `ImportError` uncaught, the hpu case."""
    args = arguments(small_manifest, tmp_path / "run")
    if change[0] in args:
        args[args.index(change[0]) + 1] = change[1]
    else:
        args += change
    with pytest.raises(SystemExit) as refused:
        main(args)
    assert refused.value.code == 2
    assert reason in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_the_command_line_refuses_a_filter_that_keeps_nothing(
    small_manifest, small_shard, tmp_path
):
    """Catches a run on no records, or one that measures no held-out loss
    though asked to: one whose filter keeps nothing to train on, or nothing of
    what it holds out, is refused before it trains.

    Sabotage: training on no records turned this red; so did holding none out
    though asked to, ignoring `--max-score`, and making the output directory
    before reading the shards."""
    far, near = read_shard(small_shard).copy(), read_shard(small_shard).copy()
    far[:, 0:2] = np.array([SCORE], dtype="<i2").view(np.uint8)
    near[:, 0:2] = 0
    uneven = write_dataset(tmp_path, [far, near])
    for manifest, extra in (
        (small_manifest, ["--max-score", "-1"]),
        (uneven, ["--max-score", "0", "--held-out", "1"]),
    ):
        with pytest.raises(SystemExit, match="the filter keeps no record"):
            main(arguments(manifest, tmp_path / "run") + extra)
        assert not (tmp_path / "run").exists()


def test_the_learning_rate_falls_from_the_first_step_to_the_last_along_half_a_cosine():
    """Catches the schedule missing either end or taking another shape: the
    first step takes `lr`, the last `lr_final`, and the step a quarter of the
    way along the cosine's value there, which a straight line misses.

    Sabotage: a straight line from `lr` to `lr_final` turned this red; so did
    counting the last step as `steps`."""
    config = settings(lr=1.0, lr_final=0.2)
    steps = 101
    rates = [trainer.learning_rate(config, step, steps) for step in (0, 25, 100)]
    quarter = 0.2 + 0.8 * (1 + math.cos(math.pi / 4)) / 2
    assert rates == pytest.approx([1.0, quarter, 0.2], abs=1e-12)
    assert trainer.learning_rate(config, 0, 1) == pytest.approx(0.2)


def test_the_last_quantized_epochs_and_only_they_train_on_the_quantization(
    small_shard, monkeypatch
):
    """Catches training on the quantization in epochs other than the last
    `quantized_epochs`: every batch of those trains on it, and every other
    batch on the float model.

    Sabotage: training the first `quantized_epochs` on it turned this red; so
    did never passing `quantized` on to the model."""
    calls = []
    forward = Model.forward

    def spy(self, *views, quantized=False):
        if torch.is_grad_enabled():
            calls.append(quantized)
        return forward(self, *views, quantized=quantized)

    monkeypatch.setattr(Model, "forward", spy)
    shards = Shards([small_shard], Filter())
    config = settings(epochs=3, quantized_epochs=1)
    train(config, shards, lambda e: None)
    per_epoch = math.ceil(len(shards) / config.batch)
    assert calls == [False] * (2 * per_epoch) + [True] * per_epoch


def test_the_model_kept_is_the_epoch_whose_quantization_lost_least_on_the_held_out(small_shard):
    """Catches the run keeping another epoch's model than the one whose
    quantization lost least on the records held out, or logging another:
    the model returned loses on them what that epoch logged, and the last
    entry names that epoch.

    ⚠️ Keeping the last epoch's would pass where the last is the best, so
    the run is asserted to end on an epoch that is not.

    Sabotage: keeping the last epoch's model turned this red; so did keeping
    a reference to the live state rather than a copy."""
    shards = Shards([small_shard], Filter())
    config = settings(epochs=6, lr=0.1)
    logged = []
    model = train(config, shards, logged.append, shards)
    losses = [entry["held_out_quantized_loss"] for entry in logged[:-1]]
    best = int(np.argmin(losses))
    assert best != config.epochs - 1
    assert logged[-1] == {"best_epoch": best}
    assert trainer.mean_loss(model, shards, config, True) == pytest.approx(losses[best], rel=1e-6)
