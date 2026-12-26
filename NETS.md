# rinsai — the networks

Every network put to an SPRT, newest first, **whatever the games said**: how
many were tried is part of what a pass means.

**A network is registered before its first SPRT.** That takes

- an entry here;
- the log of its training run, committed as `nets/<SHA-256>.jsonl`;
- the manifests the log names, committed;
- a tag on the commit the log gives as `rev_by_git`, or as `rev` where git gave
  none, pushed.

Nothing else shows it to be the product of our own data and trainer.
⚠️ `xtask sprt` refuses a network unless this file and that log hold its
SHA-256, and checks nothing else, not even that they are committed.

A match of a fixed length (`--pairs`) reaches no verdict and plays any network.
⚠️ One that chooses between candidates opens from lines the SPRT's set does not
hold (`--openings`): another `--seed` only reorders the set, and at the same
budgets the SPRT would play those games again and count them.

An entry is headed by its tag. The last two rows come with the release, which
names the file `<SHA-256>.nnue`, and with the verdict:

```
## net-<first 8 digits of the SHA-256>

| | |
|---|---|
| SHA-256 | `<SHA-256>` |
| training | [log](./nets/<SHA-256>.jsonl) |
| file | <the release's URL> |
| games | [<the entry's title>](./STRENGTH.md#<its anchor>) |
```

## net-63806d67

| | |
|---|---|
| SHA-256 | `63806d6723ce90f692d8f19bd9c3788c3f320c082f3fdd6419f0151f61cc6936` |
| training | [log](./nets/63806d6723ce90f692d8f19bd9c3788c3f320c082f3fdd6419f0151f61cc6936.jsonl) |

## net-8e471189

| | |
|---|---|
| SHA-256 | `8e4711892df1f28676e6bd3389f5f33a5254b04bd6beaf5701ff304d4175b559` |
| training | [log](./nets/8e4711892df1f28676e6bd3389f5f33a5254b04bd6beaf5701ff304d4175b559.jsonl) |
| file | https://github.com/sugyan/rinsai/releases/tag/net-8e471189 |
| games | [Generation 0 — net-8e471189 over the material evaluation, at matched work — fail](./STRENGTH.md#generation-0--net-8e471189-over-the-material-evaluation-at-matched-work--fail) |
