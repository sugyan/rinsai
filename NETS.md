# rinsai — the networks

Every network put to an SPRT, newest first, **whatever the games said**: how
many were tried is part of what a pass means.

**A network is registered before its first SPRT.** That takes

- an entry here;
- the log of its training run, committed as `nets/<SHA-256>.jsonl`;
- the manifests the log names, committed;
- a tag on the commit the log names, pushed.

Nothing else shows it to be the product of our own data and trainer.
⚠️ `xtask sprt` refuses a network without the first two, and does not look for
the others.

A match of a fixed length (`--pairs`) reaches no verdict and plays any network.
⚠️ One that chooses between candidates takes another `--seed` than the SPRT,
which would otherwise begin with the same games.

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
