# rinsai — what the games have said

Every strength claim this engine makes, and the games behind it. Newest first.

**The admission test: a result belongs here when re-deriving it means playing
games.** That is the one kind of measurement a checkout cannot reproduce — it
needs two binaries and hours of machine time — so it is the one kind that has
to be written down rather than re-run.

Everything a `cargo` command reproduces stays out — `bench`'s node counts are
frozen in its own `EXPECTED`, and a sweep somebody can repeat in a minute is
recorded as how to repeat it. ⚠️ **Node count is not an instrument for strength**, so a tree that
got smaller is not an entry here.

**A loss is an entry too**, and so is a run that turned out not to measure what
it claimed. Both are what stop the same ground being covered twice.

**What an entry carries**, because a number without its conditions cannot be
compared against another one: the two revs and their `bench` fingerprints, the
SHA-256 of each network that played, the control and the opening set, the
bounds, and the counts the run stopped on.
⚠️ **Never how long the run took.** A machine that was not quiet times
nothing, and only a fixed-node result is machine-independent. A *time control*
is different: it is one of the conditions, and a gate played under one records
it like any other.

---

## E3 — NNUE, first generation

### Generation 0 — net-8e471189 over the material evaluation, at matched work, on faster inference — **fail**

H0 accepted at elo0 = 0 / elo1 = 10.

```
pairs 918 | games 1836 | candidate W-D-L 881-2-953
pent [234, 1, 484, 1, 198] | llr -3.015 | score 48.04% (elo -13.6 est)
```

| | |
|---|---|
| candidate | `dada95f` with network `8e4711892df1f28676e6bd3389f5f33a5254b04bd6beaf5701ff304d4175b559`, [net-8e471189](./NETS.md#net-8e471189) |
| baseline | `dada95f` with no network: the material evaluation |
| `bench` | candidate 148 634, baseline 200 401 — both read off the binary that played, with and without the network, before the run |
| control | `--candidate-nodes 200897 --baseline-nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 2000` |
| openings | `openings-v3.sfen`, seed 1, 918 distinct openings for 918 pairs |
| endings | 1 831 checkmates, 2 千日手, 3 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

**Why the budgets differ.** As for the gate below, at the cheaper inference
of `dada95f`, before the first game:

- The instrument is callgrind's instruction count, read by
  `xtask instructions` at `dada95f`.
- Per 300 000-node move the candidate took 1.451× the baseline's
  instructions, over 120 positions drawn as for the gate below, from 120
  games that again searched 9 805 positions. Resampling the 67 games the
  positions came from gives a 95% interval of [1.410, 1.493].
- The budget is 300 000 divided by that interval's upper end, rounded down.
  Measured back at it, the candidate takes 0.959× the baseline's
  instructions [0.931, 0.988].

⚠️ **The ratio holds for x86_64 with AVX2**, as below. The inference made
cheaper here is AVX2's; NEON's forward pass and update are as they were.

⚠️ **Each position was counted on an empty table**, as for item 4.

⚠️ **Instructions, not time**, as for 8a.

⚠️ **What this fail says: at matched work, this network still costs more than
it buys, by less than at the gate below.** The −13.6 is a point estimate; a
95% interval on these pairs is about −29 to +2, and stopping on a fail biases
it downward. The inference is bit-exact with the gate's, so on the 193
openings this run shares with it the only difference is the candidate's
budget.

The LLR first crossed −2.944 at the 915th pair to land, and the three that
landed after it took it to −3.015.

It ran on a cloud container, which CLAUDE.md permits for a fixed-node queue.
The session supervised it throughout, and it was not interrupted.

### Generation 0 — net-8e471189 over the material evaluation, at equal nodes — **200 pairs, no verdict**

A match of a fixed length, run after the gate below to ask whether the network
evaluates worse per node, or only costs more.

```
pairs 200 | games 400 | candidate W-D-L 244-0-156
pent [33, 0, 90, 0, 77] | llr +2.359 | score 61.00% (elo +77.7 est)
```

| | |
|---|---|
| candidate, baseline, `bench` | as for the gate below |
| control | `--nodes 300000 --gain --pairs 200`, concurrency 3: a fixed length, so the LLR stops nothing |
| openings | `openings-v3.sfen`, seed 1, 200 distinct openings for 200 pairs, 193 of them the gate's |
| endings | 399 checkmates, 1 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

⚠️ **What this match says: at equal nodes, the network plays stronger than the
material evaluation.** The +77.7 is a point estimate; a 95% interval on these
pairs is about +43 to +115. On the 193 openings it shares with the gate, the
only difference between the two runs is the candidate's budget. It decides
nothing: the gate below is the verdict on this network.

It ran on a cloud container, which CLAUDE.md permits for a fixed-node queue.
The session supervised it throughout, and it was not interrupted.

### Generation 0 — net-8e471189 over the material evaluation, at matched work — **fail**

H0 accepted at elo0 = 0 / elo1 = 10.

```
pairs 193 | games 386 | candidate W-D-L 150-0-236
pent [68, 0, 100, 0, 25] | llr -3.047 | score 38.86% (elo -78.7 est)
```

| | |
|---|---|
| candidate | `b16cfd0` with network `8e4711892df1f28676e6bd3389f5f33a5254b04bd6beaf5701ff304d4175b559`, [net-8e471189](./NETS.md#net-8e471189) |
| baseline | `b16cfd0` with no network: the material evaluation |
| `bench` | candidate 148 634, baseline 200 401 — both read off the binary that played, with and without the network, before the run |
| control | `--candidate-nodes 137367 --baseline-nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 2000` |
| openings | `openings-v3.sfen`, seed 1, 193 distinct openings for 193 pairs |
| endings | 386 checkmates |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

**Why the budgets differ.** A network makes a node cost more, so the
candidate's budget was cut to match work, before the first game:

- The instrument is callgrind's instruction count, read by
  `xtask instructions` at `b16cfd0`.
- Per 300 000-node move the candidate took 2.107× the baseline's
  instructions, as Σ over 120 positions drawn uniformly from the 9 805 that a
  side moved from in 120 games of the baseline against itself, at `USI_Hash`
  256 on x86_64, where inference runs on AVX2. Resampling the 67 games the
  positions came from gives a 95% interval of [2.033, 2.184].
- The budget is 300 000 divided by that interval's upper end, rounded down.
  Measured back at it, the candidate takes 0.950× the baseline's instructions
  [0.915, 0.987].

⚠️ **The ratio holds for x86_64 with AVX2.** Inference has separate code for
each vector instruction set, and NEON's was not counted.

⚠️ **Each position was counted on an empty table**, as for item 4; #103 is
where how to count is decided.

⚠️ **Instructions, not time**, as for 8a.

⚠️ **What this fail says: at matched work, this network costs more than it
buys.** The −78.7 is a point estimate; a 95% interval on these pairs is about
−114 to −45, and stopping on a fail biases it downward. The entry above plays
the same network at equal nodes.

The LLR first crossed −2.944 at the 190th pair to land, and the three that
landed after it took it to −3.047.

It ran on a cloud container, which CLAUDE.md permits for a fixed-node queue.
The session supervised it throughout, and it was not interrupted.

## E1 — classical search, one feature at a time

### Item 4 — null-move pruning, at matched work — **pass**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 382 | games 764 | candidate W-D-L 302-235-227
pent [36, 22, 229, 21, 74] | llr +3.005 | score 54.91% (elo +34.2 est)
```

| | |
|---|---|
| candidate | `ebcf9c2` |
| baseline | `ad88e39`, whose engine plays as `8bd230c`'s |
| `bench` | candidate 200 401, baseline 208 270 — both read off the binaries that played, before the run |
| control | `--candidate-nodes 322415 --baseline-nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 3000` |
| openings | `openings-v3.sfen`, seed 1, 382 distinct openings for 382 pairs |
| endings | 525 checkmates, 229 千日手, 6 at the 512-ply move limit, 4 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

**Why the budgets differ.** Under the pass an equal node count is not equal
work, and here the candidate's node is the cheaper one, so its budget was
raised to match work, before the first game:

- The instrument is callgrind's instruction count, as for 8a, read by
  `xtask instructions` at `7f1d903`.
- Per 300 000-node move the candidate took 0.906× the baseline's
  instructions, as Σ over 120 positions drawn uniformly from the 11 197 that
  a side moved from in 120 games of the baseline against itself — one per
  pair of this run's first 120, at the gate's budget — at `USI_Hash` 256 on
  x86_64. Resampling the 67 games the positions came from gives a 95%
  interval of [0.879, 0.930].
- The budget is 300 000 divided by that interval's upper end, 0.93048 before
  rounding, and rounded down. Measured back at it, the candidate takes
  0.973× the baseline's instructions [0.945, 0.999].

⚠️ **The ratio moves with the stage of the game**, from 0.83× in the twenty
plies after the opening to 0.99× past +120, so a sample has to weight the
stages as a gate's moves do. In the twenty-ply bands up to +80, then +80 to
+120, then past it, this run put 21, 16, 15, 13, 18 and 17% of its moves, and
the 120 games the positions were drawn from 21, 16, 15, 14, 19 and 15% of
theirs; the 120 positions drawn split 15, 22, 21, 22, 20 and 20. Weighted to
this run's moves instead, the ratio is 0.902, inside the interval.

⚠️ **Each position was counted on an empty table**, where a gate's engine
searches every move after its first on the table its earlier searches
filled. On 59 of the positions, counting each after the same side's
previous search put the ratio at 0.986× the cold one [0.973, 0.998]; on 15,
after the previous three, at 1.015× [0.991, 1.045]. The spread is a few
percent of the budget, and #103 is where how to count is decided.

⚠️ **Instructions, not time**, as for 8a.

⚠️ **What this pass says: at matched work, the pass buys more than it
costs.** The +34.2 is a point estimate; a 95% interval on these pairs is
about +15 to +54, and stopping on a pass biases it upward.

The LLR first crossed +2.944 at the 379th pair to land, and the three that
landed after it took it to +3.005. A start at the same budget and seed was
stopped at its sixth pair, before either bound; this run replayed its twelve
games move for move.

It ran on a cloud container beside the branch's work, which CLAUDE.md permits
for a fixed-node queue. The session supervised it throughout, and it was not
interrupted.

### Item 4 — null-move pruning, at a budget an opening-heavy sample set — **pass, not the gate of record**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 173 | games 346 | candidate W-D-L 158-91-97
pent [8, 10, 106, 11, 38] | llr +3.040 | score 58.82% (elo +61.9 est)
```

| | |
|---|---|
| candidate | `ebcf9c2` |
| baseline | `ad88e39`, whose engine plays as `8bd230c`'s |
| `bench` | candidate 200 401, baseline 208 270 — both read off the binaries that played, before the run |
| control | `--candidate-nodes 345309 --baseline-nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 3000` |
| openings | `openings-v3.sfen`, seed 1, 173 distinct openings for 173 pairs |
| endings | 254 checkmates, 90 千日手, 1 at the 512-ply move limit, 1 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

⚠️ **The budget gave the candidate more work, not equal work.** It came from
`xtask instructions` at `ad88e39`, whose 120 positions, one per pair,
included 56 openings and none past +80, where 31.0% of this run's moves
were. That sample put the ratio at 0.851 [0.834, 0.869] and the budget at
345 309; the entry above's sample puts 345 309 at 1.04× the baseline's
instructions, scaling its ratio by the budgets.

The LLR first crossed +2.944 at the 170th pair to land, and the three pairs
that landed after it took it to +3.040.

It ran on a cloud container beside the branch's work, which CLAUDE.md permits
for a fixed-node queue. The session supervised it throughout, and it was not
interrupted.

### Item 8a at equal work — instruction-matched fixed nodes — **pass**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 393 | games 786 | candidate W-D-L 323-220-243
pent [45, 7, 246, 13, 82] | llr +3.036 | score 55.09% (elo +35.5 est)
```

| | |
|---|---|
| candidate | `d377e89` |
| baseline | `e875ec9` |
| `bench` | candidate 208 270, baseline 459 694 — both read off the binaries that played, before the run |
| control | `--candidate-nodes 203400 --baseline-nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 3000` |
| openings | `openings-v3.sfen`, seed 1, 393 distinct openings for 393 pairs |
| endings | 564 checkmates, 217 千日手, 3 at the 512-ply move limit, 2 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

**Why the budgets differ.** Under futility an equal node count is not equal
work: a skipped move does work and counts no node, and the nodes it leaves are
the expensive ones. The candidate's budget was cut to match work, and fixed
before the first game:

- The instrument is callgrind's instruction count. It repeats to about one
  part in a million across runs of a binary, so unlike time it needs no quiet
  machine.
- Per 300 000-node move the candidate took 1.437× the baseline's instructions,
  as Σ over 116 positions from the games of the entry below — one per pair, 0
  to 80 plies past the opening — at `USI_Hash` 256 on x86_64. A bootstrap over
  positions gives a 95% interval of [1.400, 1.475].
- The budget is 300 000 divided by that interval's upper end, 1.47492 before
  rounding, and rounded down: the conservative end. Measured back at it, the
  candidate takes 0.967× the baseline's instructions [0.939, 0.994].

⚠️ **Instructions, not time.** This matches work in a unit a cloud container
can measure reproducibly; a real-time gate on the development machine is what
it stands in for, and none has run.

⚠️ **The sample is the kind item 4's first gate was found to skew**, one
position per pair at fixed offsets past the opening. Re-measured by
`xtask instructions` at `d5472a4`, which draws uniformly from 120 games of
the baseline against itself and resamples by game, the ratio is 1.370
[1.314, 1.438] and names 208 659 nodes, where the candidate takes 0.941× the
baseline's instructions [0.905, 0.984]. 203 400 left it fewer nodes still, so
the gate was matched against the candidate, not for it, and the pass stands.

⚠️ **What this pass says: at matched work, 8a's tree buys more than its skips
cost.** The +35.5 is a point estimate; a 95% interval on these pairs is about
+16 to +55, and stopping on a pass biases it upward.

It ran on a cloud container beside the branch's work, which CLAUDE.md permits
for a fixed-node queue. The session supervised it throughout, and it was not
interrupted.

### Item 8a — futility pruning of quiet moves at depths 1 and 2 — **pass at equal nodes, with unequal work**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 116 | games 232 | candidate W-D-L 118-62-52
pent [4, 5, 65, 5, 37] | llr +3.066 | score 64.22% (elo +101.6 est)
```

| | |
|---|---|
| candidate | `1dbbe29` |
| baseline | `81f5dcf` |
| `bench` | candidate 208 270, baseline 459 694 — both read off the binaries that played, before the run |
| control | `--nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 3000` |
| openings | `openings-v3.sfen`, seed 1, 116 distinct openings for 116 pairs |
| endings | 169 checkmates, 62 千日手, 1 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

⚠️ **What this pass says: more depth per counted node wins, and the candidate
was given more work.** Callgrind put `1dbbe29` at 1.34× the baseline's
instructions per 300 000-node move, over 55 positions from these games. The
entry above repeats the gate with the work matched.

⚠️ **The rev that played hid a 千日手 draw** behind a skipped quiet move at a
losing node. The engine that merges asks the repetition question before
skipping, and moves no `bench` count doing so.

It ran on a cloud container beside the branch's test runs, which CLAUDE.md
permits for a fixed-node queue. The session supervised it throughout, and it
was not interrupted.

### Item 7a — a pawn's promotion that takes nothing, in quiescence — **inconclusive at the cap, not adopted**

Neither bound was crossed at elo0 = 0 / elo1 = 10.

```
pairs 3000 | games 6000 | candidate W-D-L 2219-1641-2140
pent [405, 63, 2017, 78, 437] | llr -0.361 | score 50.66% (elo +4.6 est)
```

| | |
|---|---|
| candidate | `6333dfc` |
| baseline | `0a6a037` |
| `bench` | candidate 469 581, baseline 459 694 — both read off the binaries that played, before the run |
| control | `--nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 3000` |
| openings | `openings-v3.sfen`, seed 1, 3000 distinct openings for 3000 pairs |
| endings | 4334 checkmates, 1612 千日手, 29 at the 512-ply move limit, 25 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

⚠️ **What an inconclusive run says: nothing about the sign.** It rules out
neither no effect nor +10. The +4.6 is a point estimate from 3000 pairs.

⚠️ **The run cannot be extended.** It used every line of `openings-v3`, and a
fixed-node run may not outrun its opening set.

The LLR never came near either bound. It reached −2.194 at the 848th pair to
land and +1.601 at the 1728th, then settled at −0.361.

It ran on a cloud container beside the branch's test and sabotage runs, which
CLAUDE.md permits for a fixed-node queue. The session supervised it
throughout, and it was not interrupted.

### Item 6 — check extension, a node in check extending nothing — **pass**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 585 | games 1170 | candidate W-D-L 475-307-388
pent [76, 15, 361, 12, 121] | llr +2.945 | score 53.72% (elo +25.9 est)
```

| | |
|---|---|
| candidate | `a18feff` |
| baseline | `c2f139b` |
| `bench` | candidate 459 694, baseline 231 423 — both read off the binaries that played, before the run |
| control | `--nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3, `--max-pairs 3000` |
| openings | `openings-v3.sfen`, seed 1, 585 distinct openings for 585 pairs |
| endings | 861 checkmates, 301 千日手, 6 at the 512-ply move limit, 2 入玉宣言 |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit, LLR included.

⚠️ **It passed by 0.001.** The bound was crossed at +2.964 with pairs still in
flight. They landed at +2.967, then +3.043, then a double loss at +2.945,
against a bound of +2.944. The verdict is the decision that stopped the run,
and the recomputation over all 585 pairs agrees with it only just.

⚠️ **The tree doubled and the engine got stronger** — the two `bench` counts
above, almost all of the difference in the drop-heavy middlegame.

⚠️ **What a pass says: the true difference is positive at α = 0.05.** The +25.9
is a point estimate from 585 pairs.

It ran on a cloud container beside the branch's test and sabotage runs. A
fixed-node game between deterministic engines is decided by the openings and
the budgets, so that is permitted by CLAUDE.md. The run was supervised by the
session throughout and was not interrupted.

### Item 5b — principal variation search at interior nodes — **pass**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 437 | games 874 | candidate W-D-L 350-246-278
pent [41, 12, 295, 12, 77] | llr +3.087 | score 54.12% (elo +28.7 est)
```

| | |
|---|---|
| candidate | `8087f78` |
| baseline | `1ed00e9` |
| `bench` | candidate 231 423, baseline 232 082 — both read off the binaries that played, before the run |
| control | `--nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3 |
| openings | `openings-v3.sfen`, seed 1, 437 distinct openings for 437 pairs |
| endings | 624 checkmates, 240 千日手, 6 at the 512-ply move limit, **4 入玉宣言** |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit — including the LLR, where the
recomputation over all 437 pairs and the decision that stopped the run are the
same number.

⚠️ **The first declarations to appear in a gate.** #72 put 入玉宣言 at the
search root in E2 and nothing had yet reached one under match conditions. Four
in 874 games is what the feature is worth here, and #74 is the reason it is not
more: the search cannot see a declaration it has not already arrived at.

⚠️ **The measurement this entry cannot make is the one the patch is about.**
The same two builds were played over the first 300 lines of `openings-v3` at a
fixed depth and agreed on **every bestmove and every score**; only the tail of
the published line moved, on 9 of 300. So at a fixed depth this changes nothing,
and the +28.7 is the scout spending a fixed *node* budget deeper. A fixed-depth
gate would have measured zero.

⚠️ **What a pass says: the true difference is positive at α = 0.05.** The +28.7
is a point estimate from 437 pairs.

⚠️ **The 95% power the bounds are chosen for is the untruncated property, and
this gate was truncated** — `--max-pairs 3000`, which `openings-v3` also caps it
at. Simulating this run's own pentanomial shape, re-centred on φ(+10), under the
harness's decision rule: **0.802 accept at the cap against 0.953 uncapped**, with
15.4% of runs ending undecided. **α is untouched** — 0.044 at a true difference
of zero — which is why a pass still means what it says and why no re-measurement
is owed. What the cap costs is the reading of a *non*-pass. ⚠️ The phrase is this
file's recurring formula; the two entries below it were run under the same kind
of ceiling and say 95% without one.

**An earlier attempt was reaped at 49 pairs**, undecided at +0.457, when the
process was launched outside the session's own supervision and the container
reclaimed it while the session was idle. It is not a separate result: all 98 of
its games appear in the run above with the same opening, colour, result, end
reason, ply count **and move list**, none mismatching, so nothing is recorded
twice. ⚠️ **They are not a prefix**, which is the word an earlier draft of this
entry used: the reaped run finished pairs 0–47 and 49, and pair 48 was still in
flight when the container took it. Under `--concurrency` the pairs are a race,
so an interrupted run is a *subset* of the schedule and only happens to look
like an initial segment.

### Item 5 — late move reductions for quiet moves — **pass**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 119 | games 238 | candidate W-D-L 119-66-53
pent [5, 2, 72, 2, 38] | llr +3.074 | score 63.87% (elo +98.9 est)
```

| | |
|---|---|
| candidate | `923972c`, replayed by a rebase as `a80bcf5` |
| baseline | `eb58a6f` |
| `bench` | candidate 232 082, baseline 272 244 — both read off the binaries that played, before the run |
| control | `--nodes 300000`, elo0 = 0 / elo1 = 10, α = β = 0.05, concurrency 4 |
| openings | `openings-v3.sfen`, seed 1, 119 distinct openings for 119 pairs |
| endings | 172 checkmates, 66 千日手, none at the 512-ply move limit |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit. The two revs differ only in
`crates/xtask`, which is the harness rather than a player: the rebase carried
the branch over the working-gate change, and the engine crates are identical
between them.

⚠️ **The file predicted the opposite of this, twice.** Step 3's entry closes
with "E1's later items are the smaller ones", and the gate argument repeats it.
Item 5 is the largest effect E1 has measured after step 1, and it crossed in
**119 pairs** against 763 for step 2, 1937 for step 3 and 1857 for the
calibration. The ordering of the remaining items by size is not known, and
saying it is has now been wrong once.

**60.5% of pairs were even** — 72 of 119, against 77% at step 3 and 78.2% at
the calibration. Nothing about the opening set changed; a large effect is what
makes pairs decisive, which is the same quantity #65 proposes to buy from the
openings instead.

⚠️ **No game reached the move limit**, where step 3 had 35 in 3874 and the
calibration 25 in 3714. 238 games is too few to read that as a property of the
patch.

The bound was crossed and stayed crossed: first at +2.963 as the 116th pair
landed, then +3.039, +3.057, +3.074. ⚠️ Unlike step 3 and the calibration, the
recomputation over all 119 pairs agrees with the decision that stopped the run
— which is the outcome those entries warned is not guaranteed, not a change in
what is guaranteed.

⚠️ **What a pass says: the true difference is positive at α = 0.05, and the
gate had 95% power at +10.** The +98.9 is a point estimate from 119 pairs; it
pins the sign firmly and the size loosely.

### The working-gate calibration — step 3 re-measured at (0, 10) / 300 000 nodes — **pass**

H1 accepted at elo0 = 0 / elo1 = 10.

```
pairs 1857 | games 3714 | candidate W-D-L 1435-938-1341
pent [158, 20, 1453, 22, 204] | llr +2.919 | score 51.27% (elo +8.8 est)
```

| | |
|---|---|
| candidate | `4b49de5` |
| baseline | `a8ce924` |
| `bench` | candidate 272 244, baseline 276 470 — both read off the binaries that played, before the run |
| control | `--nodes 300000 --gain` (elo0 = 0 / elo1 = 10), α = β = 0.05, concurrency 3 |
| openings | `openings-v3.sfen`, seed 1, 1857 distinct openings for 1857 pairs |
| endings | 2776 checkmates, 913 千日手, 25 at the 512-ply move limit |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree to the digit.

**What this entry is.** The first run of the working gate CLAUDE.md now
prescribes, played on the same two binaries as the step 3 entry below — the
same feature, under the new control. It does not revisit that verdict; it
answers whether the 300 000-node regime preserves what the 1 M regime
measured, on the smallest effect E1 has landed. It does.

⚠️ **What a pass says under the widened gate: the true difference is positive
at α = 0.05, and the gate had 95% power at +10.** The +8.8 point estimate sits
below elo1, which a pass permits — "at least elo1" was never the guarantee,
only the simple-vs-simple idealisation of it.

⚠️ **The final LLR sits below the bound the run stopped on.** The bound was
crossed at +2.994 with three pairs in flight; two landed even and one a
loss-draw, and the recomputation over all 1857 pairs reads +2.919. Step 3's
entry warned that the recomputation need not agree with the stopping decision;
this is the run where it did not. The verdict is the decision that stopped the
run.

⚠️ **The cheaper game is the whole saving — the effect did not get easier to
see.** 78.2% of pairs were even against 76.7% at 1 M, 千日手 24.6% of games
against 26.0%, and the pair count barely moved (1857 against 1937): with elo1
at the effect's own size, the bounds bought little here and were not expected
to — an effect at the gate's own bound is the grind case at any gate that
resolves it. What fell was the cost of each pair.

千日手 games are the short ones at this budget — median 41 plies against 131
for a checkmate — so an adjudication rule aimed at repetition games would save
nothing here; the 25 move-limit games are where the long tail lives.

### Step 3 — history for quiet moves, indexed by (side, kind, destination) — **pass**

H1 accepted at elo0 = 0 / elo1 = 5.

```
pairs 1937 | games 3874 | candidate W-D-L 1473-1041-1360
pent [168, 27, 1485, 38, 219] | llr +2.954 | score 51.46% (elo +10.1 est)
```

| | |
|---|---|
| candidate | `4b49de5` |
| baseline | `a8ce924` |
| `bench` | candidate 272 244, baseline 276 470 — both read off the binaries that played |
| control | `--nodes 1000000 --gain`, α = β = 0.05, concurrency 4 |
| openings | `openings-v3.sfen`, seed 1, 1937 distinct openings for 1937 pairs |
| endings | 2833 checkmates, 1006 千日手, 35 at the 512-ply move limit |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary, and agree with it to the digit.

⚠️ **The bound was crossed and then uncrossed before the run stopped.** Over
the last six pairs to land the LLR read +2.933, +3.003, +2.926, +2.891 and
+2.954 — above the bound, below it twice, then above. The verdict is the
decision that stopped the run, not a recomputation, and the same recomputation
over all 1937 pairs happens to agree here. ⚠️ **It need not have.**

⚠️ **A +5 gate on a +10 effect is the expensive case.** Step 2 crossed in 763
pairs on a candidate whose point estimate was +29.9; this one needed 1937 for
+10.1, and 1485 of those pairs — 77% — were even. The pair count a gate needs
grows as the effect approaches its bound, and E1's later items are the smaller
ones.

⚠️ **What it says is that the true difference is at least 5 elo at α = 0.05.**
The +10.1 is a point estimate and is not the claim.

A first attempt was interrupted at 1560 pairs, undecided at +1.157, when the
machine running it restarted. It is not a separate result: every one of those
1560 pairs appears in the run above with the same opening and the same two
game results, none mismatching, so they are a prefix of these 1937 and nothing
is recorded twice.

⚠️ **The games replayed; the order they landed in did not.** Under
`--concurrency` the pairs are a race, and the two runs completed the same pairs
in different orders — so the running LLR the harness prints is order-dependent
even though the games are not. Two runs of one seed can therefore stop at
different pair counts, and the count is a condition of the verdict rather than
a property of the patch.

### Step 2 — killers, and the `Stack` the second per-ply field earns — **pass**

H1 accepted at elo0 = 0 / elo1 = 5.

```
pairs 763 | games 1526 | candidate W-D-L 622-413-491
pent [73, 23, 507, 20, 140] | llr +3.021 | score 54.29% (elo +29.9 est)
```

| | |
|---|---|
| candidate | built from `981ad27` |
| baseline | `060a197` |
| `bench` | candidate 276 470, baseline 474 941 — both read off the binaries that played |
| control | `--nodes 1000000 --gain`, α = β = 0.05, concurrency 3 |
| openings | `openings-v3.sfen`, seed 1, 763 distinct openings for 763 pairs |
| endings | 1113 checkmates, 397 千日手, 16 at the 512-ply move limit |

The counts above were recomputed from `run.jsonl` rather than read off the
harness's summary.

⚠️ **Sixteen games ended at the move limit rather than at a result.** The
harness does not count those as abnormal — its tally is for a seat that broke
the protocol, hung or died, and there were none of those — but step 1's
eighteen-game run reached the limit no times, and a limit game is a pair the
openings did not decide.

⚠️ **What it says is that the true difference is at least 5 elo at α = 0.05.**
The +29.9 is a point estimate; unlike step 1's +492 from nine pairs, 763 pairs
pin it reasonably well, but the estimate is still not the claim.

**The two E1 verdicts are the same word and not the same size.** Step 1 crossed
the bound in nine pairs; this took 763, for a gain two orders smaller. The patch
that cut `bench` to 0.56× is worth about a thirtieth of the one that cut it to
0.11×, which is what "node count is not an instrument for strength" costs when
it is ignored.

⚠️ **The early trend predicted the wrong verdict.** The LLR read +0.175 at 19
pairs, +0.001 at 67 and **−0.012 at 93** before climbing to the upper bound.
Anyone watching a run in progress should read it as undecided, not as trending.

The binary that played is one commit behind the branch head. The difference in
the engine is a single line — `Stack::default()` giving the per-ply line a
capacity of zero, restored to `Vec::with_capacity` — plus test and doc changes.
Rather than argue it changes nothing, twenty pairs were replayed at the same
seed with a build of `c6d6c68`: all forty games match the recorded run on
opening, colour, result, end reason, ply count **and every move played**. ⚠️
That is evidence of identical behaviour on this workload, not a second
independent measurement of the gain.

### Step 1 — MVV-LVA for captures, promotion-aware — **pass**

H1 accepted at elo0 = 0 / elo1 = 5.

```
pairs 9 | games 18 | candidate W-D-L 16-2-0
pent [0, 0, 0, 2, 7] | llr +2.643 | score 94.44% (elo +492.2 est)
```

| | |
|---|---|
| candidate | `1aab003`, review fixes in `4cc159b`, merged as `060a197` |
| baseline | `ddab7d1` |
| `bench` | candidate 474 941, before and after the review fixes — ⚠️ the baseline's was not recorded, and is re-derived by building `ddab7d1` |
| control | `--nodes 1000000 --gain`, α = β = 0.05 |
| openings | `openings-v3.sfen`, seed 1, nine distinct openings for nine pairs |
| abnormal | none: sixteen checkmates and two 千日手 |

The bound was crossed at +3.917 while the final pair was still in flight; it
landed afterwards, and the LLR is not monotone over the accumulated counts. The
verdict is the decision that stopped the run, not a recomputation.

⚠️ **What it says is that the true difference is at least 5 elo at α = 0.05. It
does not say the difference is 492** — that is a point estimate from nine pairs,
which pins nothing but the sign.

Re-run against the rebuilt binary after the review fixes: game-for-game
identical on opening, colour, result, end reason and ply count. That confirms
the fixes changed no behaviour; it is not independent evidence about the size of
the gain, because both runs share a seed.

## E0 — baseline

### The retroactive non-regression audit — **pass**

The finished E0 is not a regression against the step-3b engine. H1 accepted at
elo0 = −5 / elo1 = 0.

```
pairs 697 | games 1394 | candidate W-D-L 487-428-479
pent [7, 35, 599, 55, 1] | llr +2.967 | score 50.29% (elo +2.0 est)
```

| | |
|---|---|
| candidate | the finished E0 |
| baseline | the step-3b engine |
| control | `--nodes 1000000 --non-regression`, α = β = 0.05 |
| openings | `openings-v3.sfen`, 697 distinct openings for 697 pairs |
| abnormal | none |

The harness's own numbers were recomputed independently from `run.jsonl` and
agree to four decimals.

⚠️ **Neither engine is recorded by rev, and neither `bench` fingerprint was
kept.** This entry is as precise as its source allows; the fields above exist so
that the next one is better.

Two limits on what the verdict covers:

- **Step 5b's time management is not in it, and cannot be** — under `--nodes`
  the engine derives no deadline. The clock gate below is what covers that.
- **The relief narrowing is not fully inert even at 1 M nodes.** In about
  0.016% of moves the baseline's whole first iteration exceeds the budget and it
  plays on where the candidate stops; baseline moves over 10× the median: 9,
  candidate: 1. The residual favours the baseline, so a pass is the conservative
  direction.

### The fifty-game clock gate — **pass**

50 games under a real clock, 200 ms byoyomi. **Zero flag falls**, with both
engines searching to depth 7.

⚠️ **The main time is recorded two ways and they disagree** — 30 s where the
audit reports this gate, 300 s where a later measurement quotes the same run by
its flags (`--time-ms 300000 --byoyomi-ms 200`, 4 844 clocked moves). One of the
two is wrong and the run itself is gone. Re-derive it before quoting it.

The same run also measured what a clocked game costs at its start, and that is
kept here rather than only in the defect it opened, because re-deriving it means
playing the fifty games again: the first move of a game overshoots the byoyomi
by a median of 14.3 ms against 0.134 ms for every other move, and is the worst
move of its game in 27 of the 50. ⚠️ **Whichever fix is chosen, this
distribution is the instrument** — the first move has to collapse onto the
median of the rest.

### Rejected — the audit's first attempt

Not a result. 2146 pairs played over `openings-v2.sfen`'s 256 lines, so laps
2–9 replayed the first move for move. The pentanomial LLR sizes evidence by the
pair count and cannot see a replay, so the run reported **+3.0199 against a
±2.9444 bound** — a decision — where the 256 distinct observations carried
**+0.3109**, a tenth of the way to one.

⚠️ **This is why a fixed-node run may not outrun its opening set**, and why
`openings-v3.sfen` exists. The harness refuses the shape now, so the same
mistake cannot be made twice by accident — but the number above is the reason
the check is there, and it is the kind of number that reads like a pass.
