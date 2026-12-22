# 数弈 engine protocol — version 2

This file is the **only** contract between a front end and the engine. They are
separate programs, built separately, released separately, and may live in
different projects or be written in different languages. Nothing is linked.

```
front end (shuyi.exe)                engine (shuyi_engine.exe)
   owns the game state   -- commands -->   owns the computation
   draws the board       <-- info / =  --   keeps a search tree for one position
```

The engine is a headless service: it answers “what are the candidate moves and
what are they worth for this position”. It never owns a game record.

## 1. Transport

* One process, started once, kept alive for the whole session.
* Commands go to **stdin**, one per line, UTF-8, `\n` terminated.
* The engine writes to **stdout**, one message per line, flushed immediately.
* Blank lines and lines starting with `#` are ignored.
* Concurrent searches are not part of the protocol: sending a command that needs
  the engine stops the running search first.

## 2. Framing

Three kinds of line leave the engine:

| Line | Meaning |
|---|---|
| `= <text>` | the command succeeded (the final reply) |
| `? <text>` | the command failed; `<text>` says why |
| `info <json>` | an asynchronous analysis snapshot |

`analyze` starts a search and streams `info` lines at a fixed interval; its
**final** reply is `= done …` when the visit budget ran out, `= stopped` when a
`stop` ended it. Exactly one final reply is sent per command.

`genmove` also streams `info` while it thinks, and its final reply is the move:
`= <cell> <number>` or `= pass`.

### Optional command ids

A command may start with an integer id; every line belonging to it repeats the
id:

```
7 analyze red 512
7 info {"visits":64,...}
7 = done visits=512 proven=0 elapsed_ms=2103
```

Without an id nothing is prefixed (the simplest front end). With ids a front end
can pipeline: replies that arrive out of order stay attributable. A late
`= stopped` from an interrupted analysis is then unambiguous.

## 3. Commands

| Command | Reply | Notes |
|---|---|---|
| `protocol_version` | `2` | |
| `name` | `ShuyiEngine` | |
| `version` | e.g. `0.3.0` | |
| `list_commands` | space separated names | |
| `capabilities` | `engine=shuyi_engine proto=2 cuda=0\|1 backend=cpu\|cuda rulesets=classic,blocking,nopass visits=1 stream=1 json=1 model=0\|1 a_input=0\|1 ownership=0\|1` | probe before choosing a binary; optional keys `display=search`, `modes=…`, `mode=…`, `stateless=1` are described below |
| `boardsize <n>` | empty | only 9 is accepted; anything else is an error |
| `ruleset [classic\|blocking\|nopass]` | the active rule set | only before the first move; `nopass` is the product default |
| `clear_board` | empty | resets the position and the tree |
| `play <red\|black> <a1..i9> <1..9>` | empty | the front end owns the game; an illegal move is an error |
| `play <red\|black> pass` | empty | only legal when the side has no placement |
| `genmove <red\|black> [visits]` | `a1 5` or `pass` | `visits` is the total the position should hold |
| `analyze <red\|black> [visits] [interval <ms>]` | `done …` / `stopped` | streams `info`; `visits` is the total the position should hold, `0` = no limit |
| `report` | `done visits=N` | the analysis the tree already holds for this position, published without a simulation; `visits=0` when it holds none |
| `stop` | `stopped` | ends a running search; the tree is kept |
| `set_engine <random\|mcts\|mcts_nn>` | the name | rebuilds the search, keeps the position |
| `set_mode <name>` | the name | a mode of a traditional engine (`v0`, `v4`, `v4e`, `v5` for `shuyi_prob`); unknown names are an error. Rebuilds the search, keeps the position |
| `set_backend <cpu\|cuda\|auto>` | the backend actually used | `cuda` fails on a CPU build |
| `set_model <path>` | the path, plus `(no A input: v3 model)` when the file predates A conditioning | validated and rule-set checked before use |
| `set_visits <n>` | `n` or `off` | default budget only; does not touch the tree |
| `set_time <ms>` | `ms` | clock budget, used only when no visit budget applies |
| `set_a <value>` | the value | score offset added to Red's raw score. With a v4 model it is also an input to the network: the *value* head is trained against a sampled A, so its win rate answers for this A. The *score* head is trained on the raw margin and cannot see the difference, so the search adds this offset to its prediction before publishing `score` |
| `set_ownership <0\|1>` | `on` / `off` | publish per-cell ownership with every analysis object (see `ownership`). A display switch, not a search setting: it changes what an analysis says, never how a move is chosen, so the tree is kept |
| `set_hover <a1..i9> <1..9>` or `set_hover none` | the move, or `none` | the move the pointer is on. Every later analysis can carry its map (`hover`, `hover_ownership`) and every legal number at that cell (`hover_moves`). The number list is independent of `set_ownership`. Not a read: the engine records the move and keeps searching, which is what lets a hover work during an analysis |
| `bench [visits]` | `visits=… time_ms=… visits_per_second=…` | throughput probe |
| `selfplay <games> [visits]` | `games=… red=… black=… draw=…` | sanity check of a model |
| `quit` | empty, then exit | |

### Visit budgets

A visit is the unit that is comparable across machines:

* MCTS / MCTS+NN: one visit is one simulation (one network evaluation).
* alpha-beta: one visit is one node (one position evaluation).

`set_visits N` sets the default. `analyze`/`genmove` may carry their own budget.
A budget is the **total the position should hold**, not the number of simulations
this call may add: the tree belongs to the position, so `analyze 1000` on a
position that already inherited 300 visits spends 700 and stops at 1000, and the
same command on a tree that already holds 1000 answers at once with no
simulation — a front end that walks a record asks for 1000 at every point and
gets 1000 at every point. `visits 0` means “no budget”: for an analysis the
search runs until `stop`, for a move the clock applies instead (a move must come
back eventually). There is no tree-size cap and no hidden stopping rule: a search
ends on its budget, its clock, or `stop`. Progressive exact solving shares that
same request lifetime; in particular, `genmove` returns immediately when its
visit budget is reached and never drains a separate endgame allowance first.

### Streaming

`analyze … interval 100` publishes a snapshot at most every 100 ms (default
100 ms, allowed 1–60000). The interval is a reporting rate, **not** a limit: a
slow machine streams fewer updates, it does not search less. Always one final
snapshot is sent, followed by the final reply.

Extending an analysis: the tree belongs to the position, so a second `analyze`
on the same position continues it. `set_visits` does not reset it; `play`,
`clear_board`, `ruleset`, `set_a`, `set_engine`, `set_backend` and `set_model`
rebuild it because the search itself changed.

### Looking at the tree without searching

`report` publishes what the tree already holds for the position on the board —
the same `info` line an `analyze` would send at that moment — and spends no
visit. It exists because a budget is a total: `analyze 500` on a tree that holds
100 visits searches 400 more, which is what a search wants and the opposite of
what a front end wants when it only shows what a `play` carried into the child.
`analyze` also has no way to say “whatever is there” — the number it is handed is
a number to reach. `report` answers `done visits=0` and sends no `info` when the
tree holds nothing for this position (a rebuilt tree, or an engine whose tree
cannot be read); a front end must keep whatever numbers it already had.

## 4. The analysis object

`info` carries one JSON object per line. Every field is optional except
`engine`, `visits` and `best`; a front end must ignore fields it does not know.

```json
{
  "engine": "mcts_nn",
  "turn": "red",
  "backend": "cuda",
  "nn": "b4c32-s34760-d470705.bin",
  "a_input": 1,
  "visits": 512,
  "nodes": 984,
  "depth": 0,
  "proven": false,
  "winrate": 0.5312,
  "has_score": true,
  "score": 1.234,
  "value_uncertainty": 0.084,
  "best": "e5:3",
  "elapsed_ms": 412,
  "pv": ["e5:3", "d4:1"],
  "ownership": [0.82, -0.35, 0.0, ...],
  "moves": [
    {"move": "e5:3", "winrate": 0.5312, "visits": 210, "score": 1.234}
  ],
  "cells": [
    {"cell": "e5", "number": 3, "winrate": 0.5312, "visits": 210, "score": 1.234,
     "has_score": true, "proven": false, "move_count": 3, "proven_count": 1,
     "pv": ["e5:3", "d4:1"],
     "numbers": [
       {"number": 1, "has_data": true, "proven": true, "winrate": 0.0, "visits": 0,
        "score": -4.0, "has_score": true},
       {"number": 3, "has_data": true, "proven": false, "winrate": 0.5312, "visits": 210,
        "score": 1.234, "has_score": true},
       {"number": 7, "has_data": false, "proven": false, "winrate": 0.5, "visits": 0,
        "score": 0.0, "has_score": false}
     ]},
    {"cell": "a1", "number": 1, "winrate": 0.0, "visits": 7, "score": -12.0,
     "has_score": true, "proven": true, "move_count": 1, "proven_count": 1}
  ],
  "hover": "e5:3",
  "hover_moves": [
    {"number": 1, "has_data": true, "proven": true, "winrate": 0.0, "visits": 0,
     "score": -4.0, "has_score": true},
    {"number": 3, "has_data": true, "proven": false, "winrate": 0.5312, "visits": 210,
     "score": 1.234, "has_score": true},
    {"number": 7, "has_data": false, "proven": false, "winrate": 0.5, "visits": 0,
     "score": 0.0, "has_score": false}
  ]
}
```

| Field | Meaning |
|---|---|
| `engine` | `random`, `mcts`, `mcts_nn` or `shuyi_prob` |
| `mode` | the traditional engine's own mode (`v0`, `v4`, `v4e`, `v5`); absent for engines without one |
| `turn` | side to move for this analysis (`red`/`black`); all values are from its point of view |
| `backend` | which forward actually ran: `cpu` or `cuda` |
| `nn` | network name, empty without one |
| `a_input` | `1` when the loaded network takes A as an input, `0` when it cannot see it: a front end that offers an A control must say which |
| `visits`, `nodes` | search effort |
| `proven` | the position's result is solved: win rate and best move are game-theoretic values; `score` is exact when `has_score` is true, and a proven result without a final margin has no score rather than a sampled network value |
| `winrate` | win probability for the side to move, `[0,1]` |
| `value_uncertainty` | Optional estimated standard error of the reported win probability. Uses the chosen move's weighted search samples, effective sample size `(sum w)^2 / sum(w^2)`, and a variance prior for small samples. Absent for solved results or when the move lacks search samples. |
| `has_score` | `score` is real (terminal result or a trained score head) |
| `score` | expected final score, points, side-to-move perspective, includes the A value |
| `best` | `cell:number`, or `none` |
| `pv` | principal variation, compact move tokens |
| `moves` | candidate moves, best first |
| `cells` | one entry per board cell with data; the UI draws these |
| `cells[].proven` | this move's subtree result is solved: `winrate` is exact; when `has_score` is true, `score` is the exact minimax margin. A proven win/loss without a final margin carries `has_score: false`, never a sampled network score |
| `cells[].move_count`, `cells[].proven_count` | number of legal numbers at this cell and how many are exact. `0 < proven_count < move_count` is a partially solved cell; equality means its displayed recommendation is the best exact number. Zero/absent means an older engine did not publish counts |
| `cells[].has_score` | this cell's `score` is real. For a solved cell it is the **exact margin**; for an estimate it is an average over the visits that carried a score. `false` means "no score for this cell", which a front end must render as `--`, never as `0` |
| `cells[].pv` | the line this move leads to, this move first, in this cell's own coordinates. Empty when the move was never searched. A solved position has no tree but still carries one: the solver's own optimal play after that move |
| `cells[].numbers` | every legal number at this cell, whether or not the search visited it: one entry per number, the same fields as a `hover_moves` entry. Present on every published cell of every snapshot (stream and `report`, solved positions included). A front end draws its Ctrl-hover number table from this list in the analysis it already caches; it needs no per-hover question. `has_data: false` is a legal but unvisited number; display `--`, never its placeholder fields |
| `hover` | the move `hover_ownership` and `hover_moves` answer for, in `cell:number` form (`none` is never sent: the field is absent when nothing is hovered) |
| `hover_ownership` | the same 81 numbers for the position **after** `hover` (see below) |
| `hover_moves` | every legal number at `hover`'s cell, not only the single recommendation in `cells`. Each entry has `number`, `has_data`, `proven`, `winrate`, `visits`, `score` and `has_score`. `has_data: false` is a legal but unvisited number: display `--`, not the placeholder numeric fields. Exact entries use the same proof/score rules as `cells`. It is the same list that cell's `numbers` entry carries, kept for a front end that only caches the hovered cell |
| `ownership` | per-cell ownership: exactly 81 numbers in the engine's own cell order (index = 9 · (rank − 1) + file − 1, so entry 0 is `a1`; the cell of entry *i* is the one `cells[].cell` names). Each is the expected final score of that cell from the side to move: **+1** the side to move controls it, **−1** the opponent does, **0** neutral. The 81 values sum to the expected final score of the position, before the A term -- from the side to move, and over the moves the search kept rather than along the single line `score` reports |

### Search-only engines

`winrate`, `moves`, `cells`, `ownership` and `hover_ownership` are MCTS fields.
A depth-first alpha-beta search has no tree and no per-cell value, so an engine may
omit all of them.  It must then put `display=search` in `capabilities`, and its
analysis carries exactly what it knows:

```json
{
  "engine": "shuyi_prob",
  "mode": "v4",
  "turn": "red",
  "backend": "cpu",
  "visits": 1500,
  "nodes": 1500,
  "depth": 4,
  "proven": false,
  "has_score": true,
  "score": 1.636,
  "best": "b2:9",
  "elapsed_ms": 18,
  "pv": ["b2:9", "f4:1", "g3:2", "d3:1"]
}
```

A front end must not derive a win rate from `score`, invent a candidate list from
`pv`, or draw a cell for every legal move: those are different questions, and the
engine did not answer them.  `display=search` is the signal to draw the search's
own panel (best move, PV, nodes, depth, score) instead of an empty MCTS panel.
`modes=` lists the modes `set_mode` accepts and `mode=` is the active one.

A search-only engine may also report `stateless=1`: each `analyze` starts from
nothing, so a `visits` budget is a cap for **that call**, not a total the position
holds.  `report` then answers only for the last completed search on the current
position, and `done visits=0` means there is no cached result.  A front end that
extends an analysis by asking for a larger total must not assume the old nodes are
still in a tree.

`ownership` is a *search* result, like `winrate` and `score`, and it moves with the
search: every node keeps the map its own evaluation produced, and the published
map is the average of a node's children over the visits that went through each
edge, recursively -- the same weighting that turns the children's values into the
number in `score`. A node the search never expanded answers with the network's own
map for that position, so the field is there before the first visit and for moves
nobody looked at; a *finished* position answers with the board itself. The sum of
the map is an expectation over that visit distribution, so it equals `score` minus
the A term when the search has one line to weigh (a solved position, or a single
root move) and otherwise also weighs the moves the search rejected -- `score` is
the number of the line it would play, this row is the average over the ones it
considered. It is sent only when the front
end turned `set_ownership` on and the loaded network carries the head
(`capabilities` reports `ownership=1`); a front end must read a missing field as
"no map", never as a board of zeros. The ownership head is a convolution on the
trunk every node evaluation already computes, so a search that draws this map
costs what a search without it costs; only a position with no tree to read (the
first report on a fresh position, a hover over a move nobody played) pays one
forward of its own.

A **solved** position is answered by the solver instead: its value is exact, so
the final board is a fact rather than a forecast, and there is more than one of
them whenever several moves tie at the best score. The map is then the average
over those optimal continuations, each optimal move taken with equal probability,
so the 81 values still sum to the exact margin (before A) and every cell is a
probability-weighted average of +1/0/−1. When that walk is too wide (a position
where nearly every move is equally best) the engine takes one optimal line and
says so only in the numbers: the sum is still exact, the split between cells may
be one game rather than the distribution. A finished game is solved by
definition, and its map is the board itself.

`hover` / `hover_ownership` answer the same question one move ahead, in the frame
of the position the move is played **from**: +1 means the side to move *here* is
expected to control the cell at the end, so a front end can paint it on the board
it is looking at without flipping signs. They are sent only after `set_hover`, only
while `set_ownership` is on, and only when the engine has an answer: a child that
is finished or solvable is answered by the solver, a child the search has already
reached by that node's own map -- the board and the pointer then agree -- and a
move that was never searched by the network's head. A move the search never
searched itself is still answered when it is the mirror image of one it did: a
symmetry of the position makes the two the same game, so the search keeps one of
them and the map is the kept node's, rotated back onto this board -- the same rule
`cells` uses, which is why every mark the board draws answers a hover. `hover`
names the move the map belongs to, because the pointer may have moved on by the
time the analysis is published; a front end must compare it with the mark it is
drawing.

The engine puts the map in whatever it publishes next: every `info` line during a
search, and the answer to `report`. An idle engine publishes nothing by itself, so
a front end that wants the map of a mark right now sends `set_hover` and then
`report`; a running search needs only the `set_hover`, and the map arrives with
the next update. That is the whole reason the command exists: the alternative --
asking for one map -- has to stop a search to read its tree.

`hover_moves` rides on the same stream or idle `report`, but does not require
`set_ownership`. It supports the window's Ctrl-hover number table: solved numbers
show their exact result, visited unsolved numbers their current MCTS estimate, and
unvisited legal numbers remain present with `has_data: false`. It is transient
pointer state and is not saved in a game record. Ordinary hover still uses the
single `cells` recommendation and its `pv`; neither field changes move ranking.

`cells[].pv` is what a front end shows when the user points at a mark: each step
follows the move the engine ranks first, and that ranking is one rule for the
move list, the line and `best` alike. A proof is a value, not a rank: a solved
move that is at least as good as the best estimate comes first (ordered by its
exact number), the estimates follow by the visits the search spent, and solved
moves that are worse than a better estimate come last -- a solved *loss* is
certain, not good. The first row of the list, the first move of the line and the
move the engine plays therefore cannot disagree.

A solved position has no tree for that line to come from, so the engine walks its
own answer instead: the first move is the cell's (whatever it is worth) and the
rest is optimal play after it, to the end of the game. The whole set is budgeted
(`kSolvedLineNodes` / `kSolvedLineTimeMs` in `mcts.cpp`), so a position where every
move is equally best may publish shorter lines -- truncated, never wrong.

The field is additive: a v2 engine built before it existed omits `pv`, and a front
end must read that as "no line to draw" rather than as an error. A UI that shows
the line therefore has to ship with an engine new enough to send it.

A solved cell's `score` is the exact margin even when the network has no score
head: the line ends in a terminal value, so a move that loses by 12 reports
`-12`, not the sampled `0` that the same position used to report. A front end
that sorts solved moves by win rate alone cannot tell `-2` from `-12`; the
margin is the number to show.

A cell that is not in `cells` has no analysis. Nothing in this object is derived
by the front end: if `has_score` is false there is no score, and the front end
shows nothing rather than inventing one.

**Presence is the flag, `visits` is not.** The exact endgame solver answers a
position in the last few plies with a full minimax and runs no simulation at all,
so its analysis has `visits: 0` and every cell in it has `visits: 0` — while
carrying `proven: true` and an exact `score`. A front end that reads "no visits"
as "no data" throws the solved position away and leaves the board blank in exactly
the phase where the numbers are certain; the window did that until it was fixed.
Rank and draw a cell by `proven`/`has_score`, and treat a *missing* cell — not a
zero visit count — as "not analysed". The window draws every cell with at least one
visit, without a top-N, win-rate-window or relative-visit filter; ranking affects
order and colour only. A proven cell without `has_score` is a
win/loss whose exact margin is not solved yet; a front end must not substitute a
sampled network score for it.

## 5. Errors and the no-fallback rule

Every command either does what it says or fails with `?`.

* A wrong board size, an unknown command, a bad argument: `?`.
* `set_backend cuda` on a CPU build: `?`. With `auto` the engine uses the GPU when
  it works and reports `cpu` in the reply and in every analysis object.
* `set_model` refuses a network trained for an incompatible rule set.  A
  blocking-trained model is accepted under `nopass` (every nopass game is a
  blocking game up to its earlier end) and the reply says so; the reverse is
  refused.  It also refuses a
  model file whose shape it cannot read (a v4 file in a v3-only engine is an
  error, not a silently truncated load).
* `genmove`/`analyze` refuse to run when the selected engine cannot run (for
  example `mcts_nn` without a model).
* If the search cannot produce a move, the reply is `?`, never a made-up move.

A front end may not substitute a local search, a heuristic move or an old
analysis for a failed command. It shows the error.

## 6. Versioning

The major version is in `capabilities` (`proto=2`) and `protocol_version`.
A front end that needs version 2 must refuse an engine that reports anything
else, with a message naming both versions. Additive JSON fields do not change the
version; a changed meaning, framing or command does.

## 7. Conformance tests

`protocol/tests/` contains a dependency-free client and two tests that only use
this document:

```
python protocol/tests/protocol_smoke.py  <engine.exe> [model.bin]
python protocol/tests/visit_budget_smoke.py <engine.exe> [model.bin]
python protocol/tests/a_response.py      <engine.exe> <model.bin>   # manual
```

They run as part of `ctest` and are the acceptance test for any engine — this one
or one written elsewhere. `a_response.py` is manual (it needs a trained v4
network): it asserts that a model reporting `a_input=1` moves its win rate with A,
and that a v3 model (`a_input=0`) does not.
