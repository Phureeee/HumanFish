# Native UCI reference

These settings apply to the compiled engine. The separate Python proxy retains the earlier heuristic policy.

| Option | Type | Default | Description |
|---|---|---|---|
| `HumanMode` | check | `true` | Enable HumanFish selection (`false` = pure Stockfish baseline) |
| `HumanElo` | spin (`1000`–`2800`) | `1500` | Rating interactions with evaluation gaps, rank and move features |
| `HumanFear` | spin (`0`–`200`) | `45` | Fear coefficient multiplier relative to 45 |
| `HumanNatural` | spin (`0`–`200`) | `55` | Move-feature multiplier relative to 55 |
| `HumanTemp` | spin (`0`–`200`) | `0` | Softmax temperature (`0` = deterministic argmax) |
| `HumanMultiPV` | spin (`1`–`20`) | `16` | Internal root candidate pool size when `HumanMode=true` |
| `HumanTrace` | check | `false` | Emit candidate features for training and replay |
| `HumanSeed` | spin (`0`–`2^31-1`) | `0` | PRNG seed (`0` = wall-clock, `>0` = reproducible) |

## Run one prediction

Start `bin/humanfish` and enter each command in order. Wait for `uciok` after `uci`, `readyok` after `isready` and `bestmove` after `go`.

```text
uci
setoption name Threads value 1
setoption name HumanElo value 1800
setoption name HumanTemp value 0
ucinewgame
isready
position startpos moves e2e4 e7e5
go depth 8
quit
```

The tested AVX2 build predicts `bestmove g1f3` (Nf3). Supplying the history lets the model use the preceding move. Start a new game for each independent prediction. The benchmark reads the engine's final `bestmove`. To inspect the ranking, enable `HumanTrace` and score each candidate as in [v4_eval.py](../scripts/v4_eval.py). Root search order can differ from the model ranking.
