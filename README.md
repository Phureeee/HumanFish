<img align="right" src="assets/humanfish.png" width="112" height="112" alt="HumanFish chess knight with a fin and a forked tail">

# HumanFish

**How well can a chess engine predict the next move a human will play?** HumanFish learns to rank Stockfish's candidate moves from rated Lichess games. The native engine runs locally and accepts a position history and a target rating through the Universal Chess Interface (UCI).

[Verify results](#verify-the-results) · [Run the engine](#run-the-engine) · [Reproduce the study](benchmarks/v4.md) · [Predictions](benchmarks/march.csv) · [Contribute](CONTRIBUTING.md) · [Cite](CITATION.cff)

## What the model predicts

Given the moves played so far, HumanFish v4 assigns a score to each of up to 16 legal moves from Stockfish. A conditional logit model combines 95 features including search rank, evaluation gaps, attacked pieces, development and rating interactions. The engine returns the highest-scoring move by default. The recorded next move provides the label.

On **3,000 held-out games**, v4 predicted the player's first choice **1,298 times**. Its first three predictions included the played move **2,107 times**. The largest measurable improvement over v3 was in how often the candidate list contained the human move.

![Cumulative share of recorded moves among the first k predictions. HumanFish v3 reaches 87.9% at ten candidates and v4 reaches 93.9% at sixteen.](benchmarks/coverage.png)

## March 2013 benchmark

Each of two fixed-seed samples contributes 500 games per rating band. Every engine receives the same decision from each game, including the move history. Top-1 measures exact agreement with the player. Top-3 gives credit when any of the first three ranked moves matches. A move outside the candidate pool counts as a miss.

| Lichess rating | Games | Stockfish Top-1 | v3 Top-1 | v4 Top-1 | v3 Top-3 | v4 Top-3 |
|---|---:|---:|---:|---:|---:|---:|
| 1400–1600 | 1,000 | 35.60% | 40.20% | 39.70% | 64.10% | 65.40% |
| 1700–1900 | 1,000 | 39.50% | 42.00% | 43.00% | 68.10% | 70.20% |
| 2050–2250 | 1,000 | 41.70% | 46.00% | 47.10% | 72.50% | 75.10% |
| **All bands** | **3,000** | **38.93%** | **42.73%** | **43.27%** | **68.23%** | **70.23%** |

v4 gained 16 first-choice matches over v3. The paired 95% interval for the gain includes zero, so the size and direction of the Top-1 effect remain uncertain. Top-3 rose by **2.00 percentage points**. Both models searched to depth 8. v4 used more compute to evaluate 16 candidates, up from ten in v3. Stockfish searched a single principal variation.

| Paired comparison | Change in percentage points | Approximate 95% interval |
|---|---:|---:|
| v4 vs. Stockfish, Top-1 | +4.33 | +2.62 to +6.05 |
| v4 vs. v3, Top-1 | +0.53 | −0.73 to +1.79 |
| v4 vs. v3, Top-3 | +2.00 | +0.83 to +3.17 |
| v4 vs. v3 scoring on the same 16 candidates, Top-1 | +1.03 | +0.15 to +1.92 |
| Target rating vs. fixed 1800, Top-1 | −0.27 | −0.83 to +0.30 |

Setting the target rating gave no clear advantage in this experiment. At 1500, v4 matched five fewer first choices than v3. The equal-sized bands describe the study sample. Generalization to other time controls, eras and populations remains an open question. [Full results by seed, rating and move type](benchmarks/v4.json)

## Verify the results

From a fresh checkout, Python 3.10+ can recompute the metrics directly from the published move lists using only the standard library.

```bash
git clone https://github.com/MaoMaoCats/HumanFish.git
cd HumanFish
python3 scripts/audit_results.py
```

The audit checks game uniqueness, first-choice and Top-3 accuracy, mean reciprocal rank, candidate coverage and paired intervals overall, by rating and by split. Each [CSV row](benchmarks/march.csv) contains a Lichess game ID, the number of plies already played, target rating, observed move, Stockfish choice and ordered v3 and v4 predictions. Moves use UCI coordinates. For example, the first row records [a game at ply 36](https://lichess.org/lmkxmjf9#36) where all three engines predicted `g2g3`.

## Run the engine

On Linux with Git, GNU Make, a C++17 compiler, curl or wget and an AVX2-capable x86-64 CPU, run the following from the repository root. The build downloads the pinned Stockfish source and evaluation network. The patch includes the fitted coefficients.

```bash
scripts/build_humanfish.sh x86-64-avx2
bin/humanfish
```

Enter these commands in the engine. Wait for `uciok` and `readyok` before continuing after the corresponding requests.

```text
uci
setoption name Threads value 1
setoption name HumanElo value 1800
ucinewgame
isready
position startpos moves e2e4 e7e5
go depth 8
```

The tested build returned `bestmove g1f3` (Nf3). Enter `quit` to exit. The native binary implements the published model. The Python UCI proxy implements an earlier heuristic policy. [UCI options](benchmarks/uci.md) · [Native patch and weights](patches/humanfish.patch)

## Research materials

| Question | Resources |
|---|---|
| How were the games selected and the model trained? | [Study protocol](benchmarks/v4.md) · [Sampling](scripts/v4_data.py) · [Training](scripts/v4_fit.py) |
| How can I rerun the comparison? | [Engine evaluation](scripts/v4_eval.py) · [Dataset checksums](benchmarks/2013.sha256) |
| How often do two people choose the same move? | [Repeated-position study](benchmarks/v4.md#typical-human-agreement) · [Agreement data](benchmarks/agreement.json) |
| How did earlier versions perform? | [February v3 study](benchmarks/README.md) · [Historical results](benchmarks/heldout.json) |

The January training games, February development games and March evaluation games come from the [Lichess open database](https://database.lichess.org/). Players and openings can recur across months. Most repeated positions in the separate human-agreement study occurred in the opening. Human-pair agreement and engine prediction accuracy describe different sampling procedures.

## Attribution and citation

HumanFish builds on [Stockfish](https://github.com/official-stockfish/Stockfish/tree/288d1d9fddece1bad83f05e7415bd9010a7ba8bb) and its NNUE evaluation network. The upstream distribution includes the [GNU GPL v3 text](https://github.com/official-stockfish/Stockfish/blob/288d1d9fddece1bad83f05e7415bd9010a7ba8bb/Copying.txt). Lichess provides the rated game archives under CC0.

Please cite [HumanFish](CITATION.cff) with the Git commit, benchmark split and engine settings used in your work. Independent replications and analyses of prediction errors are welcome. [Contribution guide](CONTRIBUTING.md)
