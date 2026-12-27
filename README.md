# HumanFish

HumanFish predicts the move a human player will choose from Stockfish root candidates. The native v4 engine uses a 95-feature conditional logit model fitted to rated Lichess games. It combines search rank, score gaps, shallow search evidence, exchange safety, threats, development, and rating interactions. The default prediction is deterministic.

## v4 on 3,000 new March 2013 Lichess games

The engine scores up to 16 candidates with a deterministic, rating-conditioned model. New inputs include forks, loose targets, newly defended pieces, pawn threats, checks, phase and score-gap interactions. A broad fit on 131,029 January decisions from 10,155 games anchors a second fit at depth 8. The February development set selects regularization and calibrates confidence. See [training and evaluation](benchmarks/v4.md) and [paired metrics](benchmarks/v4.json).

| Target ±100 | Stockfish Top-1 | v3 Top-1 | v4 Top-1 | v3 Top-3 | v4 Top-3 |
|---|---:|---:|---:|---:|---:|
| 1500 | 35.60% | 40.20% | 39.70% | 64.10% | 65.40% |
| 1800 | 39.50% | 42.00% | 43.00% | 68.10% | 70.20% |
| 2150 | 41.70% | 46.00% | 47.10% | 72.50% | 75.10% |
| Overall | 38.93% | 42.73% | 43.27% | 68.23% | 70.23% |

Each target includes one position from each of 1,000 games. At depth 8, v4 matched 16 more moves than v3. The paired 95% interval for Top-1 change spans −0.73 to +1.79 percentage points. Top-3 improved by 2.00 points (+0.83 to +3.17). MRR rose from 0.5779 to 0.5929. Candidate coverage rose from 87.93% to 93.93%. Searching 16 candidates instead of 10 increases computation. At 1500, v4 missed five more first choices than v3.

### How often do two humans agree?

In [repeated February positions](benchmarks/agreement.json), two different players in the same rating band chose the same move 35.10% of the time at 1500, 41.91% at 1800 and 47.38% at 2150. Most repeated boards occurred before ply 16. These opening-heavy figures are unsuitable as a reference for the entire March test. The paired metrics include a separate comparison of human and engine choices on the same 350 repeated boards per band.

## Historical v3 results on February 2013 games

One decision per game from 1,800 rated February 2013 Lichess games, with 600 per target ±100 rating points. All engines received the same move histories at depth 8. The v2 baseline is the prior native build with its documented defaults and temperature zero.

| Target | Stockfish single PV | HumanFish v2 | HumanFish v3 | Change vs v2 |
|---|---:|---:|---:|---:|
| 1500 | 30.83% | 30.67% | 33.67% | +3.00 pp |
| 1800 | 38.83% | 39.50% | 44.17% | +4.67 pp |
| 2150 | 44.33% | 40.67% | 44.17% | +3.50 pp |
| **Overall** | **38.00%** | **36.94%** | **40.67%** | **+3.72 pp** |

On a separate 600-game development split, v2 matched 241 moves. Adding a logarithmic score-gap penalty and a search-rank bonus raised this to 245. Replacing that blend with the fitted model raised it to 261. Both final test splits improved over v2, by 43 moves with seed 99991 and 24 with seed 27183. The overall paired 95% interval for the gain over v2 is +2.01 to +5.43 percentage points.

| Ranking on the same ten-candidate search | Top-1 | Top-3 | MRR |
|---|---:|---:|---:|
| Stockfish MultiPV order | 36.67% | 62.28% | 0.5256 |
| HumanFish v2 | 36.94% | 64.61% | 0.5339 |
| HumanFish v3 | 40.67% | 69.17% | 0.5663 |

Quiet moves accounted for 55 of the 67 additional matches over v2. Recaptures dropped from 196 to 194 correct out of 240. The human move was absent from the candidate pool in 220 games. Setting the correct target instead of fixing all predictions at 1800 added nine hits (+0.50 pp, paired 95% interval −0.18 to +1.18). The independent contribution of rating conditioning remains uncertain. These results measure move prediction on historical games, not playing strength.

See [reproduction instructions](benchmarks/README.md) and [paired results by seed, target and move category](benchmarks/heldout.json).

## Native C++ Stockfish engine

### Build

```bash
chmod +x scripts/build_humanfish.sh
./scripts/build_humanfish.sh x86-64-avx2
```

### Native UCI Options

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

## Repository Layout

```text
patches/
  humanfish.patch            # Reproducible diff against upstream Stockfish
scripts/
  build_humanfish.sh         # Clone + patch + compile -> bin/humanfish
  v4_data.py                 # January training, February agreement, March test splits
  v4_extract.py              # Native feature collection
  v4_fit.py                  # Conditional logit training and confidence calibration
  v4_eval.py                 # Paired native benchmark and rating comparisons
  train_human_weights.py     # Fits logistic move-prior weights from local Lichess PGNs
humanfish/
  config.py                  # HumanFishConfig + Elo presets (1200–2600)
  fear.py                    # Margin fragility, horizon fear, asymmetric position tension
  policy.py                  # Learned HeuristicNaturalPrior + MaiaOnnxPrior adapter
  scoring.py                 # WDL mapping, combined score, softmax sampling, think-time
  engine.py                  # Stockfish dual-depth MultiPV wrapper
  uci.py                     # Python UCI proxy exposing HumanFish options
  eval.py                    # Basic PGN evaluator
  pgn_bench.py               # Legacy v2 evaluator, unsuitable for v3 validation
  antibot_bench.py           # Offline statistical stylometry benchmark
tests/
  test_core.py
```

## Quick Test & Evaluation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q

# Native UCI smoke test
bin/humanfish uci
```
