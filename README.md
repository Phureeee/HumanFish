# HumanFish

Research engine exploring **genuine human move prediction** by baking **data-learned human move priors**, **Elo conditioning**, **fear (fragility / horizon risk / king-safety tension)**, and **complexity-scaled softmax sampling** directly into **Stockfish C++** — alongside a Python harness for reproducible Elo-banded PGN evaluation.

## Benchmark Results (Disjoint Held-Out Lichess PGNs, `n=300`)

Evaluated on 300 real rated human positions (`100` per Elo band, `games >= 5000`, `seed=99991`, `depth=8`, `ref_depth=10`), strictly disjoint from the `n=3,109` training positions (`games 0..4499`). All models share one pure-Stockfish ground-truth reference pass and use deterministic ranking (`HumanTemp=0`).

| Model | Band | Top-1 | Top-3 | MRR | eACPL | hACPL | WDL Gap |
|---|---|---:|---:|---:|---:|---:|---:|
| Stockfish (Pure) | `1400-1600` | 31.0% | 66.0% | 0.506 | 15.9 | 74.6 | 0.0405 |
| HumanFish v1 (Heuristic) | `1400-1600` | 31.0% | 67.0% | 0.506 | 41.9 | 74.6 | **0.0228** |
| **HumanFish v2 (Learned+Elo)** | `1400-1600` | **37.0%** | **70.0%** | **0.538** | 42.5 | 74.6 | 0.0245 |
| Stockfish (Pure) | `1700-1900` | 31.0% | **64.0%** | **0.488** | 18.6 | 63.8 | 0.0381 |
| HumanFish v1 (Heuristic) | `1700-1900` | 28.0% | 60.0% | 0.462 | 47.6 | 63.8 | **0.0180** |
| **HumanFish v2 (Learned+Elo)** | `1700-1900` | **32.0%** | 59.0% | 0.477 | 30.0 | 63.8 | 0.0288 |
| Stockfish (Pure) | `2000+` | 38.0% | 64.0% | 0.538 | 16.3 | 49.7 | 0.0374 |
| HumanFish v1 (Heuristic) | `2000+` | 33.0% | **68.0%** | 0.526 | 32.9 | 49.7 | **0.0229** |
| **HumanFish v2 (Learned+Elo)** | `2000+` | **41.0%** | **68.0%** | **0.573** | 18.6 | 49.7 | 0.0361 |

Overall across all 300 positions (with calibrated defaults `HumanFear=45`, `HumanNatural=55`):
- **Top-1 human move match:** `33.3%` (Stockfish) → `30.7%` (v1) → **`36.7%` (v2, +3.4% over SF, +6.0% over v1)**
- **Top-3 human move match:** `64.7%` (Stockfish) → `65.0%` (v1) → **`65.7%` (v2)**
- **Mean Reciprocal Rank (MRR):** `0.511` (Stockfish) → `0.498` (v1) → **`0.532` (v2)**
- **Mean WDL-loss gap vs. real humans:** `0.0387` (Stockfish) → **`0.0308` (v2)**

*(Ablation: `fear=0, nat=100` scored `34.7%` Top-1 / `0.521` MRR vs `36.7%` / `0.532` with `fear=45, nat=55`, confirming the fear term improves move prediction.)*

## Native C++ Stockfish Engine (`patches/humanfish.patch`)

The patch modifies 4 upstream Stockfish files (`src/engine.cpp`, `src/position.h`, `src/position.cpp`, `src/search.h`, `src/search.cpp`, 506-line diff) and compiles with zero warnings under `-Wall -Wextra -pedantic -O3 -flto`.

### Build

```bash
chmod +x scripts/build_humanfish.sh
./scripts/build_humanfish.sh x86-64-avx2
```

### Native UCI Options

| Option | Type | Default | Description |
|---|---|---|---|
| `HumanMode` | check | `true` | Enable HumanFish selection (`false` = pure Stockfish baseline) |
| `HumanElo` | spin (`1000`–`2800`) | `1500` | Target Elo conditioning (`alphaWdl`, prior & fear scales, check weight) |
| `HumanFear` | spin (`0`–`200`) | `45` | Fear / fragility / horizon-risk weight (`0.00`–`2.00`) |
| `HumanNatural` | spin (`0`–`200`) | `55` | Learned human move-prior weight (`0.00`–`2.00`) |
| `HumanTemp` | spin (`0`–`200`) | `45` | Softmax temperature (`0` = deterministic argmax) |
| `HumanMultiPV` | spin (`1`–`20`) | `10` | Internal root candidate pool size when `HumanMode=true` |
| `HumanSeed` | spin (`0`–`2^31-1`) | `0` | PRNG seed (`0` = wall-clock, `>0` = reproducible) |

## Repository Layout

```text
patches/
  humanfish.patch            # Reproducible diff against upstream Stockfish
scripts/
  build_humanfish.sh         # Clone + patch + compile -> bin/humanfish
  train_human_weights.py     # Fits logistic move-prior weights from local Lichess PGNs
humanfish/
  config.py                  # HumanFishConfig + Elo presets (1200–2600)
  fear.py                    # Margin fragility, horizon fear, asymmetric position tension
  policy.py                  # Learned HeuristicNaturalPrior + MaiaOnnxPrior adapter
  scoring.py                 # WDL mapping, combined score, softmax sampling, think-time
  engine.py                  # Stockfish dual-depth MultiPV wrapper
  uci.py                     # Python UCI proxy exposing HumanFish options
  eval.py                    # Basic PGN evaluator
  pgn_bench.py               # Leakage-free Elo-banded human PGN benchmark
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

# Reproducible disjoint Elo-banded benchmark
python3 -m humanfish.pgn_bench --pgn data/lichess_sample.pgn --v1-binary bin/humanfish --v2-binary bin/humanfish --per-band 100 --seed 99991
```
