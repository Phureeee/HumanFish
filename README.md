# HumanFish

Research prototype exploring **human-indistinguishable chess play** by baking **fear (fragility / horizon risk / king-safety tension)**, **natural move priors**, and **complexity-scaled softmax sampling** directly into **Stockfish C++** — alongside a Python research harness for rapid ablations and PGN evaluation.

## Core Scoring Model

For each candidate move $m$ returned by Stockfish `MultiPV` at both a deep and shallow depth:

$$\text{Score}(m) = \alpha \cdot \text{WDL}_{\text{SF}}(m) + \beta \cdot \log P_{\text{human}}(m \mid s) - \gamma \cdot \text{Fear}(m)$$

Where:
- **$\text{WDL}_{\text{SF}}(m)$**: Expected score in `[0, 1]` from Stockfish's internal `PawnValue` logistic curve (compresses large advantages naturally, unlike raw centipawns).
- **$P_{\text{human}}(m \mid s)$**: Human move probability prior (`natural_move_logit` inside C++ Stockfish; pluggable `MovePrior` / `MaiaOnnxPrior` adapter in Python).
- **$\text{Fear}(m)$**: Composite risk-aversion score in `[0, 1]` combining:
  - **Margin fragility** ("only-move" tightrope penalty between #1 and #2 replies),
  - **Horizon fear** ("seeing ghosts" — penalizes lines that look bad at shallow depth `<= 4` and only turn good deep down),
  - **Position tension** (asymmetric own-king ring exposure, hanging pieces, and queens-on-board volatility).

Moves are sampled via **softmax temperature** scaled by mean position fear (`temp = HumanTemp/100 + 0.20 * meanFear`). Setting `HumanTemp=0` gives deterministic argmax over the human-adjusted scores.

## Native C++ Stockfish Engine (`patches/humanfish.patch`)

The patch modifies just 3 upstream Stockfish files (`src/engine.cpp`, `src/search.h`, `src/search.cpp`, 375-line diff) and builds with zero warnings under `-Wall -Wextra -pedantic -O3 -flto`.

### Build One Command

```bash
chmod +x scripts/build_humanfish.sh
./scripts/build_humanfish.sh x86-64-avx2
```

This clones upstream Stockfish (if missing), applies `patches/humanfish.patch`, compiles with `-j$(nproc)`, downloads the NNUE net, and places the binary at `bin/humanfish`.

### Native UCI Options

| Option | Type | Default | Description |
|---|---|---|---|
| `HumanMode` | check | `true` | Enable HumanFish selection (`false` = pure Stockfish A/B baseline) |
| `HumanFear` | spin (`0`–`200`) | `85` | Fear / fragility / horizon-risk weight (`0.00`–`2.00`) |
| `HumanNatural` | spin (`0`–`200`) | `100` | Natural-move prior weight (`0.00`–`2.00`) |
| `HumanTemp` | spin (`0`–`200`) | `45` | Softmax temperature (`0` = deterministic argmax) |
| `HumanMultiPV` | spin (`1`–`20`) | `8` | Internal root candidate pool size when `HumanMode=true` |

### Sample Live Output (`bin/humanfish`, depth 10)

Sicilian Najdorf (`1.e4 c5 2.Nf3 d6 3.d4 cxd4 4.Nxd4 Nf6 5.Nc3 a6`):

```text
# HumanMode=false (pure Stockfish)
bestmove c1g5 ponder e7e6

# HumanMode=true, HumanFear=120, HumanNatural=100, HumanTemp=45
info string humanfish move=c1e3 wdl=0.587646 human_p=0.234334 fear=0.108526 temp=0.465677
bestmove c1e3 ponder e7e5
```

From `startpos` (depth 10, `HumanTemp=0`):

```text
# HumanMode=false (pure Stockfish)
bestmove e2e4 ponder c7c5

# HumanMode=true, HumanFear=90, HumanNatural=120, HumanTemp=0
info string humanfish move=g1f3 wdl=0.524887 human_p=0.201955 fear=0.080872 temp=0
bestmove g1f3 ponder g8f6
```

## Repository Layout

```text
patches/
  humanfish.patch         # Clean diff against upstream Stockfish (engine.cpp, search.h, search.cpp)
scripts/
  build_humanfish.sh      # Reproducible clone + patch + build script -> bin/humanfish
humanfish/
  config.py               # HumanFishConfig + Elo presets (1200–2600)
  fear.py                 # Margin fragility, horizon fear, asymmetric position tension
  policy.py               # MovePrior interface, HeuristicNaturalPrior, MaiaOnnxPrior adapter
  scoring.py              # WDL mapping, combined score, softmax sampling, think-time estimator
  engine.py               # Stockfish dual-depth MultiPV wrapper
  uci.py                  # Python UCI proxy exposing HumanFish options
  eval.py                 # Offline PGN evaluation harness (top-1/top-3 match, WDL loss, fear)
tests/
  test_core.py
```

## Python Research Harness

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Run PGN evaluation against your local human game dataset using the compiled binary:

```bash
humanfish-eval --pgn games.pgn --stockfish ./bin/humanfish --elo 1500 --max-positions 200
```

Optional (for plugging in Maia / Maia-2 ONNX weights):

```bash
pip install -e ".[maia]"
```
