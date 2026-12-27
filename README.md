# HumanFish

Research prototype exploring **human-indistinguishable chess play** by combining Stockfish's objective MultiPV/WDL search with **human policy priors** ("natural" moves), **fear / fragility penalties**, temperature-scaled error dynamics, and simulated think-time pacing.

## Core Scoring Model

For each candidate move $m$ returned by Stockfish `MultiPV` at both a deep and shallow depth:

$$\text{Score}(m) = \alpha \cdot \text{WDL}_{\text{SF}}(m) + \beta \cdot \log P_{\text{human}}(m \mid s) - \gamma \cdot \text{Fear}(m)$$

Where:
- **$\text{WDL}_{\text{SF}}(m)$**: Expected score in `[0, 1]` from Stockfish (compresses large material advantages naturally, unlike raw centipawns).
- **$P_{\text{human}}(m \mid s)$**: Human move probability prior from a pluggable `MovePrior` (`HeuristicNaturalPrior` zero-weight baseline included; `MaiaOnnxPrior` adapter ready for Maia / Maia-2 ONNX checkpoints).
- **$\text{Fear}(m)$**: Composite risk-aversion score in `[0, 1]` combining:
  - **Margin fragility** ("only-move" tightrope penalty between #1 and #2 replies),
  - **Horizon fear** ("seeing ghosts" — penalizes lines that look bad at shallow depth and only turn good deep down),
  - **Position tension** (asymmetric own-king exposure, hanging pieces, and queen-on-board volatility).

Moves are sampled via **softmax temperature** scaled by position complexity (mean fear) and remaining clock time, rather than always picking argmax or injecting random blunders.

## Repository Layout

```text
humanfish/
  config.py   # HumanFishConfig + Elo presets (1200–2600)
  fear.py     # Margin fragility, horizon fear, asymmetric position tension
  policy.py   # MovePrior interface, HeuristicNaturalPrior, MaiaOnnxPrior adapter
  scoring.py  # WDL mapping, combined score, softmax sampling, think-time estimator
  engine.py   # Stockfish dual-depth MultiPV wrapper
  uci.py      # UCI protocol loop exposing HumanFish options
  eval.py     # Offline PGN evaluation harness (top-1/top-3 match, WDL loss, fear)
tests/
  test_core.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional (for plugging in Maia / Maia-2 ONNX weights):

```bash
pip install -e ".[maia]"
```

You also need a local `stockfish` binary (on `PATH` or passed via `STOCKFISH_PATH` / `--stockfish`).

## Usage

### Run Unit Tests (no Stockfish required)

```bash
pytest -q
```

### Run as a UCI Engine

```bash
humanfish-uci
```

Supported custom UCI options:
- `TargetElo` (`800`–`3000`, default `1500`)
- `StockfishPath` (default `stockfish`)
- `FearWeight` (default `0.85`)
- `NaturalWeight` (default `1.0`)
- `WdlWeight` (default `3.2`)
- `Temperature` (default `0.55`)
- `MultiPV` (default `8`)
- `ShallowDepth` / `DeepDepth` (default `4` / `12`)
- `SimulateThinkTime` (`true` / `false`)

### Evaluate Against a Local Human PGN Dataset

```bash
humanfish-eval --pgn games.pgn --stockfish /path/to/stockfish --elo 1500 --max-positions 200
```

Outputs JSON with `top1_match_rate`, `top3_match_rate`, `mean_wdl_loss`, `mean_fear_chosen`, and `mean_fear_best_sf`.

## Next Research Step: Direct Stockfish C++ Patching

Once parameters are validated in this Python harness, the same concepts map directly into Stockfish C++:
- **Fragility / horizon fear**: `Search::Worker::iterative_deepening()` (`src/search.cpp`)
- **Asymmetric king-safety / tension bias**: `Eval::evaluate()` (`src/evaluate.cpp`)
- **Natural move ordering & LMR bias**: `MovePicker` / LMR table (`src/movepick.cpp`, `src/search.cpp`)
