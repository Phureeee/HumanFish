# Reproducing v3 move prediction

Build `bin/humanfish-v3` using the [native builds section](v4.md#native-builds) before running the v3-specific commands below.

The training and evaluation files come from the [Lichess rated standard archive](https://database.lichess.org/). Commands run at the repository root. The build uses Stockfish 288d1d9fddece1bad83f05e7415bd9010a7ba8bb, x86-64-avx2, and nn-36f9fbc7c134.nnue. The benchmark used Python 3.15.2, chess 1.11.2 and NumPy 2.5.5. Run the following with the project installed in an active virtual environment.

```bash
pip install -e '.[dev,training]'
scripts/build_humanfish.sh x86-64-avx2
pytest -q
mkdir -p data
base=https://database.lichess.org/standard/lichess_db_standard_rated_2013
curl -fsSL "${base}-01.pgn.zst" -o data/jan.pgn.zst
zstd -dc data/jan.pgn.zst | head -c 10616832 > data/lichess_sample.pgn
curl -fsSL "${base}-02.pgn.zst" -o data/feb.pgn.zst
zstd -dc data/feb.pgn.zst > data/feb.pgn
sha256sum data/lichess_sample.pgn data/feb.pgn
python scripts/prediction.py generate
```

The January prefix matches the local training sample. Verify the uncompressed SHA-256 digests in the same order.

```text
cd2dbfa8b4d3403f9f7805f597c9ce1e3e13ed29be3c0a713b6cb1975ddbc03a
8eeba8883e4a419a3cdd796d29deb872b5a8b83bfe9bbcb3a36c296eae9ab059
```

| Split | Games considered, zero-based, end excluded | Seed | Positions |
|---|---|---:|---:|
| Train | January [0, 14000) | 7123 | 10,155 |
| Development | February [0, 30000) | 31415 | 600 |
| Test 1 | February [30000, 90000) | 99991 | 900 |
| Test 2 | February [90000, end) | 27183 | 900 |

The sampler shuffles each range, filters for rated games with at least 120 seconds of initial time and 14 plies, and samples one decision after 8–69 plies with at least four legal moves. It checks game URLs across all splits. Training uses the mover's rating clipped to the UCI range. Development and test positions use the band center with equal quotas and a tolerance of 100 points. Players and opening positions can repeat. Ratings are Lichess ratings from 2013.

## Refit the ranker

```bash
python scripts/prediction.py train features
python scripts/prediction.py dev features
OPENBLAS_NUM_THREADS=1 python scripts/fit_ranker.py
```

The trainer writes the coefficients to `data/ranker.txt` in the order used by `move_features` in the native patch. Compare with the embedded Weights array. The original January move prior is one input. The regularized conditional likelihood is fitted on 8,539 positions with the recorded move in the candidate pool. All positions count in evaluation, including misses outside the pool. The trainer never reads the test splits.

## Benchmark

The original executable is preserved locally as `bin/baseline`. To recreate it from the v2 revision in a fresh checkout, use a separate source directory.

```bash
tmp=$(mktemp -d)
git -C stockfish archive HEAD src | tar -x -C "$tmp"
git show 5de5e16:patches/humanfish.patch | git -C "$tmp" apply
cp stockfish/src/*.nnue "$tmp/src/"
make -C "$tmp/src" -j"$(nproc)" build ARCH=x86-64-avx2
cp "$tmp/src/stockfish" bin/baseline
```

```bash
for split in test1 test2; do
    for mode in pure v2 v3 fixed features; do
        python scripts/prediction.py "$split" "$mode"
    done
done
python scripts/compare_predictions.py > benchmarks/heldout.json
python scripts/check_ranks.py
```

Each worker uses one engine thread, an independent new game and full move history for every prediction. Search stops at depth 8. The Stockfish baseline uses HumanMode off and single PV, so it generally uses less compute. Both HumanFish versions search ten root candidates with temperature zero, fear 45 and natural 55. Fixed uses v3 with HumanElo 1800 across all bands. The two-sided approximate paired intervals use per-game differences and assume independent games. They do not correct for multiple comparisons or repeated players.

The rank check reconstructs v2 and v3 scores from native feature traces and requires every top choice to agree with the independently run executable. The common search order is the raw depth-8 MultiPV order. This differs from the single-PV Stockfish baseline. Moves absent from the pool receive reciprocal rank zero. The legacy pgn_bench.py appends reference moves to a single prediction and its January sample now overlaps training. Use the scripts above for v3.
