from pathlib import Path

import chess
import pytest

from scripts.compare_predictions import paired
from scripts.prediction import run_chunk, sample


def test_game_sampling(tmp_path):
    pgn = tmp_path / "games.pgn"
    pgn.write_text('''[Event "Rated Blitz game"]
[Site "game1"]
[WhiteElo "1750"]
[BlackElo "1520"]
[TimeControl "300+0"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0
''')
    rows = list(sample(pgn, 0, None, 1, 22, training=True))
    assert rows == list(sample(pgn, 0, None, 1, 22, training=True))
    assert len(rows) == 1
    row = rows[0]
    board = chess.Board()
    for uci in row["history"].split():
        board.push_uci(uci)
    assert row["target"] == (1750 if board.turn else 1520)
    assert board.parse_uci(row["human"]) in board.legal_moves
    with pytest.raises(ValueError):
        list(sample(pgn, 0, None, 1, 22))


def test_paired_differences():
    result = paired([True, False, False, True], [False, True, True, True])
    assert (result["gained"], result["lost"], result["delta_pp"]) == (2, 1, 25)
    with pytest.raises(ValueError):
        paired([False], [True, True])


@pytest.mark.skipif(not Path("bin/humanfish").exists(), reason="native build required")
def test_native_trace_and_new_game():
    row = dict(history="e2e4 d7d5 e4d5", target=1500)
    first, second = run_chunk([row, row], "bin/humanfish", "features", 5)
    assert first == second
    assert len(first["trace"]) == 16
    features = {m: list(map(float, values)) for m, *values in first["trace"]}
    assert all(len(v) == 95 for v in features.values())
    assert features["d8d5"][13] == 1
    assert first["prediction"] in features


def test_rank_outside_pool_and_conditional_confidence():
    from scripts.v4_eval import score
    row = dict(site="example", human="b1c3", prediction="e2e4",
               trace=[["e2e4", "1"], ["g1f3", "0"]])
    assert score(row, [1]) == dict(top1=False, top3=False, mrr=0, coverage=False, brier=None)
    row["human"] = "g1f3"
    result = score(row, [1])
    assert result["mrr"] == 0.5 and result["top3"]
    assert 0.53 < result["brier"] < 0.54
    with pytest.raises(ValueError):
        score(row, [-1])


def test_ranker_dimensions():
    from scripts.v4_eval import coefficients
    assert len(coefficients("v3")) == 54
    assert len(coefficients("v4")) == 95
