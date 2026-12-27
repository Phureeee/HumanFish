"""Minimal UCI interface exposing HumanFish parameters to chess GUIs & harnesses."""

from __future__ import annotations

import sys

import chess

from .config import HumanFishConfig, config_for_elo
from .engine import HumanFishEngine


def parse_position(tokens: list[str]) -> chess.Board:
    """Parse a UCI `position` command token list (after 'position')."""
    if not tokens:
        return chess.Board()
    idx = 0
    if tokens[idx] == "startpos":
        board = chess.Board()
        idx += 1
    elif tokens[idx] == "fen":
        fen_parts = tokens[idx + 1 : idx + 7]
        board = chess.Board(" ".join(fen_parts))
        idx += 7
    else:
        raise ValueError(f"Unsupported position spec: {tokens[0]}")

    if idx < len(tokens) and tokens[idx] == "moves":
        for uci_move in tokens[idx + 1 :]:
            board.push_uci(uci_move)
    return board


def parse_setoption(line: str) -> tuple[str, str] | None:
    """Parse `setoption name <N> value <V>` into (name, value)."""
    parts = line.split()
    if "name" not in parts:
        return None
    name_idx = parts.index("name") + 1
    if "value" in parts:
        val_idx = parts.index("value")
        name = " ".join(parts[name_idx:val_idx]).strip()
        value = " ".join(parts[val_idx + 1 :]).strip()
    else:
        name = " ".join(parts[name_idx:]).strip()
        value = ""
    return name, value


def apply_option(config: HumanFishConfig, name: str, value: str) -> HumanFishConfig:
    """Apply a UCI option update and return the new config."""
    key = name.lower()
    if key == "targetelo":
        return config_for_elo(
            int(value),
            stockfish_path=config.stockfish_path,
            simulate_think_time=config.simulate_think_time,
        )
    if key == "stockfishpath":
        return config.with_overrides(stockfish_path=value)
    if key == "fearweight":
        return config.with_overrides(gamma_fear=float(value))
    if key == "naturalweight":
        return config.with_overrides(beta_natural=float(value))
    if key == "wdlweight":
        return config.with_overrides(alpha_wdl=float(value))
    if key == "temperature":
        return config.with_overrides(temperature=float(value))
    if key == "multipv":
        return config.with_overrides(multipv=max(1, int(value)))
    if key == "shallowdepth":
        return config.with_overrides(shallow_depth=max(1, int(value)))
    if key == "deepdepth":
        return config.with_overrides(deep_depth=max(1, int(value)))
    if key == "simulatethinktime":
        return config.with_overrides(simulate_think_time=value.lower() == "true")
    return config


def _extract_clock_s(go_tokens: list[str], turn: chess.Color) -> float | None:
    flag = "wtime" if turn == chess.WHITE else "btime"
    if flag in go_tokens:
        idx = go_tokens.index(flag) + 1
        if idx < len(go_tokens):
            try:
                return float(go_tokens[idx]) / 1000.0
            except ValueError:
                return None
    return None


def main() -> None:
    config = HumanFishConfig()
    board = chess.Board()
    engine: HumanFishEngine | None = None

    def ensure_engine() -> HumanFishEngine:
        nonlocal engine
        if engine is None:
            engine = HumanFishEngine(config=config)
            engine.open()
        return engine

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            print("id name HumanFish 0.1")
            print("id author Centra Research & Development (MaoMaoCats)")
            print("option name TargetElo type spin default 1500 min 800 max 3000")
            print("option name StockfishPath type string default stockfish")
            print("option name FearWeight type string default 0.85")
            print("option name NaturalWeight type string default 1.0")
            print("option name WdlWeight type string default 3.2")
            print("option name Temperature type string default 0.55")
            print("option name MultiPV type spin default 8 min 1 max 20")
            print("option name ShallowDepth type spin default 4 min 1 max 16")
            print("option name DeepDepth type spin default 12 min 1 max 24")
            print("option name SimulateThinkTime type check default false")
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "setoption":
            parsed = parse_setoption(line)
            if parsed is not None:
                config = apply_option(config, parsed[0], parsed[1])
                if engine is not None:
                    engine.close()
                    engine = None
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            board = parse_position(tokens[1:])
        elif cmd == "go":
            clock_s = _extract_clock_s(tokens[1:], board.turn)
            try:
                eng = ensure_engine()
                chosen, scored, think_s = eng.choose_move(board, clock_remaining_s=clock_s)
                print(
                    f"info depth {config.deep_depth} score cp {int(chosen.deep_cp)} "
                    f"string human_p={chosen.human_prob:.3f} fear={chosen.fear:.3f} think_s={think_s:.2f}",
                    flush=True,
                )
                print(f"bestmove {chosen.move.uci()}", flush=True)
            except Exception as exc:
                print(f"info string error: {exc}", flush=True)
                legal = next(iter(board.legal_moves), None)
                print(f"bestmove {legal.uci() if legal else '0000'}", flush=True)
        elif cmd == "stop":
            continue
        elif cmd == "quit":
            break

    if engine is not None:
        engine.close()


if __name__ == "__main__":
    main()
