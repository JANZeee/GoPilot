"""Verify and export a completed Offline Games match from the visual log."""

import json
from pathlib import Path

import numpy as np

from .rules import KOMI, PASS, SIZE, State


def export(rows, ep, out):
    s = State()
    # The interface gives a reliable winner. Only claim that result in RE.
    winner = "B" if ep["win"] else "W"
    opponent = ep["opponent"].replace("\\", "\\\\").replace("]", "\\]")
    data = [
        f"(;GM[1]FF[4]CA[UTF-8]AP[GoPilot:1]SZ[{SIZE}]KM[{KOMI}]RU[Chinese]PB[GoPilot]PW[{opponent}]RE[{winner}+]"
    ]
    for r in rows:
        if r["ply"] != s.ply or r["turn"] != s.turn or not np.array_equal(r["board"], s.array()):
            raise ValueError(f"第 {s.ply} 手棋谱不一致")
        if r.get("source") == "count" or r["action"] < 0:
            continue
        a = r["action"]
        color = "B" if s.turn == 1 else "W"
        coord = "" if a == PASS else chr(97 + a % SIZE) + chr(97 + a // SIZE)
        data.append(f";{color}[{coord}]")
        s = s.play(a)
    if s.ply != ep["steps"] or s.score() != ep["score"]:
        raise ValueError("末盘与棋谱不一致")
    data.append(f"C[终局方式 {ep['finish']}。末盘估计黑方分差 {s.score():+.1f} 目。])")
    Path(out).write_text("\n".join(data) + "\n", encoding="utf-8")
    return s


def export_run(path):
    path = Path(path)
    games = {
        e["episode"]: e
        for e in map(json.loads, (path / "episodes.jsonl").read_text().splitlines())
        if e["mode"] == "play"
    }
    traces = {e: [] for e in games}
    with (path / "moves.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["episode"] in traces:
                traces[r["episode"]].append(r)
    for i, ep in games.items():
        target = path / f"game-{i:03}.sgf"
        export(traces[i], ep, target)
        print(f"已核对 {ep['steps']} 手 · {target}")


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        export_run(path)
