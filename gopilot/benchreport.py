"""Export external Go engine matches to a single offline, interactive HTML file."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlsplit


def _rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line_number, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                yield json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{path.name} 第 {line_number} 行无法解析") from exc


def _url(value):
    value = str(value or "")
    address = urlsplit(value)
    if address.scheme in ("https", "http") and address.hostname and not address.username:
        return value
    return ""


def _frame(row, size: int):
    board = row["board"]
    if len(board) != size or any(len(line) != size for line in board):
        raise ValueError(f"第 {row['episode']} 局的棋盘尺寸不符")
    # One character per intersection avoids embedding unused neural policy vectors.
    symbols = {-1: "W", 0: ".", 1: "B"}
    stones = "".join(symbols[v] for line in board for v in line)
    action, last = int(row.get("action", -1)), int(row.get("last", -1))
    if not (-1 <= action <= size * size and -1 <= last <= size * size):
        raise ValueError(f"第 {row['episode']} 局有无效落点")
    return {
        "board": stones,
        "ply": int(row["ply"]),
        "turn": int(row["turn"]),
        "action": action,
        "last": last,
        "source": row.get("source", ""),
        "ms": row.get("ms"),
    }


def read_run(path: Path):
    raw = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    size = int(raw.get("size", 19))
    if size not in (9, 13, 19):
        raise ValueError(f"{path.name} 棋盘尺寸不支持")
    episodes = {}
    for row in _rows(path / "episodes.jsonl"):
        number = int(row["episode"])
        side, score = int(row["side"]), float(row["score"])
        margin = float(row.get("margin", score * side))
        if side not in (-1, 1) or not math.isclose(margin, score * side, abs_tol=1e-6):
            raise ValueError(f"{path.name} 第 {number} 局的执子与分差不一致")
        if number in episodes:
            raise ValueError(f"{path.name} 第 {number} 局重复")
        if bool(row["win"]) != (margin > 0):
            raise ValueError(f"{path.name} 第 {number} 局的胜负与分差不一致")
        episodes[number] = dict(
            episode=number,
            side=side,
            score=score,
            margin=margin,
            win=bool(row["win"]),
            seconds=float(row["seconds"]),
            our_ms=row.get("our_ms"),
            their_ms=row.get("their_ms"),
            steps=int(row["steps"]),
            pair=row.get("pair"),
            opening=row.get("opening"),
            finish=row.get("finish", ""),
            frames=[],
            review={},
        )
    wins = sum(g["win"] for g in episodes.values())
    if not episodes or len(episodes) != raw["games"] or wins != raw["wins"]:
        raise ValueError(f"{path.name} 的胜场或局数与汇总不一致，请检查记录是否完整")
    traces = path / "moves.jsonl"
    if traces.is_file():
        for move in _rows(traces):
            episode = episodes.get(int(move["episode"]))
            if episode is not None:
                episode["frames"].append(_frame(move, size))
    review = path / "review.json"
    if review.is_file():
        for item in json.loads(review.read_text(encoding="utf-8")):
            game = episodes.get(int(item["episode"]))
            ply, lead = int(item["ply"]), item.get("lead")
            if game is None or ply not in (30, 60, 100, 150, 200, 260) or lead is None:
                continue
            if ply > game["steps"]:
                continue
            game["review"][ply] = float(lead)
    for game in episodes.values():
        game["frames"].sort(key=lambda f: f["ply"])
    return dict(
        name=path.name,
        opponent=str(raw["opponent"]),
        size=size,
        komi=raw.get("komi"),
        sims=raw.get("sims"),
        our_ms=raw.get("our_ms"),
        their_ms=raw.get("their_ms"),
        version=raw.get("version"),
        budget=str(raw.get("budget", "未记录")),
        seed=raw.get("seed"),
        checkpoint=Path(str(raw.get("checkpoint") or "未记录")).name,
        url=_url(raw.get("url")),
        games=[episodes[i] for i in sorted(episodes)],
    )


def export(paths: list[Path], out: Path):
    if not paths:
        raise ValueError("至少需要一份对局记录")
    groups = [read_run(p) for p in paths]
    data = json.dumps(groups, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("benchreport.html").read_text(encoding="utf-8")
    html = template.replace("__MATCH_DATA__", data.replace("<", r"\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出 GoPilot 与外部围棋引擎的对局报告及棋谱")
    parser.add_argument("--out", type=Path, required=True, help="离线 HTML 报告路径")
    parser.add_argument("runs", type=Path, nargs="+", help="每个目录对应一组引擎对局")
    args = parser.parse_args()
    if args.out.suffix.lower() not in (".html", ".htm"):
        parser.error("--out 请指定 HTML 文件")
    try:
        export(args.runs, args.out)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    print(args.out)
