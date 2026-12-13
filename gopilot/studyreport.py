"""Create an offline, paired study of 19x19 GoPilot checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchreport import read_run


ROLES = ("baseline", "transfer", "imitation", "rl")


def _vertex(value: int | str, size: int) -> str:
    if isinstance(value, str):
        return value.strip().upper()
    if value == size * size:
        return "PASS"
    if not 0 <= value < size * size:
        raise ValueError(f"开局坐标超出棋盘范围 {value}")
    return "ABCDEFGHJKLMNOPQRST"[value % size] + str(size - value // size)


def diagnose(games, size):
    """Count unforced early placements and large captures, excluding prescribed moves."""
    n = adjacent = loss_games = 0
    leads = []
    for game in games:
        lost = False
        stone = "B" if game["side"] == 1 else "W"
        frames = game["frames"]
        if 30 in game["review"]:
            leads.append(game["review"][30])
        for f, nxt in zip(frames, frames[1:]):
            if f["source"] == "opponent":
                lost |= f["board"].count(stone) - nxt["board"].count(stone) >= 10
            if f["source"] != "candidate" or f["ply"] >= 30 or not 0 <= f["action"] < size * size:
                continue
            i, j = divmod(f["action"], size)
            near = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
            n += 1
            adjacent += any(
                f["board"][r * size + c] == stone for r, c in near if 0 <= r < size and 0 <= c < size
            )
        loss_games += int(lost)
    return {
        "adjacent": adjacent,
        "sample": n,
        "loss_games": loss_games,
        "review_n": len(leads),
        "lead30": sum(leads) / len(leads) if leads else None,
    }


def read_exam(path: Path) -> dict:
    """Use actual starting sequences, retaining opening IDs as a labelled fallback."""
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    group = read_run(path)
    group["label"] = summary.get("label") or group["name"]
    group["role"] = summary.get("role", "")
    group["visits"] = summary.get("visits")
    group["model"] = summary.get("model", group["opponent"])
    group["updates"] = summary.get("updates")
    group["device"] = summary.get("device", "cpu")
    group["split"] = summary.get("split", "exam")
    group["planned_pairs"] = summary.get("planned_pairs")
    group["opponent_hash"] = summary.get("weight_sha256")
    for game in group["games"]:
        opening = game.get("opening")
        frames = game["frames"]
        if opening is None and frames and frames[0]["ply"] == 0:
            if frames[0].get("source") in ("opening", "candidate", "opponent"):
                opening = [f["action"] for f in frames if f["source"] == "opening"]
        if opening is not None:
            game["opening"] = [_vertex(v, group["size"]) for v in opening]
    group["diagnosis"] = diagnose(group["games"], group["size"])
    return group


def training_curves(folder: Path) -> dict:
    curves = {"imitation": [], "selfplay": []}
    with (folder / "losses.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["stage"] not in curves:
                continue
            curves[row["stage"]].append(
                dict(
                    updates=int(row["updates"]),
                    positions=int(row["positions"]),
                    loss=row.get("loss"),
                    policy=row.get("policy"),
                    value=row.get("value"),
                )
            )
    return curves


def training_summary(folder: Path) -> dict:
    """Embed only the training statistics required to interpret the evaluation."""
    path = folder / "summary.json"
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    fields = (
        "updates",
        "imitation_updates",
        "trainable",
        "train_n",
        "val_n",
        "train_games",
        "val_games",
        "device",
        "rounds",
        "games",
        "rl_positions",
    )
    info = {key: raw[key] for key in fields if key in raw}
    info["validation"] = {
        stage: {key: row.get(key) for key in ("ce", "value_mse", "top1")}
        for stage, row in raw.get("validation", {}).items()
        if stage in ("transfer", "imitation", "selfplay")
    }
    if raw.get("selfplay"):
        info["truncated"] = sum(row.get("truncated", 0) for row in raw["selfplay"])
    return info


def export(paths: list[Path], training: Path, out: Path):
    if not paths:
        raise ValueError("请指定至少一个评测目录")
    groups = [read_exam(p) for p in paths]
    # Keep command-line order for multiple evaluations of the same stage.
    groups.sort(key=lambda g: ROLES.index(g["role"]) if g["role"] in ROLES else len(ROLES))
    payload = dict(groups=groups, curves=training_curves(training), training=training_summary(training))
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("studyreport.html").read_text(encoding="utf-8")
    html = template.replace("__STUDY_DATA__", data.replace("<", r"\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出 19 路训练曲线、阶段成绩与同开局对照棋谱")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True, help="含 losses.jsonl 的训练目录")
    parser.add_argument("exams", type=Path, nargs="+", help="一个或多个评测目录")
    args = parser.parse_args()
    if args.out.suffix.lower() not in {".html", ".htm"}:
        parser.error("--out 请指定 HTML 文件")
    try:
        export(args.exams, args.training, args.out)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(args.out)
