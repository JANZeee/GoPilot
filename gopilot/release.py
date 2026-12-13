"""Collect and verify the fixed, recorded experiments shipped with this project."""

import json
from pathlib import Path
from statistics import mean

from .report import read_run, write_groups

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def combine_hard():
    """Unify three sessions without changing the original on-disk records."""
    g = dict(name="combined-9", games=[], losses=[], moves={}, results={}, photo="")
    for name in ("real-hard", "hard-series", "hard-final"):
        d = read_run(RUNS / name)
        for r in d["games"]:
            src = r["episode"]
            i = len(g["games"]) + 1
            g["games"].append(dict(r, episode=i, session=name, original_id=src))
            g["moves"][i] = [dict(m, episode=i) for m in d["moves"][src]]
            g["results"][i] = d["results"][src]
        g["latest"] = dict(d["latest"], episode=len(g["games"]))
    keys = {tuple(r["action"] for r in seq) for seq in g["moves"].values()}
    print(
        "9 路 Hard",
        len(g["games"]),
        "局 · 不重复棋谱",
        len(keys),
        "· 平均用时",
        round(mean(r["seconds"] for r in g["games"]), 2),
    )
    return g


def main():
    groups = []
    for name in (
        "verify-19",
        "real-19",
        "real-13",
        "combined-9",
        "real-first",
        "eval-initial",
        "eval-warmup",
        "eval-selfplay",
        "head-to-head",
        "baseline-13",
        "eval-13",
        "duel-13",
        "baseline-19",
        "eval-19",
        "duel-19",
        "warmup",
        "selfplay",
        "selfplay-13",
        "selfplay-19",
    ):
        if name == "combined-9":
            group = combine_hard()
        else:
            group = read_run(RUNS / name)
            s = json.loads((RUNS / name / "summary.json").read_text())
            assert len(group["games"]) == s["games"]
            assert sum(r["win"] for r in group["games"]) == s["wins"]
        if group["games"][0]["mode"] == "play":
            for e in group["games"]:
                assert e["episode"] in group["results"]
                assert group["moves"][e["episode"]][-1]["ply"] == e["steps"]
        groups.append(group)
    write_groups(groups, ROOT.parent / "GoPilot-报告.html")
    print("报告写入完成", len(groups), "组")


if __name__ == "__main__":
    main()
