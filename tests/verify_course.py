"""Verify the archived 19x19 curriculum, masks, actor checkpoint progression and exam pairing."""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["GOPILOT_SIZE"] = "19"
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import torch

from gopilot.exam19 import LOCK, audit_teacher, openings, signature, vertex
from gopilot.student19 import LZ_SHA, OLD_SHA, State, step
from gopilot.studyreport import read_exam


def require(ok, name):
    if not ok:
        raise ValueError(name)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_training():
    directory = BASE / "runs/course19-train"
    summary = read(directory / "summary.json")
    data = BASE / "runs/course19-teacher"
    provenance = audit_teacher(data)
    require(provenance["positions"] == summary["train_n"] + summary["val_n"], "teacher split")
    hashes = []
    for src in sorted(data.glob("game-*.npz")):
        hashes.append(digest(src))
    require(
        hashlib.sha256("".join(hashes).encode()).hexdigest() == summary["data_sha"], "teacher checksum"
    )
    reserved = {signature(x) for split in (True, False) for x in openings(split)[0]}
    n = games = 0
    updates = -1
    previous = None
    stages = ["transfer", "imitation"] + [f"round-{i + 1:03d}" for i in range(summary["rounds"])]
    for i, stage in enumerate(stages):
        info = torch.load(directory / (stage + ".pt"), weights_only=True, map_location="cpu")
        require((info["old"], info["lz"]) == (OLD_SHA, LZ_SHA), "backbone")
        current = torch.cat([x.flatten() for x in info["head"].values()])
        require(current.numel() == summary["trainable"] and torch.isfinite(current).all(), "weights")
        if previous is not None:
            distance = float((current - previous).norm())
            require(distance > 0 and info["updates"] > updates, "no optimization")
            if i >= 2:
                row = summary["selfplay"][i - 2]
                require(abs(row["delta_l2"] - distance) < 1e-5, "update norm")
                episode_file = directory / f"selfplay-{i - 1:03d}.json"
                for g in read(episode_file):
                    h = State()
                    for a in g["moves"]:
                        h = step(h, a)
                    require(
                        g["score"] == h.score()
                        and h.ply == g["steps"]
                        and g["terminal"] == (h.passes == 2),
                        "selfplay result",
                    )
                    for k in (6, 8):
                        require(
                            signature([vertex(a) for a in g["moves"][:k]]) not in reserved,
                            "held-out opening",
                        )
                    games += 1
                    if g["terminal"]:
                        n += g["steps"]
        previous = current
        updates = info["updates"]
    release = BASE / "weights/student-19.pt"
    require(digest(release) == digest(directory / "rl.pt"), "deployment")
    saved = torch.load(release, weights_only=True, map_location="cpu")
    require(all(torch.equal(saved["head"][k], v) for k, v in info["head"].items()), "release weights")
    require(
        (updates, games, n) == (summary["updates"], summary["games"], summary["rl_positions"]), "counts"
    )
    print(f"training OK, {updates} updates, {games} self-play games, {n} positions, no opening overlap")
    return directory


def verify_exams(directory):
    starts, seed = openings()
    for prefix, key in [("exam", "lz57"), ("challenge", "b6")]:
        for role in ["baseline", "transfer", "imitation", "rl"]:
            folder = BASE / "runs" / f"{prefix}-{role}"
            raw = read(folder / "summary.json")
            game_data = read_exam(folder)
            ckpt = (BASE / "weights" if role in ("baseline", "rl") else directory) / raw["checkpoint"]
            require(raw["checkpoint_sha256"] == digest(ckpt), "wrong model")
            require(
                raw["opening_sha256"] == LOCK and raw["split"] == "exam" and raw["model"] == key,
                "exam metadata",
            )
            require(
                raw["games"] == len(starts) * 2
                and raw["role"] == role
                and raw["sims"] == (32 if role == "baseline" else 1),
                "protocol",
            )
            for r in (folder / "episodes.jsonl").read_text().splitlines():
                x = json.loads(r)
                require(
                    x["opening"] == starts[x["pair"] - 1] and x["seed"] == seed + x["pair"],
                    "opening or seed",
                )
            d = game_data["diagnosis"]
            require(d["review_n"] == raw["games"], "incomplete B18 review")
            print(folder.name, raw["wins"], raw["mean_score"], d)


if __name__ == "__main__":
    location = verify_training()
    if "--training-only" not in sys.argv:
        verify_exams(location)
