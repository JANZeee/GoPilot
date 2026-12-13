"""Post-hoc score estimates by a separate KataGo net, without search."""

import argparse
import json
import math
import os
import signal
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

from .gtpmatch import GTP, checksum, deadline, vertex
from .logs import write_json
from .network import ROOT
from .rules import SIZE

MODEL_SHA = "9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d"
MILESTONES = (30, 60, 100, 150, 200, 260)


def estimate(client, folder, ep):
    client.send("clear_board")
    client.send("komi 7.5")
    estimates = []
    count = 0
    with (folder / "moves.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["episode"] != ep["episode"]:
                continue
            if r["ply"] != count:
                raise ValueError("move order")
            a = r["action"]
            if a < 0:
                break
            color = "b" if r["turn"] == 1 else "w"
            client.send(f"play {color} {vertex(a)}")
            count += 1
            if count in MILESTONES:
                out = client.send("kata-raw-nn 0")
                v = dict(
                    q.split()
                    for q in out.splitlines()
                    if q.startswith(("whiteLead ", "whiteWin ", "whiteLoss "))
                )
                lead = -ep["side"] * float(v["whiteLead"])
                if not math.isfinite(lead):
                    raise ValueError("invalid estimate")
                estimates.append(
                    dict(
                        episode=ep["episode"],
                        ply=count,
                        lead=lead,
                        whiteLead=float(v["whiteLead"]),
                        side=ep["side"],
                    )
                )
            if count >= MILESTONES[-1]:
                break
    if count != min(ep["steps"], MILESTONES[-1]):
        raise ValueError("incomplete game")
    return estimates


def run(base, folders, wait_for, logdir):
    if SIZE != 19:
        raise ValueError("GOPILOT_SIZE=19")
    model = base / "kata/b18.bin.gz"
    if checksum(model) != MODEL_SHA:
        raise ValueError("B18 checksum error")
    logdir = logdir.resolve()
    logdir.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGALRM, deadline)
    args = [
        (base / "kata/build/katago").resolve(),
        "gtp",
        "-model",
        model.resolve(),
        "-config",
        ROOT / "external/katago.cfg",
    ]
    with ExitStack() as stack:
        err = stack.enter_context((logdir / "review.log").open("w"))
        trace = stack.enter_context((logdir / "review.gtp").open("w"))
        p = stack.enter_context(
            subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                bufsize=1,
                cwd=logdir,
                env={**os.environ, "HOME": str(logdir), "OMP_NUM_THREADS": "1"},
            )
        )
        client = GTP(p, trace)
        version = client.send("version")
        if "b18c384nbt" not in version:
            raise ValueError(version)
        client.send("boardsize 19")
        done = {k: [] for k in folders}
        timeout = time.monotonic() + 360
        while True:
            updated = False
            for folder in folders:
                path = folder / "episodes.jsonl"
                if not path.is_file():
                    continue
                for row in path.read_text().splitlines():
                    ep = json.loads(row)
                    if any(d["episode"] == ep["episode"] for d in done[folder]):
                        continue
                    estimates = estimate(client, folder, ep)
                    done[folder].extend(estimates)
                    write_json(folder / "review.json", done[folder])
                    updated = True
                    print(
                        folder.name, ep["episode"], [round(e["lead"], 1) for e in estimates], flush=True
                    )
            if all(len(set(e["episode"] for e in done[k])) >= wait_for for k in folders):
                break
            if time.monotonic() > timeout:
                raise TimeoutError("对局尚未完成")
            if not updated:
                time.sleep(1)
        client.send("quit")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--logdir", type=Path, required=True)
    cli.add_argument("--base", type=Path, default=ROOT / "external" / "local")
    cli.add_argument("--wait-for", type=int, default=0)
    cli.add_argument("--early", action="store_true", help="只估第 30 手的局面，便于大批量开局审计")
    args = vars(cli.parse_args())
    if args.pop("early"):
        MILESTONES = (30,)
    run(**args)
