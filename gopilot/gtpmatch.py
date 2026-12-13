"""Matched 19-line Go experiments against local GTP engines, one process per game."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .logs import Log, move
from .network import ROOT, Engine
from .rules import KOMI, PASS, SIZE, State
from .search import choose, search

COLS = "ABCDEFGHJKLMNOPQRST"
STARTS = (
    (),
    ("Q16", "D4", "D16", "Q4"),
    ("Q16", "D16", "D4", "Q4"),
    ("R16", "D17", "Q4", "D4"),
    ("D16", "Q16", "Q3", "C4"),
)
KATA = "https://katagotraining.org/networks/"
LEELA = "https://zero.sjeng.org/index.html"
# Fixed before playing. Visits differ across models so wall times are in the
# same range; these are not hard time limits and visits are not interchangeable.
MODELS = {
    "b6": ("KataGo B6", "kata/b6.txt.gz", 6, KATA),
    "b10": ("KataGo B10", "kata/b10.txt.gz", 3, KATA),
    "lz57": ("Leela Zero #57", "leela/c83e1b6e.gz", 24, LEELA),
    "lz75": ("Leela Zero #75", "leela/66650b15.gz", 8, LEELA),
}
LIMIT = 722


def vertex(a):
    if a == PASS:
        return "pass"
    if not 0 <= a < PASS:
        raise ValueError("GTP index out of range")
    return COLS[a % SIZE] + str(SIZE - a // SIZE)


def point(v):
    v = v.strip().upper()
    if v == "PASS":
        return PASS
    if not re.fullmatch(r"[A-HJ-T](?:[1-9]|1[0-9])", v):
        raise ValueError(f"Unexpected GTP vertex: {v!r}")
    return (SIZE - int(v[1:])) * SIZE + COLS.index(v[0])


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def deadline(*_):
    raise TimeoutError("GTP 引擎未在 60 秒内回应")


class GTP:
    def __init__(self, proc, trace):
        self.p = proc
        self.trace = trace

    def send(self, cmd):
        self.trace.write("> " + cmd + "\n")
        print(cmd, file=self.p.stdin, flush=True)
        signal.alarm(60)
        try:
            lines = []
            while True:
                line = self.p.stdout.readline()
                if line == "":
                    raise RuntimeError(f"GTP engine closed during {cmd}")
                self.trace.write(line)
                if not line.strip():
                    if lines:
                        break
                    continue
                lines.append(line.rstrip())
        finally:
            signal.alarm(0)
        response = "\n".join(lines)
        if not response.startswith("="):
            raise RuntimeError(f"{cmd!r}: {response[:150]}")
        return response[1:].strip()


@contextmanager
def opponent(key, base, visits, seed, path, ep):
    _, rel, _, _ = MODELS[key]
    model = base / rel
    home = path / "engine-home"
    home.mkdir(exist_ok=True)
    if key.startswith("b"):
        exe = base / "kata/build/katago"
        cmd = [
            exe,
            "gtp",
            "-model",
            model,
            "-config",
            ROOT / "external/katago.cfg",
            "-override-config",
            f"maxVisits={visits},nnRandSeed={seed},searchRandSeed={seed}",
        ]
    else:
        exe = base / "leela/leelaz"
        cmd = [
            exe,
            "--gtp",
            "--noponder",
            "--timemanage",
            "off",
            "--seed",
            str(seed),
            "-t",
            "1",
            "-v",
            str(visits),
            "-r",
            "0",
            "-q",
            "-w",
            model,
        ]
    old = signal.signal(signal.SIGALRM, deadline)
    try:
        with (
            (path / f"gtp-{ep:02d}.txt").open("w") as transcript,
            (path / f"engine-{ep:02d}.log").open("w") as err,
        ):
            p = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                bufsize=1,
                cwd=home,
                env={
                    **os.environ,
                    "HOME": str(home),
                    "VECLIB_MAXIMUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                },
            )
            try:
                client = GTP(p, transcript)
                name = client.send("name")
                version = client.send("version")
                if name != ("KataGo" if key.startswith("b") else "Leela Zero"):
                    raise ValueError(name)
                client.send("boardsize 19")
                client.send("clear_board")
                client.send("komi 7.5")
                if name == "KataGo":
                    rules = json.loads(client.send("kata-get-rules"))
                    if rules["scoring"] != "AREA" or rules["suicide"] or rules["ko"] != "SIMPLE":
                        raise ValueError(rules)
                yield client, version
                client.send("quit")
            finally:
                p.stdin.close()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                p.stdout.close()
    finally:
        signal.signal(signal.SIGALRM, old)


def sgf(ep, our_side, opp, actions, score):
    black, white = ("GoPilot", opp) if our_side == 1 else (opp, "GoPilot")
    result = ("B+" if score > 0 else "W+") + str(abs(score))
    out = [
        f"(;GM[1]FF[4]CA[UTF-8]AP[GoPilot:1]SZ[19]KM[7.5]PB[{black}]PW[{white}]RE[{result}]GN[Game {ep}]C[Area, simple ko, no suicide. No dead stones removed.]"
    ]
    for i, a in enumerate(actions):
        xy = "" if a == PASS else chr(97 + a % SIZE) + chr(97 + a // SIZE)
        out.append(f";{'BW'[i % 2]}[{xy}]")
    return "\n".join(out) + ")\n"


def game(net, log, client, ep, side, opening, sims, mix):
    s = State()
    trace = []
    actions = []
    elapsed = [[], []]
    start = time.perf_counter()
    last_update = start - 1
    while s.ply < LIMIT and s.passes < 2:
        log.check()
        colour = "b" if s.turn == 1 else "w"
        ours = s.turn == side
        pi = value = None
        if s.ply < len(opening):
            a = point(opening[s.ply])
            client.send(f"play {colour} {vertex(a)}")
            source = "opening"
            ms = 0.0
        else:
            tic = time.perf_counter()
            if ours:
                source = "candidate"
                if s.legal():
                    pi, value, prior = search(net, [s], sims=sims, explore=False, mix=mix)[0]
                    a = choose(pi, prior)
                else:
                    a = PASS
                ms = (time.perf_counter() - tic) * 1000
                client.send(f"play {colour} {vertex(a)}")
            else:
                source = "opponent"
                a = point(client.send("genmove " + colour))
                ms = (time.perf_counter() - tic) * 1000
            elapsed[0 if ours else 1].append(ms)
        row = dict(move(ep, s, pi, a, value, ms), source=source)
        trace.append(row)
        actions.append(a)
        if time.perf_counter() - last_update > 0.3:
            log.display(row, net.updates)
            last_update = time.perf_counter()
        # In standard external games a player without legal placements must
        # pass, unlike the local app which can immediately end the match.
        if a == PASS and not s.legal():
            s = State(s.black, s.white, -s.turn, -1, s.passes + 1, s.ply + 1, PASS)
        else:
            s = s.play(a)
    duration = time.perf_counter() - start
    trace.append(move(ep, s))
    return s, trace, actions, elapsed, duration


def run(key, out, base, checkpoint, pairs=5, sims=32, seed=17000, visits=None, port=-1):
    if SIZE != 19 or KOMI != 7.5:
        raise ValueError("请设置 GOPILOT_SIZE=19")
    if not (1 <= pairs <= len(STARTS) and sims > 0 and (visits is None or visits > 0)):
        raise ValueError("预算或开局数错误")
    opponent_name, rel, standard, url = MODELS[key]
    visits = visits or standard
    base, out = Path(base).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"非空记录目录 {out}")
    net = Engine.load(checkpoint, "cpu")
    net.predict([State().features()])
    log = Log(out, "eval", port)
    margins = []
    times = [[], []]
    nlimit = 0
    mix = 0.32
    status = "stopped"
    metadata = dict(
        opponent=opponent_name,
        url=url,
        visits=visits,
        sims=sims,
        budget=f"{visits} 次访问上限 · 单线程",
        seed=seed,
        checkpoint=Path(checkpoint).name,
        checkpoint_sha256=checksum(checkpoint),
        weight=rel,
        weight_sha256=checksum(base / rel),
        mix=mix,
        updates=net.updates,
        komi=KOMI,
        size=SIZE,
        max_ply=LIMIT,
        device="cpu",
        model=key,
    )
    try:
        for ep in range(1, 2 * pairs + 1):
            pair = (ep + 1) // 2
            side = 1 if ep % 2 else -1
            opening = STARTS[pair - 1]
            with opponent(key, base, visits, seed + pair, out, ep) as (client, version):
                s, trace, actions, ms, seconds = game(net, log, client, ep, side, opening, sims, mix)
            score = s.score()
            margin = side * score
            finish = "passes" if s.passes == 2 else "limit"
            nlimit += int(finish == "limit")
            (out / f"game-{ep:02d}.sgf").write_text(sgf(ep, side, opponent_name, actions, score))
            log.rows("moves.jsonl", trace)
            log.display(trace[-1], net.updates)
            log.record(
                ep,
                opponent_name,
                side,
                score,
                s.ply,
                seconds,
                net.updates,
                margin=margin,
                finish=finish,
                pair=pair,
                seed=seed + pair,
                opening=opening,
                our_ms=float(np.mean(ms[0])),
                their_ms=float(np.mean(ms[1])),
                truncated=finish == "limit",
            )
            margins.append(margin)
            for old, new in zip(times, ms):
                old.extend(new)
            log.summary(
                **metadata,
                version=version,
                pairs=ep // 2,
                mean_score=float(np.mean(margins)),
                margins=margins,
                truncated=nlimit,
                our_ms=float(np.mean(times[0])),
                their_ms=float(np.mean(times[1])),
            )
            print(
                f"{key} {ep:02}/{2 * pairs} {'黑' if side == 1 else '白'} {margin:+.1f} 目 · {s.ply} 手 · {finish} · {seconds:.1f}s · 我方 {np.mean(ms[0]):.1f} 对方 {np.mean(ms[1]):.1f} ms",
                flush=True,
            )
        status = "done"
    finally:
        log.close(status)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="外部围棋引擎配对赛，使用 GOPILOT_SIZE=19")
    p.add_argument("key", choices=list(MODELS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, default=ROOT / "external" / "local")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "weights/policy-19.pt")
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--sims", type=int, default=32)
    p.add_argument("--visits", type=int)
    p.add_argument("--seed", type=int, default=17000)
    p.add_argument("--port", type=int, default=-1)
    run(**vars(p.parse_args()))
