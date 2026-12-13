"""Fresh 19-line teacher self-play. No game records or evaluation openings are inputs.

From the GoPilot root:
    GOPILOT_SIZE=19 python -m gopilot.teacher19 --games 24 --workers 3
    GOPILOT_SIZE=19 python -m gopilot.teacher19 --check
Results appear atomically in runs/course19-teacher. The temperature changes
sampling only. policy stores the full untempered B10 distribution after masking
illegal moves and correcting for the precision of the GTP text output.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

import numpy as np

from .rules import SIZE, PASS, KOMI, State

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/course19-teacher"
BIN = ROOT / "external/local/kata/build/katago"
MODEL = ROOT / "external/local/kata/b10.txt.gz"
CONFIG = ROOT / "external/katago.cfg"
COLS = "ABCDEFGHJKLMNOPQRST"
LIMIT = 722
TEMPS = ((80, 1.), (180, .68), (260, .34), (LIMIT, .18))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def vertex(a):
    return "pass" if a == PASS else COLS[a % SIZE] + str(SIZE - a // SIZE)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def teacher(seed):
    """One isolated native CPU process per game. GTP has no shared history."""
    home = OUT / "engine-home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HOME=str(home), TMPDIR=str(home),
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
    args = [BIN, "gtp", "-model", MODEL, "-config", CONFIG, "-override-config",
            f"nnRandSeed={seed},searchRandSeed={seed},nnRandomize=false,numSearchThreads=1"]
    with (home / f"{seed}.log").open("w") as err:
        p = subprocess.Popen(args, cwd=home, env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=err, bufsize=0)
        def rpc(message):
            p.stdin.write((message + "\n").encode("ascii"))
            answer = bytearray()
            while not answer.endswith(b"\n\n"):
                if not select.select([p.stdout], [], [], 30)[0]:
                    raise TimeoutError(f"KataGo timed out on {message}")
                block = os.read(p.stdout.fileno(), 65536)
                if not block:
                    raise RuntimeError(f"KataGo exited on {message}; see {err.name}")
                answer.extend(block)
            require(answer.startswith(b"="), f"GTP {message}: {answer[:180]!r}")
            return answer[1:].decode().strip()
        try:
            require(rpc("name") == "KataGo", "Unexpected GTP engine")
            version = rpc("version")
            require("b10c128" in version, "Expected B10")
            rpc("boardsize 19")
            rpc("clear_board")
            rpc("komi 7.5")
            rules = json.loads(rpc("kata-get-rules"))
            require(rules["scoring"] == "AREA" and rules["ko"] == "SIMPLE"
                    and not rules["suicide"] and rules["tax"] == "NONE", "Unexpected rules")
            yield rpc, version
            rpc("quit")
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()


def parse(answer, s):
    lines = answer.splitlines()
    idx = lines.index("policy")
    fields = dict(x.split() for x in lines[:idx])
    require(fields["symmetry"] == "0", "Unexpected rotation")
    key, pass_prob = lines[idx+SIZE+1].split()
    require(key == "policyPass", "Missing pass prior")
    raw = np.fromstring(" ".join(lines[idx+1:idx+SIZE+1] + [pass_prob]), sep=" ")
    require(raw.shape == (PASS+1,), "Incorrect policy dimensions")
    # GTP rows run from 19 down to 1. NAN denotes an unavailable move.
    allowed = np.zeros(PASS+1, dtype=bool)
    allowed[s.legal()] = True
    allowed[PASS] = True
    require(not np.any(np.isfinite(raw[:PASS]) & (s.array().reshape(-1) != 0)),
            "KataGo policy is not aligned with the replay grid")
    pi = np.where(allowed & np.isfinite(raw), raw, 0.)
    total = pi.sum()
    require(np.all(pi >= 0) and abs(total - 1.) < .001, f"Unusable policy mass {total}")
    pi /= total
    win, loss, lead = (float(fields[k]) for k in ("whiteWin", "whiteLoss", "whiteLead"))
    require(0 <= win <= 1 and 0 <= loss <= 1 and np.isfinite(lead), "Bad soft labels")
    return pi, (win - loss) * -s.turn, lead * -s.turn


def advance(s, a):
    if a == PASS and not s.legal():
        return State(s.black, s.white, -s.turn, -1, s.passes+1, s.ply+1, PASS)
    return s.play(a)


def game(number, seed):
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    s = State()
    actions, policies, values, leads = [], [], [], []
    with teacher(seed) as (rpc, version):
        while s.passes < 2 and s.ply < LIMIT:
            pi, value, lead = parse(rpc("kata-raw-nn 0"), s)
            temperature = next(temp for end, temp in TEMPS if s.ply < end)
            sampling = np.power(pi, 1. / temperature)
            a = int(rng.choice(PASS+1, p=sampling/sampling.sum()))
            after = advance(s, a)
            color = "b" if s.turn == 1 else "w"
            rpc(f"play {color} {vertex(a)}")
            actions.append(a)
            policies.append(pi)
            values.append(value)
            leads.append(lead)
            s = after
    path = OUT / f"game-{number:03d}.npz"
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, actions=np.array(actions, np.int16),
                            policy=np.array(policies, np.float32),
                            value=np.array(values, np.float32), lead=np.array(leads, np.float32))
    tmp.replace(path)
    return dict(game=number, seed=seed, version=version, steps=s.ply,
                truncated=s.passes < 2, score=s.score(), seconds=time.monotonic()-start,
                sha256=sha(path))


def check_file(path):
    with np.load(path, allow_pickle=False) as data:
        actions, pi, value, lead = (data[k] for k in ("actions", "policy", "value", "lead"))
    t = len(actions)
    require(0 < t <= LIMIT and actions.dtype == np.int16 and actions.shape == (t,), "Actions")
    require(pi.shape == (t, PASS+1) and value.shape == lead.shape == (t,), "Label shape")
    require(all(x.dtype == np.float32 and np.isfinite(x).all() for x in (pi, value, lead)), "Labels")
    require((np.abs(value) <= 1.).all() and (pi >= 0).all()
            and np.allclose(pi.sum(1), 1., atol=1e-6), "Policy normalization or value")
    s = State()
    for a, row in zip(actions, pi):
        require(s.passes < 2 and 0 <= a <= PASS and row[a] > 0, "Invalid action")
        allowed = set(s.legal()) | {PASS}
        require(set(np.flatnonzero(row)) <= allowed, "Illegal target mass")
        s = advance(s, int(a))
    require(s.passes == 2 or s.ply == LIMIT, "Incomplete game")
    info = json.loads(path.with_suffix(".json").read_text())
    require(info["sha256"] == sha(path) and info["steps"] == t, "Archive hash or length")
    require(info["score"] == s.score() and info["truncated"] == (s.passes < 2),
            "Final board or truncation")
    return t


def check_labels():
    """Asymmetric reference coordinates catch flips and a skipped GTP column."""
    require([vertex(a) for a in (0, 1, 8, 18, 342, 360, 361)]
            == ["A19", "B19", "J19", "T19", "A1", "T1", "pass"], "GTP coordinates")
    # A synthetic parser test only. This never writes training data.
    policy = ["0.0"] * PASS
    policy[1], policy[8], policy[342] = "NAN", "0.25", "0.625"
    rows = [" ".join(policy[i:i+SIZE]) for i in range(0, PASS, SIZE)]
    raw = "\n".join(["symmetry 0", "whiteWin 0.70", "whiteLoss 0.20", "whiteLead 3.5",
                     "policy", *rows, "policyPass 0.125"])
    for turn in (1, -1):
        pi, value, lead = parse(raw, State(black=2, turn=turn))
        require(np.allclose(pi[[1, 8, 342, PASS]], [0., .25, .625, .125]), "Policy coordinates")
        require(np.isclose(value, -.5*turn) and lead == -3.5*turn, "Relative perspectives")


def collect(games=24, workers=3, seed=519000):
    require(games > 0 and 1 <= workers <= 3 and seed >= 0, "Bad collection parameters")
    OUT.mkdir(parents=True, exist_ok=True)
    config = dict(seed=seed, per_game_seed="seed+1-based game number",
                  start="empty board", command="kata-raw-nn 0", board=SIZE, komi=KOMI,
                  policy="A19..T19,A18..T18,...,A1..T1,pass (GTP omits I)",
                  value="(whiteWin-whiteLoss)*(-turn)", lead="whiteLead*(-turn)",
                  temperature=[list(x) for x in TEMPS], max_ply=LIMIT,
                  model=str(MODEL.relative_to(ROOT)), model_sha256=sha(MODEL),
                  executable_sha256=sha(BIN), config_sha256=sha(CONFIG),
                  numpy=np.__version__, threads_per_worker=1)
    settings = OUT / "parameters.json"
    if settings.exists():
        require(json.loads(settings.read_text()) == config, "Resume parameters changed")
    else:
        atomic_json(settings, config)
    prior = {}
    for n in range(1, games+1):
        record = OUT / f"game-{n:03d}.json"
        archive = record.with_suffix(".npz")
        if record.exists() and archive.exists():
            row = json.loads(record.read_text())
            require(row["sha256"] == sha(archive), f"Corrupt data {archive.name}")
            prior[n] = row
    def progress():
        summary = dict(games=len(prior), target=games, workers=workers,
                       samples=sum(x["steps"] for x in prior.values()),
                       truncated=sum(x["truncated"] for x in prior.values()))
        atomic_json(OUT / "summary.json", summary)
        print(summary, flush=True)
    progress()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(game, n, seed+n) for n in range(1, games+1) if n not in prior]
        for task in as_completed(tasks):
            row = task.result()
            number = row["game"]
            atomic_json(OUT / f"game-{number:03d}.json", row)
            prior[number] = row
            progress()


if __name__ == "__main__":
    require(SIZE == 19 and KOMI == 7.5, "Run with GOPILOT_SIZE=19")
    parser = argparse.ArgumentParser(description="B10 19 路独立自我对弈采集")
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=519000)
    parser.add_argument("--check", action="store_true", help="逐局重放并校验数组和合法性")
    args = parser.parse_args()
    if args.check:
        check_labels()
        files = sorted(OUT.glob("game-*.npz"))
        require(files, "No completed games")
        print("Verified", len(files), "games,", sum(check_file(f) for f in files), "positions")
    else:
        collect(args.games, args.workers, args.seed)
