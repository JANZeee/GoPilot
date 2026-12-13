"""Frozen paired 19-line tests, default Leela Zero #57, optional other opponents.

Run python -m gopilot.exam19 --role baseline --workers 2 --out runs/exam-baseline
or supply --role rl --checkpoint weights/... --sims 4. Never trains a network.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ["GOPILOT_SIZE"] = "19"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import torch

from .gtpmatch import (
    LIMIT,
    MODELS,
    STARTS,
    checksum,
    game,
    point,
    sgf,
    vertex,
)
from .gtpmatch import opponent as gtp_opponent
from .logs import Log, move
from .network import ROOT, Engine
from .rules import KOMI, PASS, SIZE, State

MANIFEST = ROOT / "external/exam19.json"
FROZEN = ROOT / "weights/policy-19.pt"
LOCK = "f3f05015090e97ca57e01cabdf45ab5f1b402e1652a7d2f5e0d00675555ee7db"
OLD_SHA = "29aedc7a301ff938bd98f78acc8ed575e65f564da0e5626a9a55a3f653cb215e"
WEIGHT_SHA = {
    "lz57": "0d021b331ab6fd0786c085f50519937d2eee2701c7647d1780f1cbb727647551",
    "lz75": "2cd04bd4a445b265c9c6990115ee6918faf49c5ffcc216f3539bb8561edebd8d",
    "b6": "48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb",
    "b10": "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4",
}
LABEL = {
    "baseline": "原版 GoPilot",
    "transfer": "迁移学习",
    "imitation": "模仿学习",
    "rl": "强化学习",
}
MIX = 0.32


def _key(state):
    board = state.array()
    return min(np.rot90(b, i).tobytes() for b in (board, board.T) for i in range(4))


def signature(opening):
    """Board equivalence under all rotations and reflections, including transpositions."""
    state = State()
    for v in opening:
        a = point(v)
        if a == PASS:
            raise ValueError("预设开局禁止停着")
        state = state.play(a)
    return _key(state)


def openings(dev=False):
    if (
        SIZE != 19
        or KOMI != 7.5
        or MODELS["lz57"][2] != 24
        or checksum(MANIFEST) != LOCK
    ):
        raise ValueError("19 路评测配置或预注册的开局清单已改变")
    data = json.loads(MANIFEST.read_text())
    seen = {signature(xs) for xs in STARTS}
    for xs in data["exam"] + data["dev"]:
        if len(xs) not in (6, 8):
            raise ValueError("开局长度错误")
        for n in range(4, len(xs) + 1, 2):
            key = signature(xs[:n])
            if key in seen:
                raise ValueError("开局与历史题或其他题对称重复")
            seen.add(key)
    return (data["dev"], data["dev_seed"]) if dev else (data["exam"], data["seed"])


def _advance(state, a):
    if a == PASS and not state.legal():
        return State(
            state.black,
            state.white,
            -state.turn,
            -1,
            state.passes + 1,
            state.ply + 1,
            PASS,
        )
    return state.play(a)


def audit_teacher(folder):
    """Check a completed teacher collection separately from training, without writing files."""
    folder = Path(folder)
    files = sorted(folder.glob("game-*.npz"))
    if not files:
        raise ValueError("未找到教师棋谱")
    reserved = {signature(xs) for split in (False, True) for xs in openings(split)[0]}
    positions = 0
    for path in files:
        state = State()
        with np.load(path, allow_pickle=False) as data:
            actions = data["actions"]
        for action in actions:
            state = _advance(state, int(action))
            positions += 1
            if (state.black | state.white).bit_count() in (6, 8) and _key(
                state
            ) in reserved:
                raise ValueError(f"{path.name} 第 {state.ply} 手与保留开局相同")
    return {"games": len(files), "positions": positions, "overlaps": 0}


class WorkerLog:
    """Only the coordinator may append to shared files."""

    def __init__(self, out):
        self.pause = out / "PAUSE"
        self.stop = out / "STOP"

    check = Log.check

    def display(self, *_):
        pass


def student_game(net, log, client, ep, side, opening, sims):
    history = [State()]
    trace, actions = [], []
    elapsed = [[], []]
    start = time.perf_counter()
    while len(actions) < LIMIT and history[-1].passes < 2:
        log.check()
        state = history[-1]
        colour = "b" if state.turn == 1 else "w"
        ours = state.turn == side
        pi = value = None
        if state.ply < len(opening):
            a = point(opening[state.ply])
            source, ms = "opening", 0.0
        else:
            tic = time.perf_counter()
            if ours:
                source = "candidate"
                if state.legal():
                    a, pi, value = net.decide(history, sims)
                    a = int(a)
                    pi = np.asarray(pi, dtype=np.float32)
                    if (
                        pi.shape != (PASS + 1,)
                        or not np.isfinite(pi).all()
                        or not np.isfinite(value)
                    ):
                        raise ValueError("无效策略或估值")
                else:
                    a = PASS
            else:
                source = "opponent"
                a = point(client.send("genmove " + colour))
            ms = (time.perf_counter() - tic) * 1000
            elapsed[0 if ours else 1].append(ms)
        nxt = _advance(state, a)
        if source != "opponent":
            client.send(f"play {colour} {vertex(a)}")
        trace.append(dict(move(ep, state, pi, a, value, ms), source=source))
        actions.append(a)
        history.append(nxt)
    trace.append(move(ep, history[-1]))
    return history[-1], trace, actions, elapsed, time.perf_counter() - start


def initialize(role, checkpoint, digest):
    global _net
    torch.set_num_threads(1)
    if checksum(checkpoint) != digest:
        raise ValueError("启动期间权重发生变化")
    if role == "baseline":
        _net = Engine.load(checkpoint, "cpu")
        _net.predict([State().features()])
    else:
        from .student19 import Student

        _net = Student.load(Path(checkpoint), device="cpu")


@torch.inference_mode()
def evaluate(job):
    role, ep, opening, seed, sims, base, out, key = job
    name, _, visits, _ = MODELS[key]
    side = 1 if ep % 2 else -1
    np.random.seed(seed)
    torch.manual_seed(seed)
    log = WorkerLog(out)
    log.check()
    updates = int(_net.updates)
    with gtp_opponent(key, base, visits, seed, out, ep) as (client, version):
        args = _net, log, client, ep, side, opening, sims
        result = game(*args, MIX) if role == "baseline" else student_game(*args)
    state, trace, actions, ms, seconds = result
    if int(_net.updates) != updates:
        raise RuntimeError("评测过程中模型更新步数变化")
    score = state.score()
    (out / f"game-{ep:02d}.sgf").write_text(sgf(ep, side, name, actions, score))
    finish = "passes" if state.passes == 2 else "limit"
    row = {
        "ep": ep,
        "opponent": name,
        "side": side,
        "score": score,
        "steps": state.ply,
        "seconds": seconds,
        "updates": updates,
        "margin": side * score,
        "finish": finish,
        "pair": (ep + 1) // 2,
        "seed": seed,
        "opening": opening,
        "our_ms": float(np.mean(ms[0])),
        "their_ms": float(np.mean(ms[1])),
        "truncated": finish == "limit",
    }
    return version, trace, row, ms


def run(
    role,
    out,
    checkpoint=None,
    sims=None,
    workers=2,
    dev=False,
    pairs=None,
    base=ROOT / "external/local",
    opponent="lz57",
):
    starts, seed = openings(dev)
    name, weight, visits, url = MODELS[opponent]
    sims = (32 if role == "baseline" else 4) if sims is None else sims
    pairs = len(starts) if pairs is None else pairs
    if not (1 <= pairs <= len(starts) and workers > 0 and sims > 0):
        raise ValueError("开局数、进程数或搜索预算错误")
    if role != "baseline" and checkpoint is None:
        raise ValueError("必须提供学生模型 --checkpoint")
    checkpoint = Path(checkpoint or FROZEN).resolve()
    digest = checksum(checkpoint)
    if role == "baseline" and (digest != OLD_SHA or sims != 32):
        raise ValueError("基线使用冻结的 policy-19.pt 与 32 次搜索")
    base, out = Path(base).resolve(), Path(out).resolve()
    digest_opp = checksum(base / weight)
    if digest_opp != WEIGHT_SHA[opponent]:
        raise ValueError(f"{name} 权重校验失败")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"请指定空目录，保护已有成绩 {out}")
    jobs = [
        (
            role,
            ep,
            starts[(ep - 1) // 2],
            seed + (ep + 1) // 2,
            sims,
            base,
            out,
            opponent,
        )
        for ep in range(1, pairs * 2 + 1)
    ]
    metadata = {
        "label": LABEL[role],
        "role": role,
        "split": "dev" if dev else "exam",
        "opening_sha256": LOCK,
        "workers": workers,
        "opponent": name,
        "url": url,
        "visits": visits,
        "sims": sims,
        "budget": f"{visits} 次访问上限 · 单线程",
        "seed": seed,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest,
        "weight": weight,
        "weight_sha256": digest_opp,
        "mix": MIX if role == "baseline" else None,
        "komi": KOMI,
        "size": SIZE,
        "max_ply": LIMIT,
        "device": "cpu",
        "model": opponent,
        "resign": False,
        "ponder": False,
        "planned_pairs": pairs,
    }
    log = Log(out, "eval")
    margins, times, truncated = [], [[], []], 0
    status = "stopped"
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(role, checkpoint, digest),
    )
    try:
        for version, trace, row, ms in pool.map(evaluate, jobs):
            ep, margin = row["ep"], row["margin"]
            margins.append(margin)
            truncated += int(row["truncated"])
            for total, current in zip(times, ms):
                total.extend(current)
            log.rows("moves.jsonl", trace)
            log.display(trace[-1], row["updates"])
            log.record(**row)
            log.summary(
                **metadata,
                version=version,
                pairs=ep // 2,
                updates=row["updates"],
                mean_score=float(np.mean(margins)),
                margins=margins,
                truncated=truncated,
                our_ms=float(np.mean(times[0])),
                their_ms=float(np.mean(times[1])),
            )
            print(
                f"{role} {ep}/{len(jobs)} {'黑' if row['side'] == 1 else '白'} {margin:+.1f} 目 "
                f"{row['steps']} 手 {row['seconds']:.1f}s  累计 {log.wins}/{ep} 胜",
                flush=True,
            )
        if checksum(checkpoint) != digest or checksum(base / weight) != digest_opp:
            raise RuntimeError("运行期间磁盘权重变化")
        status = "done"
    finally:
        if status != "done":
            log.stop.touch()
        pool.shutdown(wait=True, cancel_futures=True)
        log.close(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="19 路预注册换色评测，默认 Leela Zero #57"
    )
    parser.add_argument("--opponent", choices=WEIGHT_SHA, default="lz57")
    parser.add_argument("--role", choices=LABEL, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sims", type=int)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--base", type=Path, default=ROOT / "external/local")
    run(**vars(parser.parse_args()))
