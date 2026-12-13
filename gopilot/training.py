"""Warm-start on local tactics, then train on policy-improved self-play."""

import time
from pathlib import Path

import numpy as np

from .logs import Log, move
from .network import Engine
from .rules import MAX_PLY, PASS, SIZE, State
from .strategy import distribution, ownership, tactics


def records(history, final):
    owner = ownership(final)
    z = 1 if final.score() > 0 else -1
    return [(s.features(), pi, z * s.turn, owner * s.turn) for s, pi in history]


def arrays(examples):
    return tuple(np.asarray(v, dtype=np.float32) for v in zip(*examples))


def warmup(out, ngames=320, steps=550, dev="mps", seed=13, port=-1, show=False):
    engine = Engine(seed, dev)
    log = Log(out, "train", port, show)
    samples = []
    try:
        for i in range(ngames):
            log.check()
            t = time.perf_counter()
            s = State()
            hist = []
            while not s.terminal() and s.ply < MAX_PLY:
                logits = tactics(s)
                pi = distribution(logits, 0.72)
                hist.append((s, pi))
                a = int(engine.rng.choice((PASS + 1), p=distribution(logits, 1.1)))
                s = s.play(a)
            samples.extend(records(hist, s))
            engine.games += 1
            if i % 25 == 0 or i == ngames - 1:
                log.rows("moves.jsonl", [move(i + 1, old, p) for old, p in hist] + [move(i + 1, s)])
            log.record(i + 1, "战术示范", 1, s.score(), s.ply, time.perf_counter() - t, 0)
            if (i + 1) % 40 == 0:
                log.display(move(i + 1, s), engine.updates)
                print("示范", i + 1, len(samples), flush=True)
        buf = arrays(samples)
        del samples
        engine.stage = "imitation"
        for j in range(0, steps, 50):
            log.check()
            losses = engine.learn(buf, min(steps - j, 50), lr=0.002 if j < steps * 0.8 else 0.0008)
            engine.save(log.path / "latest.pt")
            log.rows(
                "losses.jsonl",
                [
                    dict(
                        updates=engine.updates,
                        loss=losses[0],
                        policy=losses[1],
                        value=losses[2],
                        ownership=losses[3],
                    )
                ],
            )
            log.display(move(ngames, s), engine.updates)
            print(
                engine.device,
                engine.updates,
                "loss",
                np.round(losses, 4),
                round(time.perf_counter() - log.t, 2),
                flush=True,
            )
        log.summary(
            size=SIZE,
            updates=engine.updates,
            stage=engine.stage,
            samples=len(buf[0]),
            device=engine.device,
            seed=seed,
        )
    finally:
        log.close()


def selfplay(engine, n, sims, log, offset, mix, trace):
    from .search import sample, search

    games = [State() for _ in range(n)]
    result = []
    histories = [[] for _ in range(n)]
    active = list(range(n))
    start = time.perf_counter()
    while active:
        log.check()
        start_step = time.perf_counter()
        predictions = search(engine, [games[i] for i in active], sims, True, mix)
        ms = (time.perf_counter() - start_step) * 1000 / len(active)
        remaining = []
        for j, (pi, v, pri) in zip(active, predictions):
            s = games[j]
            a = sample(pi, pri, engine.rng, s.ply)
            histories[j].append((s, pi))
            if j == active[0] or trace:
                row = move(offset + j + 1, s, pi, a, v, ms)
                if trace or j == 0:
                    log.rows("moves.jsonl", [row])
                if j == active[0] and time.monotonic() - log.ready > 0.15:
                    log.display(row, engine.updates)
                    log.ready = time.monotonic()
            games[j] = after = s.play(a)
            if after.terminal() or after.ply >= MAX_PLY:
                result.extend(records(histories[j], after))
                if trace or j == 0:
                    log.rows("moves.jsonl", [move(offset + j + 1, after)])
            else:
                remaining.append(j)
        active = remaining
    return result, games, time.perf_counter() - start


def train(
    out,
    checkpoint,
    rounds=6,
    parallel=32,
    sims=12,
    steps=90,
    lr=0.0007,
    dev="mps",
    port=-1,
    show=False,
    mix=0.32,
    trace=False,
):
    engine = Engine.load(checkpoint, dev, resume=True)
    log = Log(out, "train", port, show)
    prior = engine.updates
    initial = [p.detach().cpu().clone() for p in engine.model.parameters()]
    total = 0
    r = 0
    status = "stopped"
    try:
        while not rounds or r < rounds:
            log.check()
            examples, games, elapsed = selfplay(engine, parallel, sims, log, total, mix, trace)
            losses = engine.learn(arrays(examples), steps, batch={9: 192, 13: 128, 19: 64}[SIZE], lr=lr)
            engine.games += len(games)
            engine.stage = "selfplay"
            r += 1
            engine.save(log.path / "latest.pt")
            if r % 2 == 0 or r == rounds:
                engine.save(log.path / f"step-{engine.updates:06d}.pt")
            for g in games:
                total += 1
                log.record(
                    total,
                    "自我对弈",
                    1,
                    g.score(),
                    g.ply,
                    elapsed,
                    engine.updates,
                    losses[0],
                    truncated=g.ply >= MAX_PLY and not g.terminal(),
                )
            log.display(move(total, games[-1]), engine.updates)
            log.rows(
                "losses.jsonl",
                [
                    dict(
                        round=r,
                        updates=engine.updates,
                        loss=losses[0],
                        policy=losses[1],
                        value=losses[2],
                        ownership=losses[3],
                        positions=len(examples),
                    )
                ],
            )
            delta = (
                sum(
                    float(((p.detach().cpu() - w) ** 2).sum())
                    for p, w in zip(engine.model.parameters(), initial)
                )
                ** 0.5
            )
            log.summary(
                size=SIZE,
                rounds=r,
                updates=engine.updates,
                start_updates=prior,
                stage=engine.stage,
                sims=sims,
                parallel=parallel,
                steps_per_round=steps,
                lr=lr,
                mix=mix,
                device=engine.device,
                weight_delta=delta,
                checkpoint=Path(checkpoint).name,
                games_total=engine.games,
            )
            print(
                "自我对弈",
                total,
                "局 · 更新",
                engine.updates,
                "· 本轮样本",
                len(examples),
                "· loss",
                np.round(losses, 3),
                "· 参数变化 L2",
                round(delta, 3),
                "· 耗时",
                round(elapsed, 2),
                flush=True,
            )
        status = "done"
    finally:
        log.close(status)


def from_real_game(engine, history, final, won, log):
    """Learn once a visually confirmed official result is available (agent is black)."""
    if not history or any(s.turn != 1 for s, _ in history):
        raise ValueError("实机训练需要已核对的黑方棋谱")
    # A win/loss is the signed value target, never inferred from an estimated lead.
    # The auxiliary ownership label follows only the observed final board.
    area = ownership(final)
    buf = arrays([(s.features(), pi, 1 if won else -1, area) for s, pi in history])
    loss = engine.learn(buf, steps=2, batch=32, lr=0.00008)
    engine.stage = "desktop"
    engine.games += 1
    engine.save(log.path / "latest.pt")
    log.rows(
        "losses.jsonl",
        [
            dict(
                updates=engine.updates,
                loss=loss[0],
                policy=loss[1],
                value=loss[2],
                ownership=loss[3],
                positions=len(history),
                reward=1 if won else -1,
            )
        ],
    )
    return loss[0]
