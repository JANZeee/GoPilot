"""Paired, color-swapped numerical evaluation. No exploration or optimization."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .logs import Log, move
from .network import Engine
from .rules import KOMI, MAX_PLY, PASS, SIZE, State
from .search import choose, search
from .strategy import tactics

_INTERIOR = tuple(SIZE * r + c for r in range(1, SIZE - 1) for c in range(1, SIZE - 1))


def opening(seed: int, pair: int) -> tuple[int, ...]:
    """Four alternating moves, avoiding edge points and immediate contact."""
    rng = np.random.default_rng([seed, pair, 0])
    candidates = list(_INTERIOR)
    actions = []
    for _ in range(4):
        a = candidates[int(rng.integers(len(candidates)))]
        actions.append(a)
        candidates = [b for b in candidates if b - a not in (0, 1, -1, SIZE, -SIZE)]
    return tuple(actions)


def _baseline(s, opponent, rng):
    if opponent == "tactics":
        priority = tactics(s)
        choices = np.flatnonzero(priority == priority.max())
    else:
        x = s.features().reshape(10, PASS)
        choices = np.flatnonzero((x[6] > 0) & (x[8] == 0))
        if not len(choices):
            choices = [PASS]
    pi = np.zeros(PASS + 1, np.float32)
    pi[choices] = 1.0 / len(choices)
    return int(rng.choice(choices)), pi, None


def _batch(ids, engine, other, opponent, seed, sims, mix, log, total):
    # Each pair has its own RNG stream. Both games start that stream at the
    # same point, independent of the execution order and the batch size.
    sides = {i: 1 if i % 2 else -1 for i in ids}
    openings = {i: opening(seed, (i + 1) // 2) for i in ids}
    rng = {i: np.random.default_rng([seed, (i + 1) // 2, 1]) for i in ids}
    positions, elapsed = {}, {}
    traces = {i: [] for i in ids if i <= 2 or i > total - 2}
    for i in ids:
        s = State()
        for a in openings[i]:
            if i in traces:
                traces[i].append(dict(move(i, s, a=a), source="opening"))
            s = s.play(a)
        positions[i] = s
    active = list(ids)
    start = perf_counter()
    while active:
        log.check()
        next_active = []
        # Group all positions for one network into a single batched PUCT call.
        groups = {True: [], False: []}
        for i in active:
            groups[sides[i] == positions[i].turn].append(i)
        for candidate, model in ((True, engine), (False, other)):
            group = groups[candidate]
            if not group:
                continue
            states = [positions[i] for i in group]
            tick = perf_counter()
            if model is None:
                selected = [_baseline(positions[i], opponent, rng[i]) for i in group]
            else:
                values = search(model, states, sims=sims, explore=False, mix=mix)
                selected = [(choose(pi, prior), pi, v) for pi, v, prior in values]
            ms = 1000.0 * (perf_counter() - tick) / len(group)
            for i, s, (a, pi, value) in zip(group, states, selected):
                display = i == active[0] and perf_counter() >= log.ready
                if i in traces or display:
                    row = dict(
                        move(i, s, pi, a, value, ms), source="candidate" if candidate else "opponent"
                    )
                    if i in traces:
                        traces[i].append(row)
                    if display:
                        log.display(row, engine.updates)
                        log.ready = perf_counter() + 0.15
                positions[i] = after = s.play(a)
                if after.terminal() or after.ply >= MAX_PLY:
                    elapsed[i] = perf_counter() - start
                else:
                    next_active.append(i)
        active = sorted(next_active)
    for i in ids:
        s = positions[i]
        if i in traces:
            log.rows("moves.jsonl", traces[i] + [move(i, s)])
        score = s.score()
        truncated = not s.terminal()
        log.record(
            i,
            opponent,
            sides[i],
            score,
            s.ply,
            elapsed[i],
            engine.updates,
            pair=(i + 1) // 2,
            opening=openings[i],
            seed=seed,
            margin=score * sides[i],
            truncated=truncated,
        )
        yield sides[i], score * sides[i], truncated
    log.display(move(ids[-1], positions[ids[-1]]), engine.updates)


def evaluate(
    out,
    checkpoint,
    opponent="tactics",
    pairs=30,
    sims=8,
    seed=17000,
    dev="mps",
    port=-1,
    show=False,
    mix=0.32,
    parallel=32,
):
    """Evaluate two games per seeded opening. Return the written summary.

    episode.score is always black's margin, episode.margin and summary.mean_score
    are from the evaluated engine's perspective. Positions that reach MAX_PLY
    without a natural finish use current area and are explicitly flagged.
    """
    if pairs < 1 or parallel < 1 or sims < 0 or seed < 0 or not 0 <= mix <= 1:
        raise ValueError("Invalid pair count, batch size, simulations, seed, or mix")
    engine = Engine.load(checkpoint, dev)
    engine.model.eval()
    if str(opponent) in ("random", "tactics"):
        other = None
    else:
        other = Engine.load(opponent, dev)
        other.model.eval()
    name = Path(opponent).name
    log = Log(out, "eval", port, show)
    status = "stopped"
    results = []
    total = pairs * 2
    try:
        for start in range(1, total + 1, parallel):
            ids = range(start, min(start + parallel, total + 1))
            results.extend(_batch(ids, engine, other, name, seed, sims, mix, log, total))
            margins = [m for _, m, _ in results]
            capped = [m for _, m, truncated in results if truncated]
            colors = {}
            for label, side in (("black", 1), ("white", -1)):
                by_side = [m for c, m, _ in results if c == side]
                wins = sum(m > 0 for m in by_side)
                colors[label] = dict(
                    games=len(by_side),
                    wins=wins,
                    rate=wins / len(by_side) if by_side else None,
                    mean_score=sum(by_side) / len(by_side) if by_side else None,
                )
            log.summary(
                size=SIZE,
                komi=KOMI,
                checkpoint=Path(checkpoint).name,
                opponent=name,
                pairs=log.n // 2,
                seed=seed,
                sims=sims,
                mix=mix,
                parallel=parallel,
                max_ply=MAX_PLY,
                updates=engine.updates,
                device=engine.device,
                stage=engine.stage,
                opponent_updates=other.updates if other else None,
                mean_score=sum(margins) / len(margins),
                scores=margins,
                truncated=len(capped),
                truncated_scores=capped,
                **colors,
            )
            print(
                f"评估 {log.n}/{total} · 胜 {log.wins}/{log.n} · 平均分差 {sum(margins) / len(margins):+.2f} · 达手数上限 {len(capped)}",
                flush=True,
            )
        status = "done"
        return json.loads((log.path / "summary.json").read_text())
    finally:
        log.close(status)
