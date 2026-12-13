"""Batched PUCT. All edge Q statistics are from the parent player's perspective."""

import math

import numpy as np

from .rules import PASS, SIZE
from .strategy import distribution, static_value, tactics


class Node:
    __slots__ = ("s", "children", "p", "vis", "q", "value", "count")

    def __init__(self, s):
        self.s = s
        self.children = {}
        self.p = None
        self.count = 0

    def expand(self, logits, value, mix):
        s = self.s
        hints = tactics(s)
        valid = hints > -1000
        # Fuse shape and capturing heuristics with the policy head in logit space.
        combined = (1 - mix) * logits + mix * hints
        combined[~valid] = -1e5
        self.p = distribution(combined, 0.93)
        self.value = 0.83 * float(value) + 0.17 * static_value(s)
        self.vis = np.zeros((PASS + 1), np.float32)
        self.q = np.full((PASS + 1), self.value - 0.10, np.float32)

    def descend(self):
        path = []
        node = self
        while node.p is not None:
            u = node.p * (1.8 * math.sqrt(node.count + 1)) / (node.vis + 1)
            idx = int((node.q + u + (node.p == 0) * (-10.0)).argmax())
            child = node.children.get(idx)
            if child is None:
                child = Node(node.s.play(idx))
                node.children[idx] = child
            path.append((node, idx))
            node = child
        return node, path


def backup(path, value):
    for node, a in reversed(path):
        value = -value
        node.count += 1
        node.vis[a] += 1
        node.q[a] += (value - node.q[a]) / node.vis[a]


def search(engine, states, sims=16, explore=False, mix=0.32):
    """One simultaneous traversal per live board per round."""
    if not states or any(s.terminal() for s in states):
        raise ValueError("search requires nonterminal positions")
    roots = [Node(s) for s in states]
    n = len(roots)
    batch = max(8, (n + 7) // 8 * 8) if n > 1 else 1
    x = np.zeros((batch, 10, SIZE, SIZE), dtype=np.float32)
    for k in range(sims + 1):
        leaves = []
        for root in roots:
            leaf, path = root.descend()
            if leaf.s.terminal():
                backup(path, 1.0 if leaf.s.score() * leaf.s.turn > 0 else -1.0)
            else:
                x[len(leaves)] = leaf.s.features()
                leaves.append((leaf, path))
        if leaves:
            logits, vs = engine.predict(x)
            for i, (leaf, path) in enumerate(leaves):
                leaf.expand(logits[i], vs[i], mix)
                if explore and k == 0:
                    ids = np.flatnonzero(leaf.p > 0)
                    noise = engine.rng.dirichlet(np.full(len(ids), 0.22))
                    leaf.p[ids] = 0.80 * leaf.p[ids] + 0.20 * noise
                backup(path, leaf.value)
    result = []
    for root in roots:
        if sims:
            target = root.vis / float(sims)
            v = float(root.q @ target)
        else:
            target, v = root.p, root.value
        result.append((target, max(-1.0, min(1.0, v)), root.p))
    return result


def choose(pi, pri):
    return int((pi + pri * 1e-5).argmax())


def sample(pi, pri, rng, ply):
    if ply < 18:
        return int(rng.choice((PASS + 1), p=pi))
    if ply < 42:
        p = pi**2
        return int(rng.choice((PASS + 1), p=p / p.sum()))
    return choose(pi, pri)
