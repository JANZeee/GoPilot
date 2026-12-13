"""Public-board tactical priors. Search and demonstration data use no app data."""

import math

import numpy as np

from .rules import _BITS, _DIAG, _NEAR, PASS, SIZE, State, _adj, _groups, _points


def _edge(i):
    r, c = divmod(i, SIZE)
    return min(r, c, SIZE - 1 - r, SIZE - 1 - c)


EDGE = [_edge(i) for i in range(PASS)]
SHAPE = [(-1.7, -0.34, 0.5, 0.45, 0.25)[min(4, v)] for v in EDGE]

# Compare game progress by occupancy fraction, preserving the 9x9 thresholds.
_OPEN, _SHAPE, _LATE, _PASS, _DENSE = (round(k * PASS / 81) for k in (16, 25, 48, 45, 66))


def _quiet_value(a, phase, diagonals):
    """Fixed terms for moves with no orthogonally adjacent stones."""
    n = _NEAR[a].bit_count()
    value = SHAPE[a] * (1.0 if phase < _SHAPE else 0.42)
    value += 0.34 * min(3, n)
    value += 0.28 * bool(diagonals & 1) + 0.25 * bool(diagonals & 2)
    if not (diagonals & 2) and phase > _LATE:
        value -= 1.7
    if n == 2:
        value -= 0.9
    if not diagonals and phase < _OPEN:
        value += 0.6
    return value


# Four occupancy phases and four diagonal color combinations.
_QUIET = [
    [[_quiet_value(a, p, d) for a in range(PASS)] for d in range(4)]
    for p in (0, _OPEN, _SHAPE, _LATE + 1)
]


def tactics(s: State):
    """Logit offsets favoring captures, escaping atari and safe connections."""
    own, enemy, empty, legal, ours, theirs, captures = s._analysis
    pri = np.full(PASS + 1, -1e4, np.float32)
    stones = (own | enemy).bit_count()
    friends = [None] * PASS
    attack = [0.0] * PASS
    for group, n in s._chains[0]:
        libs = n & empty
        detail = (group, libs, group.bit_count(), libs.bit_count())
        for i in _points(group):
            friends[i] = detail
    for group, n in s._chains[1]:
        libs = n & empty
        if libs.bit_count() == 2:
            for a in _points(libs):
                attack[a] = attack[a] + 0.55 + min(1.2, 0.24 * group.bit_count())
    sensible = 0
    highest = -100.0
    contact = _adj(own | enemy)
    phase = (stones >= _OPEN) + (stones >= _SHAPE) + (stones > _LATE)
    quiet = _QUIET[phase]
    for a in _points(legal & ~contact):
        diag = _DIAG[a]
        value = quiet[bool(diag & own) + 2 * bool(diag & enemy)][a]
        pri[a] = value
        if value > -0.8:
            sensible = 1
        if value > highest:
            highest = value
    scale = 1.0 if stones < _SHAPE else 0.42
    for a in _points(legal & contact):
        ne = _NEAR[a]
        bits = _BITS[a]
        ally = ne & own
        hostile = ne & enemy
        taken = captures.get(a, 0)
        libs = ne & (empty | taken)
        size = 1
        joins = 0
        rescue = 0
        already = 0
        adjacent = ally
        while adjacent:
            i = (adjacent & -adjacent).bit_length() - 1
            g, l, m, k = friends[i]
            adjacent &= ~g
            libs |= l
            already |= g
            size += m
            joins += 1
            if k == 1:
                rescue += m
        if taken:
            libs |= _adj(already) & taken
        n = (libs & ~bits).bit_count()
        ncap = taken.bit_count()
        value = SHAPE[a] * scale
        value += 0.34 * min(3, n) + 0.46 * bool(ally) + 0.32 * bool(hostile)
        value += 0.28 * bool(_DIAG[a] & own) + 0.25 * bool(_DIAG[a] & enemy)
        value += 0.54 * (joins >= 2) + min(2.2, attack[a])
        if ncap:
            value += 3.5 + 2.6 * math.log(ncap + 1)
        if n < 2:
            value -= min(11, 4.0 + 1.4 * size) if not ncap else (1.6 if size > 1 else 0.2)
        elif rescue:
            value += min(7.0, 2.4 + 1.6 * math.log(rescue + 1)) * (1.0 if n >= 3 else 0.65)
        if not hostile and not (ne & empty) and not ncap:
            value -= 7.0
        if not hostile and not (_DIAG[a] & enemy) and ally.bit_count() >= 2 and not rescue:
            value -= 2.1
        if not hostile and not (_DIAG[a] & enemy) and not rescue and stones > _LATE:
            value -= 1.7
        if n == 2 and not ally and not ncap:
            value -= 0.9
        if ncap or (n > 1 and value > -0.8):
            sensible += 1
        pri[a] = value
        if value > highest:
            highest = value
    # Endplay: stop when the remaining moves are self-atari or filling eyes.
    pri[PASS] = -1e4
    if s.ply >= _PASS and (
        not sensible or (s.passes and highest < 1.4) or (stones >= _DENSE and highest < 0.65)
    ):
        pri[PASS] = max(2.0, highest + 1.65)
    if not legal:
        pri[PASS] = 0.0
    return pri


def distribution(logits, temperature=1.0):
    p = np.exp((logits - logits.max()) / temperature)
    return p / p.sum()


def ownership(s):
    black, white = s.black, s.white
    empty = ((1 << PASS) - 1) ^ (black | white)
    for region, n in _groups(empty):
        if n & black and not n & white:
            black |= region
        elif n & white and not n & black:
            white |= region
    return State(black, white).array()


def static_value(s):
    """A low-weight search prior, always from the player-to-move perspective."""
    points = s.score()
    if s.terminal():
        return 1.0 if s.turn * points > 0 else -1.0
    _, _, _, _, ours, theirs, caps = s._analysis
    score = points * s.turn + 0.7 * (theirs.bit_count() - ours.bit_count())
    return math.tanh(score / (2 * SIZE))
