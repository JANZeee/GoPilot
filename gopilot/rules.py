"""Immutable 9x9, 13x13 or 19x19 positions with simple ko and area scoring.

Bit i is the intersection at row i // SIZE, column i % SIZE, starting at top left.
No UI, model, or mutable global game state is involved in a rollout.
"""

import os
from dataclasses import dataclass
from functools import cached_property
from operator import index

import numpy as np

SIZE = int(os.environ.get("GOPILOT_SIZE", "9"))
if SIZE not in (9, 13, 19):
    raise ValueError("GOPILOT_SIZE must be 9, 13, or 19")
PASS = SIZE * SIZE
MAX_PLY = int(1.5 * PASS) + 1
_PLANE_BYTES = (PASS + 7) // 8
KOMI = {9: 5.5, 13: 6.5, 19: 7.5}[SIZE]
_ALL = (1 << PASS) - 1
_LEFT = sum(1 << i for i in range(0, PASS, SIZE))
_RIGHT = _LEFT << (SIZE - 1)
_EAST = _ALL ^ _LEFT
_WEST = _ALL ^ _RIGHT
_BITS = tuple(1 << i for i in range(PASS))


def _adj(b):
    return ((b << 1) & _EAST) | ((b >> 1) & _WEST) | ((b << SIZE) & _ALL) | (b >> SIZE)


_NEAR = tuple(_adj(b) for b in _BITS)
_DIAG = tuple(
    (((b << SIZE) | (b >> SIZE)) << 1 & _EAST) | (((b << SIZE) | (b >> SIZE)) >> 1 & _WEST)
    for b in _BITS
)
_EYE_MIN = tuple(3 if d.bit_count() == 4 else d.bit_count() for d in _DIAG)


def _points(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def _groups(mask):
    """Yield each connected component and its orthogonal neighborhood."""
    while mask:
        group = mask & -mask
        near = _NEAR[group.bit_length() - 1]
        while more := near & mask & ~group:
            group |= more
            near = _adj(group)
        mask ^= group
        yield group, near


def _unpack(masks):
    # Each row is an independent little-endian bit plane padded to a whole byte.
    packed = b"".join(b.to_bytes(_PLANE_BYTES, "little") for b in masks)
    raw = np.frombuffer(packed, dtype=np.uint8).reshape(len(masks), _PLANE_BYTES)
    return np.unpackbits(raw, axis=1, count=PASS, bitorder="little")


@dataclass(frozen=True)
class State:
    black: int = 0
    white: int = 0
    turn: int = 1
    ko: int = -1
    passes: int = 0
    ply: int = 0
    last: int = -1

    def __post_init__(self):
        if self.black & self.white or (self.black | self.white) & ~_ALL:
            raise ValueError("Overlapping or out-of-bounds stones")
        if self.turn not in (1, -1) or not (-1 <= self.ko < PASS):
            raise ValueError("Invalid side to play or ko index")
        if not (-1 <= self.last <= PASS) or self.passes < 0 or self.ply < 0:
            raise ValueError("Invalid move metadata")

    @cached_property
    def _chains(self):
        """Friendly and opposing chains, reused by the tactical prior."""
        own, enemy = (self.black, self.white) if self.turn == 1 else (self.white, self.black)
        return tuple(_groups(own)), tuple(_groups(enemy))

    @cached_property
    def _analysis(self):
        """Analyze all candidate moves together, once per expanded node.

        A move is non-suicidal iff it touches an empty point, joins a friendly
        chain with at least two liberties, or captures an enemy chain.
        """
        own, enemy = (self.black, self.white) if self.turn == 1 else (self.white, self.black)
        empty = _ALL ^ (own | enemy)
        legal = _adj(empty) & empty
        own_atari = enemy_atari = 0
        captures = {}
        for group, near in self._chains[0]:
            libs = near & empty
            count = libs.bit_count()
            if count == 1:
                own_atari |= group
            elif count > 1:
                legal |= libs
        for group, near in self._chains[1]:
            libs = near & empty
            if libs.bit_count() == 1:
                enemy_atari |= group
                legal |= libs
                a = libs.bit_length() - 1
                captures[a] = captures.get(a, 0) | group
        if self.ko >= 0:
            legal &= ~_BITS[self.ko]
        if self.passes >= 2:
            legal = 0
        return own, enemy, empty, legal, own_atari, enemy_atari, captures

    def legal(self) -> list[int]:
        """Legal placements in ascending row-major order, excluding PASS."""
        return list(_points(self._analysis[3]))

    def terminal(self) -> bool:
        return self.passes >= 2 or not self._analysis[3]

    def play(self, a: int) -> "State":
        try:
            a = index(a)
        except TypeError as exc:
            raise ValueError("Move must be an integer") from exc
        own, enemy, empty, legal, _, _, captures = self._analysis
        if not legal:
            raise ValueError("Game already finished")
        if a == PASS:
            return State(self.black, self.white, -self.turn, -1, self.passes + 1, self.ply + 1, PASS)
        if not 0 <= a < PASS or not (legal & _BITS[a]):
            raise ValueError(f"Illegal placement {a}")
        removed = captures.get(a, 0)
        # Simple ko applies only when a new singleton takes one enemy stone
        # and has exactly that vacated point as its sole liberty.
        ko = -1
        if removed.bit_count() == 1 and not (_NEAR[a] & (own | empty)):
            ko = removed.bit_length() - 1
        own |= _BITS[a]
        enemy ^= removed
        black, white = (own, enemy) if self.turn == 1 else (enemy, own)
        return State(black, white, -self.turn, ko, 0, self.ply + 1, a)

    def score(self) -> float:
        """Black area minus white area and komi. Shared regions are neutral.

        Stones still on the board count as alive. There is no latent dead-stone
        classifier or search through the actual game's data.
        """
        score = self.black.bit_count() - self.white.bit_count()
        for region, near in _groups(_ALL ^ (self.black | self.white)):
            touches_black = bool(near & self.black)
            touches_white = bool(near & self.white)
            score += region.bit_count() * (touches_black - touches_white)
        return score - KOMI

    def array(self) -> np.ndarray:
        """Return a detached, absolute-color int8 grid (+1 black, -1 white)."""
        planes = _unpack((self.black, self.white))
        return np.subtract(planes[0], planes[1], dtype=np.int8).reshape(SIZE, SIZE)

    def features(self) -> np.ndarray:
        """Return detached float32 planes, relative to the side to play.

        own, enemy, ko, last, own atari stones, enemy atari stones, legal,
        capture size / 4 (capped), conservative simple eyes, black to play.
        """
        own, enemy, empty, legal, ours, theirs, captures = self._analysis
        ko = _BITS[self.ko] if self.ko >= 0 else 0
        last = _BITS[self.last] if 0 <= self.last < PASS else 0
        eyes = 0
        for a in _points(empty & ~_adj(_ALL ^ own)):
            if (_DIAG[a] & own).bit_count() >= _EYE_MIN[a]:
                eyes |= _BITS[a]
        turn = _ALL if self.turn == 1 else 0
        planes = _unpack((own, enemy, ko, last, ours, theirs, legal, 0, eyes, turn))
        x = planes.astype(np.float32)
        for a, removed in captures.items():
            if legal & _BITS[a]:
                x[7, a] = min(4, removed.bit_count()) * 0.25
        return x.reshape(10, SIZE, SIZE)


def from_array(board, turn=1, ko=-1, passes=0, ply=0, last=-1) -> State:
    board = np.asarray(board)
    if board.shape != (SIZE, SIZE) or not ((board == 1) | (board == 0) | (board == -1)).all():
        raise ValueError(f"Expected a {SIZE}×{SIZE} grid containing 1, 0 or -1")
    black = int.from_bytes(np.packbits(board == 1, bitorder="little").tobytes(), "little")
    white = int.from_bytes(np.packbits(board == -1, bitorder="little").tobytes(), "little")
    return State(black, white, index(turn), index(ko), index(passes), index(ply), index(last))
