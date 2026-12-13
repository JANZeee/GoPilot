"""Rules examples and a slow, independent reference for legal placements."""

import random
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from gopilot.rules import PASS, State, from_array


def setup(black=(), white=(), **kwargs):
    grid = np.zeros(81, np.int8)
    grid[list(black)] = 1
    grid[list(white)] = -1
    return from_array(grid.reshape(9, 9), **kwargs)


def neighbors(i):
    r, c = divmod(i, 9)
    for a, b in [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
        if 0 <= a < 9 and 0 <= b < 9:
            yield a * 9 + b


def chain(board, i):
    stones = {i}
    queue = [i]
    freedoms = set()
    while queue:
        point = queue.pop()
        for other in neighbors(point):
            if board[other] == 0:
                freedoms.add(other)
            elif board[other] == board[i] and other not in stones:
                stones.add(other)
                queue.append(other)
    return stones, freedoms


def reference_move(board, a, color):
    """Place a stone, flood-fill enemies, then check for suicide."""
    if board[a]:
        return None
    after = board.copy()
    after[a] = color
    for i in neighbors(a):
        if after[i] == -color:
            group, libs = chain(after, i)
            if not libs:
                for j in group:
                    after[j] = 0
    if not chain(after, a)[1]:
        return None
    return after


class RulesTests(unittest.TestCase):
    def test_empty_and_roundtrip(self):
        s = State()
        self.assertEqual(s.legal(), list(range(81)))
        self.assertEqual(s.score(), -5.5)
        self.assertFalse(s.terminal())
        self.assertEqual(s.array().dtype, np.int8)
        self.assertEqual(s.features().dtype, np.float32)
        self.assertEqual(s.features().shape, (10, 9, 9))
        self.assertEqual(s.features()[9].sum(), 81)
        a = s.play(np.int64(80)).play(8)
        self.assertEqual(a.black, 1 << 80)
        self.assertEqual(a.white, 1 << 8)
        self.assertEqual(a.turn, 1)
        self.assertEqual(a.ply, 2)
        self.assertEqual(a.last, 8)
        grid = a.array()
        self.assertEqual(from_array(grid, ply=2, last=8), a)
        grid.fill(0)
        self.assertEqual(a.array()[8, 8], 1)
        with self.assertRaises(FrozenInstanceError):
            a.black = 0
        for move in (-1, 82, 8, 80, 0.3):
            with self.assertRaises(ValueError):
                a.play(move)
        for grid in (np.zeros((8, 9)), np.full((9, 9), 2)):
            with self.assertRaises(ValueError):
                from_array(grid)
        with self.assertRaises(ValueError):
            State(black=1, white=1)

    def test_no_edge_wrap_or_suicide(self):
        s = setup(black=[9], white=[7, 17])
        self.assertNotIn(8, s.legal())
        with self.assertRaises(ValueError):
            s.play(8)
        s = setup(black=[1], white=[9])
        self.assertIn(0, s.legal())
        s = setup(black=[1], white=[2, 10, 9])
        self.assertNotIn(0, s.legal())
        self.assertEqual(s.features()[4, 0, 1], 1)

    def test_multi_capture_and_clipping(self):
        s = setup(black=[2, 10, 18], white=[1, 9])
        self.assertEqual(s.features()[5].sum(), 2)
        self.assertEqual(s.features()[7, 0, 0], 0.5)
        after = s.play(0)
        self.assertEqual(after.white, 0)
        self.assertEqual(after.ko, -1)
        s = setup(black=[9, 10, 11, 12, 13, 14, 15], white=[0, 1, 2, 3, 4])
        self.assertEqual(s.features()[7, 0, 5], 1)
        self.assertEqual(s.play(5).white, 0)

    def test_simple_ko_and_relative_planes(self):
        s = setup(black=[1], white=[0, 10, 18])
        after = s.play(9)
        self.assertEqual(after.ko, 0)
        self.assertNotIn(0, after.legal())
        with self.assertRaises(ValueError):
            after.play(0)
        x = after.features().reshape(10, 81)
        self.assertEqual(x[0, 10], 1)
        self.assertEqual(x[1, 9], 1)
        self.assertEqual(x[2, 0], 1)
        self.assertEqual(x[3, 9], 1)
        self.assertEqual(x[5, 9], 1)
        self.assertEqual(x[6, 0], 0)
        self.assertEqual(x[7, 0], 0)
        self.assertEqual(x[9].sum(), 0)
        self.assertEqual(after.play(PASS).ko, -1)
        self.assertEqual(after.play(80).play(78).play(0).ko, 9)

    def test_score_area_and_neutral(self):
        s = setup(black=[1, 9], white=[79, 71])
        self.assertEqual(s.score(), -5.5)
        s = setup(black=[1, 9], white=[80])
        self.assertEqual(s.score(), -3.5)
        self.assertEqual(State().play(5).score(), 75.5)

    def test_eyes(self):
        basic = [30, 31, 32, 39, 41, 48, 49, 50]
        for stones, eye in [(basic, 1), (basic[1:], 1), (basic[1:-1], 0)]:
            self.assertEqual(setup(black=stones).features()[8, 4, 4], eye)
        self.assertEqual(setup(black=[1, 9]).features()[8, 0, 0], 0)
        self.assertEqual(setup(black=[1, 9, 10]).features()[8, 0, 0], 1)

    def test_termination(self):
        passed = State().play(8).play(PASS)
        self.assertEqual(passed.last, PASS)
        self.assertEqual(passed.features()[3].sum(), 0)
        self.assertFalse(passed.terminal())
        self.assertEqual(passed.play(80).passes, 0)
        end = passed.play(PASS)
        self.assertTrue(end.terminal())
        self.assertEqual(end.legal(), [])
        self.assertEqual(end.features()[6].sum(), 0)
        with self.assertRaises(ValueError):
            end.play(PASS)
        # One white chain with two eyes, black has no legal placement.
        surrounded = setup(white=[i for i in range(81) if i not in (0, 80)])
        self.assertTrue(surrounded.terminal())

    def test_randomized_vs_independent_oracle(self):
        rng = random.Random(639)
        seen, captures = 0, 0
        for _ in range(5):
            state, previous = State(), None
            for _ in range(105):
                board = state.array().ravel().tolist()
                moves = {}
                for a in range(81):
                    next_board = reference_move(board, a, state.turn)
                    # Only immediate board repetition is forbidden.
                    if next_board is not None and next_board != previous:
                        moves[a] = next_board
                self.assertEqual(state.legal(), list(moves))
                x = state.features().reshape(10, 81)
                self.assertEqual(np.flatnonzero(x[6]).tolist(), list(moves))
                for a, result in moves.items():
                    removed = board.count(-state.turn) - result.count(-state.turn)
                    self.assertEqual(x[7, a], min(4, removed) / 4)
                    captures += bool(removed)
                if not moves:
                    break
                a = rng.choice(list(moves))
                previous = board
                state = state.play(a)
                self.assertEqual(state.array().ravel().tolist(), moves[a])
                seen += 1
        self.assertGreater(seen, 300)
        self.assertGreater(captures, 30)


if __name__ == "__main__":
    unittest.main()
