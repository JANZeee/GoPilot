"""Reproducible paired evaluation with tiny deterministic test inference."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from gopilot import arena
from gopilot.rules import State, from_array


class FixtureEngine:
    updates = 3
    stage = "test"
    device = "cpu"

    def __init__(self):
        self.model = Mock()

    def predict(self, features):
        logits = np.zeros((len(features), 82), np.float32)
        return logits, np.zeros(len(features), np.float32)


class EvaluationTests(unittest.TestCase):
    def test_fixed_openings(self):
        openings = [arena.opening(17, i) for i in range(32)]
        self.assertEqual(openings, [arena.opening(17, i) for i in range(32)])
        self.assertEqual(len(set(openings)), 32)
        self.assertNotEqual(openings[0], arena.opening(18, 0))
        for start in openings:
            s = State()
            self.assertEqual(len(start), 4)
            for a in start:
                self.assertTrue(0 < a % 9 < 8 and 0 < a // 9 < 8)
                s = s.play(a)
            self.assertEqual(s.turn, 1)
            self.assertEqual(s.black.bit_count(), 2)
            self.assertEqual(s.white.bit_count(), 2)

    def test_baselines(self):
        rng = np.random.default_rng(54)
        grid = np.zeros((9, 9), dtype=np.int8)
        grid.flat[[1, 9, 10]] = 1
        s = from_array(grid)
        self.assertIn(0, s.legal())
        _, pi, _ = arena._baseline(s, "random", rng)
        self.assertEqual(pi[0], 0)
        self.assertEqual(np.count_nonzero(pi), len(s.legal()) - 1)
        grid[0, 0] = -1
        grid[1, 0] = 0
        action, _, _ = arena._baseline(from_array(grid), "tactics", rng)
        self.assertEqual(action, 9)

    def test_identical_networks_split_each_pair_and_replay(self):
        left, right = FixtureEngine(), FixtureEngine()
        with (
            TemporaryDirectory() as folder,
            redirect_stdout(StringIO()),
            patch.object(arena.Engine, "load", side_effect=[left, right]),
            patch.object(arena, "search", wraps=arena.search) as search,
            patch.object(arena, "MAX_PLY", 14),
        ):
            out = Path(folder)
            stats = arena.evaluate(
                out, "first.pt", "second.pt", pairs=2, sims=2, dev="cpu", mix=0.42, parallel=4
            )
            left.model.eval.assert_called_once()
            right.model.eval.assert_called_once()
            self.assertTrue(search.called)
            self.assertEqual({c.args[0] for c in search.call_args_list}, {left, right})
            for call in search.call_args_list:
                self.assertEqual(call.kwargs, dict(sims=2, explore=False, mix=0.42))
            self.assertEqual(stats["games"], 4)
            self.assertEqual(stats["black"]["games"], 2)
            self.assertEqual(stats["white"]["games"], 2)
            self.assertEqual(stats["mean_score"], 0)
            self.assertEqual(stats["wins"], 2)
            self.assertEqual(stats["truncated"], 4)
            self.assertEqual(stats["truncated_scores"], stats["scores"])
            self.assertEqual(json.loads((out / "latest.json").read_text())["status"], "done")
            games = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
            rows = [json.loads(line) for line in (out / "moves.jsonl").read_text().splitlines()]
            for first, second in zip(games[::2], games[1::2]):
                self.assertEqual(first["opening"], second["opening"])
                self.assertEqual(first["side"], -second["side"])
                self.assertEqual(first["score"], second["score"])
                self.assertEqual(first["margin"], -second["margin"])
            for g in games:
                replay = [r for r in rows if r["episode"] == g["episode"]]
                s = State()
                for row in replay[:-1]:
                    self.assertEqual(row["board"], s.array().tolist())
                    self.assertEqual(row["turn"], s.turn)
                    self.assertEqual(row["ply"], s.ply)
                    if s.ply < 4:
                        self.assertEqual(row["source"], "opening")
                    else:
                        self.assertAlmostEqual(sum(row["policy"]), 1.0)
                        self.assertEqual(row["source"] == "candidate", s.turn == g["side"])
                    s = s.play(row["action"])
                self.assertEqual(s.score(), g["score"])
                self.assertEqual(s.ply, g["steps"])
                self.assertEqual(replay[-1]["action"], -1)
                self.assertEqual(replay[-1]["board"], s.array().tolist())

    def test_independent_random_streams(self):
        with (
            TemporaryDirectory() as folder,
            redirect_stdout(StringIO()),
            patch.object(arena.Engine, "load", return_value=FixtureEngine()),
            patch.object(arena, "MAX_PLY", 18),
        ):
            for opponent in ("random", "tactics"):

                def run(batch):
                    target = Path(folder) / f"{opponent}-{batch}"
                    return arena.evaluate(
                        target, "net.pt", opponent, pairs=3, sims=0, dev="cpu", seed=1, parallel=batch
                    )

                serial, parallel = run(1), run(5)
                self.assertEqual(serial["scores"], parallel["scores"])
                self.assertEqual(serial["rate"], parallel["rate"])

    def test_invalid_configuration(self):
        for kwargs in ({"pairs": 0}, {"sims": -1}, {"parallel": 0}, {"mix": 1.1}):
            with self.assertRaises(ValueError):
                arena.evaluate("unused", "no-checkpoint.pt", **kwargs)


if __name__ == "__main__":
    unittest.main()
