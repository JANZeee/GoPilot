"""No mouse input or live app is needed to test window recognition."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from gopilot import training
from gopilot.clip import model_path
from gopilot.desktop import game_over, settings, yourturn
from gopilot.logs import Log
from gopilot.network import ROOT, Engine
from gopilot.rules import State
from gopilot.vision import Reader, locate


def load(name):
    with Image.open(ROOT / "tests/fixtures" / f"{name}.png") as im:
        return np.asarray(im.convert("RGB"))


class WindowTest(unittest.TestCase):
    def test_distinct_menus(self):
        for n, expected in [
            ("sel13", (13, "Hard")),
            ("sel19", (19, "Hard")),
            ("medium", (9, "Medium")),
            ("hard", (9, "Hard")),
        ]:
            im = load(n)
            self.assertEqual(settings(im), expected)
            self.assertFalse(yourturn(im))
            self.assertIsNone(game_over(im))

    def test_shift_and_result(self):
        for n in ("more2", "empty", "mid19", "one19"):
            im = load(n)
            self.assertTrue(yourturn(im))
            self.assertIsNone(game_over(im))
            self.assertIsNone(settings(im))
        self.assertIs(game_over(load("lost")), False)
        for name in ("real-13", "real-first", "real-hard", "hard-series"):
            with Image.open(ROOT / "runs" / name / "result-001.png") as im:
                self.assertIs(game_over(np.array(im.convert("RGB"))), True)

    @unittest.skipUnless(model_path().exists(), "CLIP missing")
    def test_dense_19(self):
        im = load("mid19")
        board = Reader(size=19).read(im)
        self.assertEqual(board.shape, (19, 19))
        self.assertEqual(board[8, 15], -1)
        self.assertEqual(board[10, 4], 1)
        with self.assertRaises(ValueError):
            locate(im, 13)
        # This exact screenshot was independently captured at the interruption.
        moves = ROOT / "runs/real-19/moves.jsonl"
        if moves.exists():
            target = next(
                json.loads(s) for s in moves.read_text().splitlines() if json.loads(s)["ply"] == 244
            )
            np.testing.assert_array_equal(board, target["board"])

    def test_real_outcome_learning(self):
        s = State()
        history = []
        logdir = ROOT / "runs/real-hard"
        for row in map(json.loads, (logdir / "moves.jsonl").read_text().splitlines()):
            if row["action"] < 0 or row.get("source") == "count":
                continue
            if s.turn == 1:
                history.append((s, np.array(row["policy"])))
            s = s.play(row["action"])
        ep = json.loads((logdir / "episodes.jsonl").read_text())
        with tempfile.TemporaryDirectory() as out:
            engine = Engine.load(ROOT / "weights/policy.pt", "cpu", resume=True)
            before = engine.predict([State().features()])[0]
            log = Log(out, "play")
            loss = training.from_real_game(engine, history, s, ep["win"], log)
            restored = Engine.load(Path(out) / "latest.pt", "cpu", resume=True)
            self.assertTrue(np.isfinite(loss))
            self.assertEqual(restored.updates, 1224)
            self.assertFalse(np.array_equal(before, restored.predict([State().features()])[0]))
            self.assertEqual(
                json.loads((Path(out) / "losses.jsonl").read_text())["reward"], ep["reward"]
            )
