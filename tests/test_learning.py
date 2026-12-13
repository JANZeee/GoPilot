"""Fast CPU checks for policy/value training, PUCT and checkpoint continuation."""

import json
import math
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from gopilot.logs import Log
from gopilot.network import Engine
from gopilot.rules import PASS, State
from gopilot.search import Node, backup, choose, search
from gopilot.training import MAX_PLY, arrays, records, selfplay, train


def one_hot(move):
    p = np.zeros(82, dtype=np.float32)
    p[move] = 1
    return p


class SearchTests(unittest.TestCase):
    def test_backup_flips_sign_and_averages_edge_values(self):
        root = Node(State())
        reply = Node(root.s.play(40))
        for node in (root, reply):
            node.expand(np.zeros(82, np.float32), 0, 0.32)
        path = [(root, 40), (reply, 20)]
        backup(path, 0.75)
        self.assertAlmostEqual(root.q[40], 0.75)
        self.assertAlmostEqual(reply.q[20], -0.75)
        backup(path, -0.25)
        self.assertAlmostEqual(root.q[40], 0.25)
        self.assertAlmostEqual(reply.q[20], -0.25)
        self.assertEqual(root.count, 2)
        self.assertEqual(root.vis.sum(), 2)
        self.assertEqual(reply.vis[20], 2)
        self.assertEqual(reply.vis[40], 0)

    def test_prior_and_visit_targets_respect_illegal_placements(self):
        # Corner suicide at 0, two occupied neighbors, and a forbidden ko point.
        s = State(white=(1 << 1) | (1 << 9), ko=40)
        illegal = [0, 1, 9, 40]
        logits = np.zeros(82, np.float32)
        logits[illegal] = 500.0
        root = Node(s)
        root.expand(logits, 0.0, mix=0.0)
        self.assertTrue((root.p[illegal] == 0).all())
        self.assertAlmostEqual(float(root.p.sum()), 1.0, places=6)
        engine = Engine(seed=5, dev="cpu")
        states = [s, State(), State().play(5)]
        for sims in (0, 4):
            results = search(engine, states, sims=sims, explore=True)
            self.assertEqual(len(results), len(states))
            for state, (pi, value, prior) in zip(states, results):
                allowed = set(state.legal()) | {PASS}
                self.assertIn(choose(pi, prior), allowed)
                self.assertTrue(-1 <= value <= 1)
                for p in (pi, prior):
                    self.assertEqual(p.shape, (82,))
                    self.assertTrue(np.isfinite(p).all() and (p >= 0).all())
                    self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
                    self.assertTrue(set(np.flatnonzero(p)) <= allowed)
                if sims:
                    np.testing.assert_array_equal(pi * sims, np.rint(pi * sims))
        self.assertEqual(engine.updates, 0)
        with self.assertRaises(ValueError):
            search(engine, [State().play(PASS).play(PASS)], sims=1)

    def test_second_pass_uses_terminal_result_from_parent_perspective(self):
        # White has two eyes. Passing wins immediately and leaves black to play.
        full = (1 << 81) - 1
        s = State(white=full ^ 1 ^ (1 << 80), turn=-1, passes=1, last=PASS, ply=80)
        self.assertFalse(s.terminal())
        self.assertTrue(s.play(PASS).terminal())
        self.assertLess(s.score(), 0)
        pi, value, _ = search(Engine(dev="cpu"), [s], sims=1, mix=1.0)[0]
        self.assertEqual(pi[PASS], 1)
        self.assertEqual(value, 1.0)


class TrainingTests(unittest.TestCase):
    def test_targets_relative_to_player_to_move(self):
        s, history = State(), []
        for a in (0, 80, PASS, PASS):
            history.append((s, one_hot(a)))
            s = s.play(a)
        self.assertEqual(s.score(), -5.5)
        x, pi, outcome, area = arrays(records(history, s))
        self.assertEqual(x.shape, (4, 10, 9, 9))
        np.testing.assert_array_equal(np.argmax(pi, axis=1), [0, 80, PASS, PASS])
        np.testing.assert_array_equal(outcome, [-1, 1, -1, 1])
        for i in range(4):
            # All empty points touch both colors and are neutral.
            np.testing.assert_array_equal(area[i], s.array() * (1 if i % 2 == 0 else -1))

    def test_training_softmax_masks_illegal_points_after_augmentation(self):
        engine = Engine(seed=42, dev="cpu")
        with torch.no_grad():
            for parameter in engine.model.parameters():
                parameter.zero_()
        s = State(white=(1 << 1) | (1 << 9), ko=40)
        data = arrays(records([(s, one_hot(80))], s.play(80)))
        original = tuple(a.copy() for a in data)
        losses = engine.learn(data, steps=1, batch=4)
        # Zero logits give a uniform softmax over legal points and PASS only.
        self.assertAlmostEqual(losses[1], math.log(len(s.legal()) + 1), places=5)
        self.assertTrue(np.isfinite(losses).all())
        self.assertFalse(engine.model.training)
        self.assertEqual(engine.updates, 1)
        for a, b in zip(data, original):
            np.testing.assert_array_equal(a, b)

    def test_full_selfplay_produces_finite_legal_targets(self):
        engine = Engine(seed=7, dev="cpu")
        with TemporaryDirectory() as folder:
            log = Log(folder, "train")
            try:
                examples, games, _ = selfplay(engine, 2, 2, log, 0, 0.32, True)
            finally:
                log.close()
            rows = [json.loads(r) for r in (log.path / "moves.jsonl").read_text().splitlines()]
        self.assertEqual(len(games), 2)
        self.assertEqual(len(examples), sum(g.ply for g in games))
        self.assertEqual(len(rows), len(examples) + len(games))
        self.assertTrue(all(g.terminal() or g.ply == MAX_PLY for g in games))
        x, pi, z, area = arrays(examples)
        for target in (x, pi, z, area):
            self.assertEqual(target.dtype, np.float32)
            self.assertTrue(np.isfinite(target).all())
        self.assertTrue((pi >= 0).all())
        np.testing.assert_allclose(pi.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue((pi[:, :81][x[:, 6].reshape(-1, 81) == 0] == 0).all())
        self.assertTrue(np.isin(z, [-1, 1]).all())
        self.assertTrue(np.isin(area, [-1, 0, 1]).all())
        self.assertEqual(engine.updates, 0)

    def test_real_cpu_updates_and_exact_resume(self):
        # Compare uninterrupted two-round self-play against a restart after
        # round one. The latter reloads AdamW moments, sampler RNG and counters.
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            initial = Engine(seed=811, dev="cpu")
            initial.save(root / "start.pt")
            options = dict(dev="cpu", parallel=1, sims=1, steps=1, lr=0.001)
            train(root / "direct", root / "start.pt", rounds=2, **options)
            train(root / "first", root / "start.pt", rounds=1, **options)
            train(root / "resume", root / "first/latest.pt", rounds=1, **options)
            a = Engine.load(root / "direct/latest.pt", dev="cpu", resume=True)
            b = Engine.load(root / "resume/latest.pt", dev="cpu", resume=True)
            summary = json.loads((root / "resume/summary.json").read_text())
            self.assertGreater(summary["weight_delta"], 0.0)
            self.assertEqual(summary["start_updates"], 1)
            self.assertEqual(summary["updates"], 2)
        self.assertEqual((a.stage, a.updates, a.games), ("selfplay", 2, 2))
        self.assertEqual((a.stage, a.updates, a.games), (b.stage, b.updates, b.games))
        self.assertEqual(a.rng.bit_generator.state, b.rng.bit_generator.state)
        self.assertTrue(
            any(not torch.equal(x, y) for x, y in zip(initial.model.parameters(), a.model.parameters()))
        )
        for name, tensor in a.model.state_dict().items():
            self.assertTrue(torch.isfinite(tensor).all(), name)
            self.assertTrue(torch.equal(tensor, b.model.state_dict()[name]), name)
        left, right = a.opt.state_dict(), b.opt.state_dict()
        self.assertTrue(left["state"])
        self.assertEqual(left["param_groups"], right["param_groups"])
        self.assertEqual(left["state"].keys(), right["state"].keys())
        for key, optimizer_state in left["state"].items():
            for field in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(optimizer_state[field], right["state"][key][field]))
        observations = np.stack([State().features(), State().play(7).features()])
        for pred, resumed in zip(a.predict(observations), b.predict(observations)):
            np.testing.assert_array_equal(pred, resumed)


if __name__ == "__main__":
    unittest.main()
