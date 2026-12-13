"""Check each board size in a fresh interpreter, mirroring normal CLI use."""

import os
import subprocess
import sys
import unittest
from pathlib import Path


def _probe(n):
    import numpy as np

    from gopilot.arena import _baseline, opening
    from gopilot.rules import KOMI, MAX_PLY, PASS, SIZE, State, from_array
    from gopilot.search import choose, search
    from gopilot.strategy import ownership, static_value, tactics

    assert SIZE == n and PASS == n * n
    assert MAX_PLY == {9: 122, 13: 254, 19: 542}[n]
    assert KOMI == {9: 5.5, 13: 6.5, 19: 7.5}[n]
    s = State()
    assert s.legal() == list(range(PASS))
    assert s.array().shape == (n, n)
    assert s.features().shape == (10, n, n)
    assert s.score() == -KOMI
    assert s.play(PASS - 1).score() == PASS - KOMI
    assert s.play(PASS).play(PASS).terminal()

    # Corner ko with one captured white stone, plus the highest board bit.
    grid = np.zeros((n, n), np.int8)
    grid.flat[[0, n + 1, 2 * n]] = -1
    grid.flat[[1, PASS - 1]] = 1
    s = from_array(grid)
    np.testing.assert_array_equal(s.array(), grid)
    assert s.features().reshape(10, -1)[7, n] == 0.25
    after = s.play(n)
    assert after.ko == 0 and 0 not in after.legal()
    assert after.play(PASS).ko == -1
    assert after.array()[-1, -1] == 1
    assert after.features()[1, -1, -1] == 1
    assert after.features()[2, 0, 0] == 1
    # Ensure row wrapping cannot save an otherwise suicidal top-right play.
    blocked = State(black=1 << n, white=(1 << (n - 2)) | (1 << (2 * n - 1)))
    assert n - 1 not in blocked.legal()
    # The corner is black's territory. The remaining large region is neutral.
    corner = State(black=(1 << n) | 2, white=1 << (PASS - 1))
    assert corner.score() == 2 - KOMI
    assert ownership(corner).sum() == 2
    assert np.isfinite(static_value(corner))
    # A friendly chain with two eyes has no sensible action except passing.
    full = (1 << PASS) - 1
    alive = full ^ 1 ^ (1 << (PASS - 1))
    before_pass = round(45 * PASS / 81) - 1
    assert tactics(State(black=alive, ply=before_pass))[PASS] < -1000
    assert tactics(State(black=alive, ply=before_pass + 1)).argmax() == PASS

    rng = np.random.default_rng(917)
    s = State()
    for a in opening(123, 1):
        r, c = divmod(a, n)
        assert 0 < r < n - 1 and 0 < c < n - 1
        s = s.play(a)
    for _ in range(PASS):
        if s.terminal():
            break
        legal = s.legal()
        prior = tactics(s)
        assert prior.shape == (PASS + 1,) and np.isfinite(prior).all()
        assert np.flatnonzero(prior[:PASS] > -1000).tolist() == legal
        assert np.flatnonzero(s.features()[6]).tolist() == legal
        assert s.score() == ownership(s).sum() - KOMI
        s = s.play(int(rng.choice(legal)))

    class FixedNet:
        def predict(self, features):
            assert features.shape[1:] == (10, n, n)
            return np.zeros((len(features), PASS + 1), np.float32), np.zeros(len(features))

    for opponent in ("random", "tactics"):
        a, pi, _ = _baseline(after, opponent, rng)
        assert pi.shape == (PASS + 1,) and a in after.legal()
    pi, value, prior = search(FixedNet(), [after], sims=2)[0]
    assert pi.shape == prior.shape == (PASS + 1,)
    assert np.isfinite(value) and choose(pi, prior) in after.legal()


class BoardSizeTests(unittest.TestCase):
    def test_numerical_engines(self):
        root = Path(__file__).resolve().parents[1]
        for size in (9, 13, 19):
            with self.subTest(size=size):
                command = f"import runpy; runpy.run_path('tests/test_sizes.py')['_probe']({size})"
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", command],
                    cwd=root,
                    env=dict(os.environ, GOPILOT_SIZE=str(size)),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
