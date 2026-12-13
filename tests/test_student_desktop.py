"""Offline CLI and policy integration tests. Never launch or control the game."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _probe():
    """Exercise the 19-line path in a clean interpreter, with all UI calls stubbed."""
    from gopilot import __main__ as entry
    from gopilot import desktop
    from gopilot.rules import PASS, SIZE, State
    from gopilot.sgf import export_run
    from gopilot.student19 import Student

    assert SIZE == 19
    with (
        patch.object(desktop, "play") as runner,
        patch.object(Path, "is_file", return_value=True),
    ):
        for flags, budget, checkpoint in [
            (["--student", "--open"], 1, "student-19.pt"),
            (["--student", "--sims", "4", "--checkpoint", "alt.pt"], 4, "alt.pt"),
            ([], 48, "policy-19.pt"),
        ]:
            with patch.object(sys, "argv", ["gopilot", "play", "--size", "19", *flags]):
                entry.cli()
            kw = runner.call_args.kwargs
            assert kw["checkpoint"].name == checkpoint
            assert kw["sims"] == budget and kw["games"] == 1
            assert not kw["restart"] and kw["student"] == ("--student" in flags)
            if "--open" in flags:
                assert kw["show"] and kw["port"] == 0

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    seen = []

    class FakeWindow:
        reader = SimpleNamespace(encoder=SimpleNamespace(device="mps"))
        level = "Hard"
        grid = SimpleNamespace(crop=lambda image: image)

        def start(self, restart, level):
            assert not restart
            return frame

        def respond(self, state, action):
            after_black = state.play(action)
            answer = after_black.legal()[-1]
            return after_black.play(answer), answer, frame, None

        def count(self, state):
            assert state.ply == 12
            return frame, True

    class FakeStudent:
        updates = 3

        def decide(self, history, sims):
            assert sims == 1
            s = history[-1]
            seen.append([p.ply for p in history])
            assert s.turn == 1 and len(history) <= 8
            for before, after in pairwise(history):
                assert before.play(after.last) == after
            a = s.legal()[0]
            pi = np.zeros(PASS + 1, np.float32)
            pi[a] = 1
            return a, pi, 0.1

    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(desktop, "Desktop", return_value=FakeWindow()),
        patch.object(desktop, "escape"),
        patch.object(desktop, "launch", side_effect=AssertionError),
        patch.object(desktop.Q, "CGEventPost", side_effect=AssertionError),
        patch.object(desktop, "search", side_effect=AssertionError),
        patch.object(Student, "load", return_value=FakeStudent()) as load,
    ):
        out = Path(folder)
        desktop.play(out, student=True, max_plies=12)
        load.assert_called_once_with(ROOT / "weights/student-19.pt", device="cpu")
        assert seen == [list(range(max(0, p - 7), p + 1)) for p in range(0, 12, 2)]
        summary = json.loads((out / "summary.json").read_text())
        assert summary["student"] and summary["sims"] == 1 and summary["updates"] == 3
        assert not summary["learning"] and summary["mix"] is None
        export_run(out)
        assert (out / "game-001.sgf").exists()

    # Invalid outputs must not reach the guarded click path.
    bad = SimpleNamespace(decide=lambda *_: (PASS + 1, np.ones(PASS + 1), 0.0))
    try:
        desktop._student_move(bad, [State()], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid action accepted")


class StudentDesktopTests(unittest.TestCase):
    def test_no_automatic_restart_on_occupied_board(self):
        from PIL import Image

        from gopilot import desktop

        with Image.open(ROOT / "tests/fixtures/one19.png") as image:
            observed = np.array(image.convert("RGB"))
        window = object.__new__(desktop.Desktop)
        window.n = -1
        window.reader = SimpleNamespace(read=lambda _: np.array([1, -1]))
        with (
            patch.object(desktop, "capture", return_value=observed),
            patch.object(window, "click", side_effect=AssertionError) as click,
            self.assertRaisesRegex(RuntimeError, "已在对局中"),
        ):
            window.start()
        click.assert_not_called()

    def test_cli_and_history(self):
        command = (
            "import runpy; runpy.run_path('tests/test_student_desktop.py')['_probe']()"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", command],
            cwd=ROOT,
            env=dict(os.environ, GOPILOT_SIZE="19"),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_unsupported_modes_fail_before_game_import(self):
        stub = (
            "import sys, types; "
            "sys.modules['gopilot.desktop']=types.SimpleNamespace(play=lambda **kw:sys.exit(90)); "
            "from gopilot.__main__ import cli; cli()"
        )
        for args in (
            ["--size", "9"],
            ["--size", "13"],
            ["--learn"],
            ["--recover", "fake"],
        ):
            with self.subTest(args=args):
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", stub, "play", "--student", *args],
                    cwd=ROOT,
                    env=dict(os.environ, GOPILOT_SIZE="19"),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("--student", proc.stderr)

    def test_launcher_syntax_and_defaults(self):
        launcher = ROOT / "启动 19 路新版.command"
        subprocess.run(["/bin/zsh", "-n", launcher], check=True)
        command = launcher.read_text().splitlines()[-1]
        self.assertNotIn("--restart", command)
        for flag in ("--open", "--student", "--size 19", "--sims 1", "--games 1"):
            self.assertIn(flag, command)


if __name__ == "__main__":
    unittest.main()
