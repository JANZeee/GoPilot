"""Atomic local progress and append-only game records."""

import json
import time
from pathlib import Path


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def move(ep, state, pi=None, a=-1, v=None, ms=0.0):
    return dict(
        episode=ep,
        ply=state.ply,
        board=state.array().tolist(),
        turn=state.turn,
        last=state.last,
        policy=pi.tolist() if pi is not None else [],
        action=int(a),
        value=float(v) if v is not None else None,
        ms=ms,
    )


class Log:
    def __init__(self, path, mode, port=-1, show=False):
        self.path = Path(path)
        self.path.mkdir(exist_ok=True, parents=True)
        if (self.path / "episodes.jsonl").exists():
            raise FileExistsError("新运行需要空日志目录")
        self.latest = {}
        self.mode = mode
        self.server = None
        self.wins = 0
        self.n = 0
        self.t = time.perf_counter()
        self.ready = 0.0
        self.pause = self.path / "PAUSE"
        self.stop = self.path / "STOP"
        if port >= 0:
            from .dashboard import serve

            self.server = serve(self.path, port)
            url = f"http://127.0.0.1:{self.server.server_port}/"
            print(url, flush=True)
            if show:
                import subprocess

                subprocess.run(["/usr/bin/open", url], check=True)
                time.sleep(0.85)

    def check(self):
        pause = self.pause.exists()
        while self.pause.exists() and not self.stop.exists():
            time.sleep(0.15)
        if self.stop.exists():
            raise KeyboardInterrupt
        return pause

    def rows(self, file, rows):
        with (self.path / file).open("a") as f:
            for row in rows:
                f.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                )

    def record(self, ep, opponent, side, score, steps, seconds, updates, loss=None, win=None, **extras):
        if win is None:
            win = side * score > 0
        self.wins += int(win)
        self.n += 1
        self.rows(
            "episodes.jsonl",
            [
                dict(
                    episode=ep,
                    mode=self.mode,
                    opponent=opponent,
                    side=side,
                    score=score,
                    win=bool(win),
                    reward=1 if win else -1,
                    steps=steps,
                    seconds=seconds,
                    updates=updates,
                    loss=loss,
                    **extras,
                )
            ],
        )

    def display(self, row, updates, photo=None, status="running"):
        if photo is not None:
            from PIL import Image

            tmp = self.path / "frame.tmp"
            Image.fromarray(photo).save(tmp, format="JPEG", quality=91)
            tmp.replace(self.path / "frame.jpg")
        self.latest = dict(row, status=status, mode=self.mode, updates=updates, image=photo is not None)
        write_json(self.path / "latest.json", self.latest)

    def summary(self, **kwargs):
        write_json(
            self.path / "summary.json",
            dict(
                mode=self.mode,
                games=self.n,
                wins=self.wins,
                rate=self.wins / max(1, self.n),
                seconds=time.perf_counter() - self.t,
                **kwargs,
            ),
        )

    def close(self, status="done"):
        if self.latest:
            self.latest["status"] = status
            write_json(self.path / "latest.json", self.latest)
        if self.server:
            self.server.shutdown()
            self.server.server_close()
