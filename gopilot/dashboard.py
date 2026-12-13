"""Read-only observation endpoints and local pause/resume/stop controls."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


def _valid_number(value):
    raise ValueError(f"nonfinite value: {value}")


def _load(raw):
    return json.loads(raw, parse_constant=_valid_number)


def _int(query, key, default=0):
    try:
        return max(0, int(query.get(key, [default])[0]))
    except (ValueError, TypeError):
        return default


class _Log:
    """Incremental JSONL index. Keep byte offsets instead of all the policy vectors."""

    def __init__(self, path: Path, moves=False):
        self.path, self.moves = path, moves
        self.rows, self.positions = [], defaultdict(list)
        self.inode, self.offset, self.generation, self.skipped = None, 0, 0, 0

    def refresh(self):
        if self.path.is_symlink() or not self.path.is_file():
            return
        stat = self.path.stat()
        if self.inode != stat.st_ino or stat.st_size < self.offset:
            self.rows.clear()
            self.positions.clear()
            self.inode, self.offset, self.skipped = stat.st_ino, 0, 0
            self.generation += 1
        if stat.st_size == self.offset:
            return
        with self.path.open("rb") as f:
            f.seek(self.offset)
            while self.offset < stat.st_size:
                start = self.offset
                raw = f.readline()
                if not raw.endswith(b"\n"):
                    break  # writer may be appending
                self.offset = f.tell()
                try:
                    row = _load(raw)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    if self.moves:
                        game = int(row["episode"])
                        self.positions[game].append(start)
                    else:
                        self.rows.append(row)
                except (KeyError, TypeError, ValueError, OverflowError):
                    self.skipped += 1

    def replay(self, game, start=0):
        if game not in self.positions or self.path.is_symlink():
            return []
        result = []
        with self.path.open("rb") as f:
            for pos in self.positions[game][start:]:
                f.seek(pos)
                result.append(_load(f.readline()))
        return result


class Run:
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.games = _Log(self.root / "episodes.jsonl")
        self.losses = _Log(self.root / "losses.jsonl")
        self.moves = _Log(self.root / "moves.jsonl", True)

    def state(self, query):
        with self.lock:
            self.games.refresh()
            self.losses.refresh()
            self.moves.refresh()
            version = (
                f"{self.games.inode}-{self.games.generation}-{self.moves.inode}-{self.moves.generation}"
            )
            start = _int(query, "since") if query.get("version") == [version] else 0
            if start > len(self.games.rows):
                start = 0
            latest, age, frame = {}, None, None
            path = self.root / "latest.json"
            try:
                if not path.is_symlink():
                    latest = _load(path.read_bytes())
                    age = max(0, time.time() - path.stat().st_mtime)
                    if latest.get("image"):
                        frame = str((self.root / "frame.jpg").stat().st_mtime_ns)
            except (OSError, ValueError):
                pass
            return dict(
                name=self.root.name,
                latest=latest,
                age=age,
                frame=frame,
                version=version,
                start=start,
                games=self.games.rows[start:],
                counts={k: len(v) for k, v in self.moves.positions.items()},
                losses=self.losses.rows.copy(),
                skipped=self.games.skipped + self.moves.skipped + self.losses.skipped,
                paused=(self.root / "PAUSE").exists(),
                stop=(self.root / "STOP").exists(),
            )

    def replay(self, query):
        with self.lock:
            self.moves.refresh()
            return self.moves.replay(_int(query, "episode"), _int(query, "start"))

    def control(self, action):
        with self.lock:
            pause, stop = self.root / "PAUSE", self.root / "STOP"
            if action == "stop":
                if not stop.exists():
                    stop.touch(exist_ok=False)
                pause.unlink(missing_ok=True)
            elif action == "pause" and not stop.exists():
                if not pause.exists():
                    pause.touch(exist_ok=False)
            elif action == "resume":
                pause.unlink(missing_ok=True)


def serve(run_dir: Path, port: int = 8766) -> ThreadingHTTPServer:
    """Start an HTTP server on loopback. The caller owns shutdown and server_close."""
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = Run(root)
    html = Path(__file__).with_name("dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _local(self, write=False):
            host = self.headers.get("Host")
            port = self.server.server_port
            valid = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if port == 80:
                valid |= {"127.0.0.1", "localhost"}
            return host in valid and (not write or self.headers.get("Origin") == "http://" + host)

        def _reply(self, body=b"", mime="text/plain", code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionError, TimeoutError):
                pass

        def do_GET(self):
            if not self._local():
                return self._reply(code=403)
            url = urlsplit(self.path)
            if url.path == "/":
                return self._reply(html, "text/html; charset=utf-8")
            if url.path in ("/api/state", "/api/moves"):
                query = parse_qs(url.query)
                value = run.state(query) if url.path == "/api/state" else run.replay(query)
                body = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
                return self._reply(body, "application/json")
            if url.path == "/frame.jpg":
                frame = root / "frame.jpg"
                if not frame.is_symlink():
                    try:
                        return self._reply(frame.read_bytes(), "image/jpeg")
                    except OSError:
                        pass
            self._reply(code=404)

        def do_POST(self):
            if not self._local(write=True):
                return self._reply(code=403)
            if self.path not in ("/api/pause", "/api/resume", "/api/stop"):
                return self._reply(code=404)
            try:
                run.control(self.path.rsplit("/", 1)[-1])
            except OSError:
                return self._reply(code=409)
            self._reply(code=204)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, name="gopilot-dashboard", daemon=True).start()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="查看 GoPilot 训练或实战记录")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error("指定的记录目录不存在")
    server = serve(args.run_dir, args.port)
    print(f"http://127.0.0.1:{server.server_port}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()
