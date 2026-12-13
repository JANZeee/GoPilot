"""Window-only perception and guarded Quartz input. Never inspect game data."""

import fcntl
import subprocess
import time
from pathlib import Path

import numpy as np
import Quartz as Q
from AppKit import NSWorkspace
from PIL import Image

from .logs import Log, move
from .network import ROOT, Engine
from .rules import MAX_PLY, PASS, SIZE, State
from .search import choose, search
from .vision import Reader, locate

APP = "Offline Games"
with np.load(ROOT / "assets/ui.npz") as f:
    UI = dict(f)


def windows():
    return Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenOnly, 0)


def capture(n):
    cg = Q.CGWindowListCreateImage(
        Q.CGRectNull,
        Q.kCGWindowListOptionIncludingWindow,
        n,
        Q.kCGWindowImageBoundsIgnoreFraming | Q.kCGWindowImageNominalResolution,
    )
    if not cg:
        # Retry via native window capture only while the original game window exists.
        from tempfile import TemporaryDirectory

        if not any(w.get("kCGWindowOwnerName") == APP and w["kCGWindowNumber"] == n for w in windows()):
            raise RuntimeError("游戏窗口不可用")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "board.png"
            subprocess.run(
                ["/usr/sbin/screencapture", "-x", "-o", "-l", str(n), str(dest)], check=True, timeout=5
            )
            with Image.open(dest) as im:
                return np.array(im.convert("RGB"))
    shape = Q.CGImageGetWidth(cg), Q.CGImageGetHeight(cg)
    data = Q.CGDataProviderCopyData(Q.CGImageGetDataProvider(cg))
    return np.asarray(
        Image.frombuffer("RGB", shape, data, "raw", "BGRX", Q.CGImageGetBytesPerRow(cg), 1)
    )


def find_game():
    return next(
        (
            w
            for w in windows()
            if w.get("kCGWindowOwnerName") == APP
            and w.get("kCGWindowName") in ("Go", APP)
            and w["kCGWindowBounds"]["Height"] > 400
        ),
        None,
    )


def coords(im):
    h, w = im.shape[:2]
    if h < 650 or w < 760:
        raise ValueError("请放大游戏窗口")
    return (w // 2 - 548, round((h - 802) / 2))


def matching(a, b, tol=0.017):
    return a.shape == b.shape and np.mean(a != b) < tol


TEMPLATES = {
    "settings": (9, "Medium"),
    "hard": (9, "Hard"),
    "sel9": (9, "Hard"),
    "reopen": (9, "Medium"),
    "sel13": (13, "Hard"),
    "sel19": (19, "Hard"),
    "med13": (13, "Medium"),
    "med19": (19, "Medium"),
}


def settings(im):
    x, y = coords(im)

    # Minimize the error across both even- and odd-width window layouts.
    def error(dx, k):
        return np.mean((im[508 + y : 612 + y, 360 + x + dx : 728 + x + dx, 1] > 166) != UI[k])

    e, k = min((error(dx, k), k) for dx in (0, -1, 1) for k in TEMPLATES)
    return TEMPLATES[k] if e < 0.006 else None


def menu(im):
    found = settings(im)
    return found[1] if found and found[0] == SIZE else None


def yourturn(im):
    x, _ = coords(im)
    return any(
        matching(im[90:106, 510 + x + i : 587 + x + i, 1] > 110, UI["turn"], 0.028)
        for i in range(-12, 13)
    )


def game_over(im):
    x, y = coords(im)
    if not any(
        matching(im[568 + y : 606 + y, 400 + x + i : 696 + x + i, 1] > 165, UI[key], 0.032)
        for i in (0, -1, 1)
        for key in ("over", "victory")
    ):
        return None
    roi = im[420 + y : 493 + y, 442 + x : 664 + x, :3]
    gold = (roi[:, :, 0] > 205) & (roi[:, :, 1] > 141) & (roi[:, :, 2] < 101)
    black, white = gold[:, :111].sum(), gold[:, 111:].sum()
    if black > 100 and white < 45:
        return True
    if white > 100 and black < 45:
        return False
    return None


def catalog(im):
    # Search for the two-line label 'Go / 9/13/19 vs AI'.
    mask = UI["catalog"]
    h, w = mask.shape
    ink = im[:, :, 1] > 90
    m, n = ink.shape[0] - h + 1, ink.shape[1] - w + 1
    hits = np.ones((m, n), bool)
    for val in [True, False]:
        idx = np.argwhere(mask == val)
        for dy, dx in idx[np.linspace(0, len(idx) - 1, 18, dtype=int)]:
            hits &= ink[dy : dy + m, dx : dx + n] == val
    matches = [
        (int(x + w // 2), int(y + h // 2))
        for y, x in np.argwhere(hits)[:200]
        if y > 60 and matching(ink[y : y + h, x : x + w], mask)
    ]
    if len(matches) != 1:
        raise ValueError("请从游戏列表打开 Go")
    return matches[0]


def escape():
    if Q.CGEventSourceKeyState(Q.kCGEventSourceStateCombinedSessionState, 53):
        raise KeyboardInterrupt


def launch():
    subprocess.run(["/usr/bin/open", "-a", APP], check=True)


class Desktop:
    def __init__(self, log, dev="mps"):
        if not (Q.CGPreflightScreenCaptureAccess() and Q.CGPreflightPostEventAccess()):
            raise PermissionError("启动程序需要屏幕录制与辅助功能权限")
        self.reader = Reader(dev)
        self.log = log
        self.grid = None
        self.level = None
        launch()
        for _ in range(30):
            time.sleep(0.1)
            w = find_game()
            if (
                w
                and NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier()
                == w["kCGWindowOwnerPID"]
            ):
                break
        else:
            raise RuntimeError("请打开 Offline Games 的 Go 游戏")
        self.n = w["kCGWindowNumber"]
        self.pid = w["kCGWindowOwnerPID"]
        self.bounds = dict(w["kCGWindowBounds"])
        self.title = w["kCGWindowName"]
        self.latest = None
        if self.title == APP:
            time.sleep(0.25)
            self.click(catalog(capture(self.n)))
            time.sleep(0.65)
            w = find_game()
            if not w or w["kCGWindowNumber"] != self.n or w.get("kCGWindowName") != "Go":
                raise RuntimeError("未出现 Go 窗口")
            self.title = "Go"

    def active(self):
        return NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier() == self.pid

    def guard(self, pos):
        escape()
        if not self.active():
            if not self.log.server or not self.log.latest:
                raise RuntimeError("游戏已失去焦点，停止鼠标操作")
            self.log.pause.touch(exist_ok=True)
            print("已暂停，点击监控页继续以返回游戏", flush=True)
        if self.log.check():
            launch()
            time.sleep(0.45)
            if self.latest is not None:
                now = capture(self.n)
                if not yourturn(now) or not np.array_equal(self.reader.read(now), self.latest):
                    raise RuntimeError("暂停时棋盘发生变化，已停止")
        if not self.active():
            raise RuntimeError("游戏不在前台")
        x, y = pos
        b = self.bounds
        if not (0 < x < b["Width"] and 60 < y < b["Height"]):
            raise RuntimeError("坐标越界")
        p = b["X"] + x, b["Y"] + y
        for w in windows():
            v = w["kCGWindowBounds"]
            if (
                w.get("kCGWindowOwnerName") == "Dock"
                and w.get("kCGWindowLayer") == 20
                and v["Height"] > 800
            ):
                continue
            if (
                v["X"] <= p[0] < v["X"] + v["Width"]
                and v["Y"] <= p[1] < v["Y"] + v["Height"]
                and w.get("kCGWindowAlpha", 1) > 0.1
                and w.get("kCGWindowLayer", 0) >= 0
            ):
                if (
                    w["kCGWindowNumber"] != self.n
                    or dict(v) != b
                    or w.get("kCGWindowName") != self.title
                ):
                    raise RuntimeError("游戏窗口移动、变更或被遮挡")
                return p
        raise RuntimeError("无法确认点击目标")

    def click(self, pos):
        p = self.guard(pos)

        def send(kind):
            Q.CGEventPost(Q.kCGHIDEventTap, Q.CGEventCreateMouseEvent(None, kind, p, 0))

        send(Q.kCGEventMouseMoved)
        time.sleep(0.004)
        try:
            send(Q.kCGEventLeftMouseDown)
            time.sleep(0.008)
        finally:
            send(Q.kCGEventLeftMouseUp)
        time.sleep(0.006)

    def select(self, button, kind, row):
        # The game presents a separate macOS panel for settings.
        self.click(button)
        time.sleep(0.41)
        for _ in range(20):
            time.sleep(0.08)
            modal = next(
                (
                    w
                    for w in windows()
                    if w["kCGWindowOwnerPID"] == self.pid
                    and w["kCGWindowBounds"]["Width"] == 340
                    and w["kCGWindowBounds"]["Height"] == (220 if kind == "modal" else 260)
                ),
                None,
            )
            if modal:
                header = capture(modal["kCGWindowNumber"])[4:38, 10:213, 1] > 166
                if matching(header, UI[kind], 0.014):
                    break
        else:
            raise RuntimeError("无法确认游戏设置弹窗")
        prior = self.n, self.bounds, self.title
        try:
            self.n = modal["kCGWindowNumber"]
            self.bounds = dict(modal["kCGWindowBounds"])
            self.title = modal.get("kCGWindowName")
            self.click((105, 74 + 48 * row))
        finally:
            self.n, self.bounds, self.title = prior
        time.sleep(0.55)
        return capture(self.n)

    def start(self, restart=False, level=None):
        self.latest = None
        im = capture(self.n)
        x, y = coords(im)
        replay = False
        if game_over(im) is not None:
            # Preserve settings between games using the game's Play Again button.
            replay = bool(self.level)
            self.click(((462 if replay else 616) + x, 586 + y))
            time.sleep(0.67)
            im = capture(self.n)
        elif yourturn(im):
            occupied = self.reader.read(im).any()
            if occupied and not restart:
                raise RuntimeError("棋盘已在对局中。如要重开请加 --restart")
            self.click((680 + x, len(im) - 33))
            time.sleep(0.68)
            im = capture(self.n)
        if not replay or not yourturn(im):
            for _ in range(25):
                if settings(im):
                    break
                time.sleep(0.075)
                im = capture(self.n)
            current = settings(im)
            if not current:
                raise RuntimeError("请在开局页选择 First move 和 Hard 或 Medium。已停止，未开始对局。")
            if self.level and current != (SIZE, self.level):
                raise RuntimeError("设置已改变，停止当前测试")
            if current[0] != SIZE:
                im = self.select((437 + x, 536 + y), "modal", (9, 13, 19).index(SIZE))
            if not menu(im):
                raise RuntimeError("棋盘规格与配置不符，已停止")
            if level and level != menu(im):
                im = self.select((660 + x, 536 + y), "levels", 1 if level == "Medium" else 2)
            if not menu(im) or (level and menu(im) != level):
                raise RuntimeError("难度与目标不符，已停止")
            self.level = menu(im)
            self.click((548 + x, 588 + y))
            time.sleep(0.4)
        print(f"已确认 {SIZE} 路 · 执黑 ·", self.level, flush=True)
        for _ in range(30):
            im = capture(self.n)
            if yourturn(im):
                try:
                    self.grid = locate(im)
                    b = self.reader.read(im)
                    break
                except ValueError:
                    pass
            time.sleep(0.075)
        else:
            raise RuntimeError("未识别到游戏开始")
        if b.any():
            raise RuntimeError("无法确认空棋盘与执黑次序")
        self.latest = b
        return im

    def recover(self, path, level, ep):
        """Accept only an interrupted recorded first game with an exact visual match."""
        import json

        if not level:
            raise ValueError("续局请提供上次的 --level")
        path = Path(path)
        if (path / "episodes.jsonl").exists():
            raise ValueError("仅支持恢复首局未完成的记录")
        moves = path / "moves.jsonl"
        rows = [json.loads(line) for line in moves.read_text().splitlines()]
        if not rows or rows[0]["episode"] != 1:
            raise ValueError("棋谱为空或局号错误")
        s = State()
        h = []
        for row in rows:
            if (
                row["ply"] != s.ply
                or row["turn"] != s.turn
                or not np.array_equal(s.array(), row["board"])
            ):
                raise ValueError("棋谱内部不一致，拒绝续局")
            a = row["action"]
            if row.get("source") == "count" or a < 0:
                raise ValueError("无法恢复结算中的对局")
            prev = s
            if s.turn == 1:
                h.append((s, np.asarray(row["policy"], dtype=np.float32)))
            s = s.play(a)
        im = capture(self.n)
        self.grid = locate(im)
        observed = self.reader.read(im)
        if not yourturn(im):
            raise ValueError("当前未轮到黑方")
        if s.turn == -1:
            if np.array_equal(prev.array(), observed):
                rows.pop()
                h.pop()
                s = prev
            else:
                new = np.flatnonzero(((observed == -1) & (s.array() != -1)).ravel())
                if len(new) != 1:
                    raise ValueError("无法确认对手最后一步")
                a = int(new[0])
                rows.append(dict(move(ep, s, a=a), source="opponent"))
                s = s.play(a)
        if s.turn != 1 or not np.array_equal(s.array(), observed):
            raise ValueError("棋谱与屏幕棋盘不一致，不会重开或点击")
        self.level = level
        self.latest = observed
        self.log.rows("moves.jsonl", rows)
        previous = max(0, moves.stat().st_mtime - moves.stat().st_birthtime)
        print(f"核对成功 · 从已完成的第 {s.ply} 手继续", flush=True)
        return im, s, h, previous, [float(row["ms"]) for row in rows if row["ms"] > 0]

    def verify(self, s):
        im = capture(self.n)
        if (
            not yourturn(im)
            or locate(im) != self.grid
            or not np.array_equal(self.reader.read(im), s.array())
        ):
            raise ValueError("执行前发现画面变化，已停止操作")
        return im

    def respond(self, state, action):
        self.verify(state)
        expected = state.play(action)
        self.click(self.grid.point(*divmod(action, SIZE)))
        time.sleep(0.075)
        until = time.monotonic() + 7
        while time.monotonic() < until:
            escape()
            im = capture(self.n)
            outcome = game_over(im)
            if outcome is not None:
                return expected, None, im, outcome
            if yourturn(im):
                try:
                    board = self.reader.read(im)
                except ValueError:
                    time.sleep(0.04)
                    continue
                old = expected.array()
                new = np.flatnonzero(((board == -1) & (old != -1)).ravel())
                if not len(new) and np.array_equal(board, old) and time.monotonic() > until - 1.8:
                    # A stable return to 'Your Turn' with no new white stone means a pass.
                    self.latest = board
                    if expected.terminal():
                        return expected, None, im, None
                    return expected.play(PASS), PASS, im, None
                if len(new) == 1:
                    ai = int(new[0])
                    nxt = expected.play(ai)
                    if not np.array_equal(nxt.array(), board):
                        raise ValueError("AI 落子与提子不一致")
                    self.latest = board
                    return nxt, ai, im, None
            time.sleep(0.025)
        raise TimeoutError("未确认 AI 回应，已停止，避免重复点击")

    def count(self, s):
        im = self.verify(s)
        x, _ = coords(im)
        pix = im[-33, 373 + x]
        if not (pix[2] > 150 and pix[0] < 110):
            raise ValueError("未找到蓝色数子按钮")
        self.click((427 + x, len(im) - 33))
        for _ in range(20):
            time.sleep(0.09)
            im = capture(self.n)
            result = game_over(im)
            if result is not None:
                return im, result
        raise TimeoutError("未识别终局标记")


def _student_move(engine, recent, sims):
    """Reject invalid outputs before they reach the original guarded click path."""
    a, pi, value = engine.decide(recent, sims)
    pi = np.asarray(pi, dtype=np.float32)
    if (
        not isinstance(a, (int, np.integer))
        or (a != PASS and a not in recent[-1].legal())
        or pi.shape != (PASS + 1,)
        or not np.isfinite(pi).all()
        or np.any(pi < 0)
        or not np.isclose(pi.sum(), 1.0, atol=1e-4)
        or not np.isfinite(value)
    ):
        raise ValueError("新版策略返回了无效落点、策略分布或估值，已停止操作")
    return int(a), pi, float(value)


def play(
    out,
    checkpoint=None,
    games=1,
    sims=None,
    dev="mps",
    port=-1,
    show=False,
    mix=0.32,
    restart=False,
    delay=0.0,
    seed=14,
    learn=False,
    level=None,
    recover=None,
    max_plies=None,
    student=False,
):
    if student:
        if SIZE != 19 or learn or recover is not None:
            raise ValueError("新版仅支持 19 路新局推理，不能使用 --learn 或 --recover")
        checkpoint = checkpoint or ROOT / "weights/student-19.pt"
    if checkpoint is None:
        raise ValueError("请指定模型权重")
    if sims is None:
        sims = 1 if student else 48
    if sims < 1:
        raise ValueError("搜索预算须为正数")
    limit = max_plies or (MAX_PLY - 2)
    # Prevent concurrent agents from steering the same window.
    with open(__file__) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = Log(out, "play", port, show)
        status = "stopped"
        try:
            if student:
                from .student19 import Student

                # Single-position latency is lower on this Mac's CPU. CLIP uses dev.
                try:
                    engine = Student.load(Path(checkpoint), device="cpu")
                except KeyError as exc:
                    raise ValueError("请指定新版 19 路策略权重，如 weights/student-19.pt") from exc
            else:
                engine = Engine.load(checkpoint, "cpu", resume=learn)
            rng = np.random.default_rng(seed)
            desk = Desktop(log, dev)
            print(
                "真实窗口就绪 · CLIP",
                desk.reader.encoder.device,
                "· 新版 19 路" if student else "· 原版",
                "· 策略更新",
                engine.updates,
                flush=True,
            )
            latencies = []
            while not games or log.n < games:
                ep = log.n + 1
                history = []
                previous = 0
                if recover and ep == 1:
                    im, state, history, previous, oldms = desk.recover(recover, level, ep)
                    latencies.extend(oldms)
                    if state.ply < 6:
                        raise ValueError("前 6 手尚未结束，无法恢复开局采样")
                else:
                    im = desk.start(restart and ep == 1, level)
                    state = State()
                recent = [state]
                start = time.perf_counter()
                result = None
                while result is None:
                    escape()
                    tic = time.perf_counter()
                    if state.terminal() or state.ply >= limit:
                        a = PASS
                        pi = None
                        value = None
                    elif student:
                        a, pi, value = _student_move(engine, recent, sims)
                    else:
                        pi, value, prior = search(engine, [state], sims, False, mix)[0]
                        a = int(rng.choice(PASS + 1, p=pi)) if state.ply < 6 else choose(pi, prior)
                    ms = 1000 * (time.perf_counter() - tic)
                    latencies.append(ms)
                    if learn and pi is not None:
                        history.append((state, pi))
                    row = move(ep, state, pi, a, value, ms)
                    if a == PASS:
                        row["source"] = "count"
                    log.rows("moves.jsonl", [row])
                    log.display(row, engine.updates, desk.grid.crop(im))
                    if delay:
                        time.sleep(delay)
                    if a == PASS:
                        end, result = desk.count(state)
                        reason = "count" if state.ply < limit else "move_limit"
                        break
                    nxt, ai, im, result = desk.respond(state, a)
                    if ai is not None:
                        after_black = state.play(a)
                        log.rows("moves.jsonl", [dict(move(ep, after_black, a=ai), source="opponent")])
                        if student:
                            recent = (recent + [after_black, nxt])[-8:]
                    state = nxt
                    if result is not None:
                        end = im
                        reason = "auto"
                elapsed = time.perf_counter() - start + previous
                desk.latest = None
                # Record the official winner separately from our public-board estimate.
                margin = state.score()
                final = move(ep, state)
                log.rows("moves.jsonl", [final])
                Image.fromarray(end).save(log.path / f"result-{ep:03}.png")
                loss = None
                if learn and history:
                    from .training import from_real_game

                    loss = from_real_game(engine, history, state, result, log)
                log.display(final, engine.updates, desk.grid.crop(end))
                log.record(
                    ep,
                    "Offline Games · " + desk.level,
                    1,
                    margin,
                    state.ply,
                    elapsed,
                    engine.updates,
                    win=result,
                    loss=loss,
                    finish=reason,
                    recovered=bool(recover and ep == 1),
                    previous_seconds=previous,
                    truncated=reason == "move_limit",
                    score_source="last_visible_area",
                )
                log.summary(
                    updates=engine.updates,
                    size=SIZE,
                    max_plies=limit,
                    learning=learn,
                    checkpoint=Path(checkpoint).name,
                    sims=sims,
                    student=student,
                    mix=None if student else mix,
                    seed=seed,
                    difficulty=desk.level,
                    vision=str(desk.reader.encoder.device),
                    policy="cpu",
                    median_ms=float(np.median(latencies)),
                    p95_ms=float(np.percentile(latencies, 95)),
                )
                print(
                    f"第 {ep} 局 · {'胜' if result else '负'} · 末盘估计 {margin:+.1f} · {state.ply} 手 · {elapsed:.2f} s",
                    flush=True,
                )
                if log.n != games:
                    time.sleep(2.5)
            status = "done"
        finally:
            log.close(status)
