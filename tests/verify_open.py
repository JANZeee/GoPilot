"""Independent replay audit of completed 19x19 GoPilot GTP games.

Run with Python 3.10+ and no third-party packages. Defaults to the four open-*
runs. During play only newline-terminated episode entries are verified. For the
final audit use --require 10 to insist on ten games per run, no extra frames,
and a synchronized summary. --json emits per-game statistics to stdout.
"""

import argparse
import json
import math
import re
import sys
from itertools import chain
from pathlib import Path

N, PASS, LIMIT, KOMI = 19, 361, 722, 7.5
DEFAULTS = ("open-b6", "open-b10", "open-lz57", "open-lz75")
MODELS = {"b6": "KataGo B6", "b10": "KataGo B10", "lz57": "Leela Zero #57", "lz75": "Leela Zero #75"}
NEAR = []
for point in range(PASS):
    r, c = divmod(point, N)
    NEAR.append(
        [
            i * N + j
            for i, j in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            if 0 <= i < N and 0 <= j < N
        ]
    )


def check(condition, message):
    if not condition:
        raise ValueError(message)


def cluster(board, start):
    """Flood fill equal-valued vertices; collect colors abutting the region."""
    pending, group, border = [start], {start}, set()
    while pending:
        for neighbor in NEAR[pending.pop()]:
            if board[neighbor] != board[start]:
                border.add(board[neighbor])
            elif neighbor not in group:
                pending.append(neighbor)
                group.add(neighbor)
    return group, border


def place(board, previous, action, color):
    """Return a fresh board and captures. Reject occupation, suicide, simple ko."""
    if action == PASS:
        return board, 0
    check(0 <= action < PASS and board[action] == 0, "占用或越界")
    after = board.copy()
    after[action] = color
    captured = 0
    for p in NEAR[action]:
        if after[p] == -color:
            group, border = cluster(after, p)
            if 0 not in border:
                captured += len(group)
                for q in group:
                    after[q] = 0
    check(0 in cluster(after, action)[1], "自杀着")
    check(after != previous, "立即回提违反简单劫规则")
    return after, captured


def area(board):
    """Area scoring with no final dead-stone removal; dame remains unowned."""
    black, white = board.count(1), board.count(-1)
    remaining = {p for p, v in enumerate(board) if not v}
    while remaining:
        block, colors = cluster(board, next(iter(remaining)))
        remaining.difference_update(block)
        if colors == {1}:
            black += len(block)
        elif colors == {-1}:
            white += len(block)
    return black, white


def gtp_point(text):
    text = text.upper()
    if text == "PASS":
        return PASS
    check(re.fullmatch(r"[A-HJ-T](?:[1-9]|1[0-9])", text), f"GTP 错误坐标 {text}")
    col = ord(text[0]) - ord("A") - int(text[0] > "I")
    return (N - int(text[1:])) * N + col


def read_gtp(path, opp, version):
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    check(len(lines) % 2 == 0, "GTP 缺失回复")
    messages = []
    for cmd, reply in zip(lines[::2], lines[1::2]):
        check(cmd.startswith("> ") and reply.startswith("="), f"GTP 失败 {cmd} {reply}")
        messages.append((cmd[2:], reply[1:].strip()))
    name = "KataGo" if opp.startswith("KataGo") else "Leela Zero"
    setup = [
        ("name", name),
        ("version", version),
        ("boardsize 19", ""),
        ("clear_board", ""),
        ("komi 7.5", ""),
    ]
    check(messages[:5] == setup and messages[-1] == ("quit", ""), "GTP 引擎或初始化不符")
    body = messages[5:-1]
    if name == "KataGo":
        cmd, reply = body.pop(0)
        rules = json.loads(reply)
        check(
            cmd == "kata-get-rules"
            and rules["ko"] == "SIMPLE"
            and rules["scoring"] == "AREA"
            and not rules["suicide"]
            and rules["tax"] == "NONE"
            and not rules["hasButton"],
            "KataGo 规则不符",
        )
    actions = []
    for cmd, reply in body:
        parts = cmd.split()
        check(len(parts) in (2, 3) and parts[1] in ("b", "w"), f"未知 GTP 指令 {cmd}")
        if parts[0] == "play":
            check(len(parts) == 3 and not reply, f"GTP play 应答不符 {cmd}")
            point = gtp_point(parts[2])
        else:
            check(parts[0] == "genmove" and len(parts) == 2, f"未知 GTP 指令 {cmd}")
            point = gtp_point(reply)
        actions.append((1 if parts[1] == "b" else -1, point, parts[0]))
    return actions


def read_sgf(path, ep, side, opp):
    # Only the emitted single-variation, plain-property SGF subset is accepted.
    text = path.read_text().strip()
    check(text.startswith("(;") and text.endswith(")"), "SGF 括号不符")
    head, *moves = text[2:-1].split(";")
    props = re.findall(r"([A-Z]+)\[([^\[\]]*)\]", head)
    check("".join(k + "[" + v + "]" for k, v in props) == head.strip(), "SGF 未解析属性")
    meta = dict(props)
    check(
        len(props) == len(meta) and not set(meta).intersection({"AB", "AW", "AE", "HA", "PL"}),
        "SGF 重复属性或非空初始盘面",
    )
    check(
        meta["SZ"] == "19"
        and float(meta["KM"]) == KOMI
        and meta["GM"] == "1"
        and meta["GN"] == f"Game {ep}",
        "SGF 棋盘、贴目或局号不符",
    )
    check(
        meta["PB"] == ("GoPilot" if side == 1 else opp)
        and meta["PW"] == ("GoPilot" if side == -1 else opp),
        "SGF 执色不符",
    )
    actions = []
    for node in moves:
        match = re.fullmatch(r"([BW])\[([a-s]{2})?\]", node.strip())
        check(match is not None, f"非法 SGF 节点 {node!r}")
        color, xy = match.groups()
        pos = PASS if not xy else (ord(xy[1]) - 97) * N + ord(xy[0]) - 97
        actions.append((1 if color == "B" else -1, pos))
    return actions, meta["RE"]


def completed(path, strict=False):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                check(not strict, f"{path.name} 存在未写完的记录")
                return
            yield json.loads(line)


def verify_game(root, meta, row, frames):
    ep, side, opp = row["episode"], row["side"], row["opponent"]
    check(side == (1 if ep % 2 else -1) and opp == meta["opponent"], "执色或对手不符")
    check(
        row["pair"] == (ep + 1) // 2 and row["seed"] == meta["seed"] + row["pair"], "配对编号或种子不符"
    )
    gtp = read_gtp(root / f"gtp-{ep:02d}.txt", opp, meta["version"])
    sgf, result = read_sgf(root / f"game-{ep:02d}.sgf", ep, side, opp)
    opening = [gtp_point(x) for x in row["opening"]]
    check(len(gtp) == len(sgf) == row["steps"] <= LIMIT, "GTP / SGF / 汇总手数不一致")
    check(len(opening) < len(gtp), "预设开局长度错误")
    board, previous, last = [0] * PASS, None, -1
    passes = 0
    stats = dict(
        run=root.name,
        episode=ep,
        side=side,
        steps=len(gtp),
        our100=0,
        their100=0,
        our=0,
        their=0,
        max_loss=0,
        max_loss_ply=0,
    )
    for ply in range(len(gtp) + 1):
        try:
            frame = next(frames, None)
            color = (-1) ** ply
            check(
                frame
                and (frame["episode"], frame["ply"], frame["turn"], frame["last"])
                == (ep, ply, color, last),
                "局号、手数、行棋方或上一步不符",
            )
            grid = frame["board"]
            check(
                len(grid) == N
                and all(len(r) == N for r in grid)
                and list(chain.from_iterable(grid)) == board,
                "记录盘面与独立提子重放不符",
            )
            if ply == len(gtp):
                check(frame["action"] == -1, "缺少终局帧")
                break
            check(passes < 2, "双方停着后仍落子")
            player, a, cmd = gtp[ply]
            source = "opening" if ply < len(opening) else "candidate" if side == color else "opponent"
            check(
                source == frame["source"] and cmd == ("genmove" if source == "opponent" else "play"),
                "动作来源或 GTP 指令方向错误",
            )
            if source == "opening":
                check(a == opening[ply], "预设开局不符")
            check(
                (player, a) == sgf[ply] == (color, frame["action"]), "GTP / SGF / 棋谱坐标或行棋方错误"
            )
            previous, (board, captured) = board, place(board, previous, a, color)
            passes = passes + 1 if a == PASS else 0
            last = a
            key = "our" if color == side else "their"
            stats[key] += captured
            if ply < 100:
                stats[key + "100"] += captured
            if color != side and captured > stats["max_loss"]:
                stats.update(max_loss=captured, max_loss_ply=ply + 1)
        except (ValueError, IndexError, KeyError, TypeError) as exc:
            raise ValueError(f"第 {ply + 1} 帧 {exc}") from exc
    reason = "passes" if passes == 2 else "limit"
    check(
        (passes == 2 or len(gtp) == LIMIT)
        and row["finish"] == reason
        and row["truncated"] == (reason == "limit"),
        "终局条件错误",
    )
    black, white = area(board)
    score = black - white - KOMI
    margin = side * score
    check(row["score"] == score and row["margin"] == margin, "独立数子与汇总净分不符")
    check(row["win"] == (margin > 0) and row["reward"] == (1 if margin > 0 else -1), "胜负或奖励不符")
    check(result == ("B+" if score > 0 else "W+") + str(abs(score)), "SGF 胜者或净分错误")
    stats.update(black=black, white=white, neutral=PASS - black - white, margin=margin, finish=reason)
    return stats


def verify(root, require=None, starts=None):
    root = Path(root)
    records = list(completed(root / "episodes.jsonl", strict=require is not None))
    check(
        records and (require is None or len(records) == require), f"已完成 {len(records)} 局，未达到要求"
    )
    meta = json.loads((root / "summary.json").read_text())
    check((meta["size"], meta["komi"], meta["max_ply"]) == (N, KOMI, LIMIT), "规则参数错误")
    check(MODELS.get(meta["model"]) == meta["opponent"], "对手标签不符")
    if root.name in DEFAULTS:
        check(root.name == "open-" + meta["model"], "目录与对手标签不符")
    starts = {} if starts is None else starts
    frames = completed(root / "moves.jsonl", strict=require is not None)
    games = []
    try:
        for ep, row in enumerate(records, 1):
            try:
                check(row["episode"] == ep, "局号不连续")
                check(starts.setdefault(row["pair"], row["opening"]) == row["opening"], "对应开局不一致")
                games.append(verify_game(root, meta, row, frames))
            except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                raise ValueError(f"第 {ep} 局 {exc}") from exc
        if require is not None:
            check(next(frames, None) is None, "存在额外的棋谱帧")
    finally:
        frames.close()
    # The game writer appends episodes immediately before publishing summary.
    if require is not None or meta["games"] == len(records):
        margins = [g["margin"] for g in games]
        wins = sum(x > 0 for x in margins)
        check(
            meta["games"] == len(records)
            and meta["wins"] == wins
            and meta["margins"] == margins
            and meta["pairs"] == len(records) // 2
            and math.isclose(meta["rate"], wins / len(games))
            and math.isclose(meta["mean_score"], sum(margins) / len(games))
            and meta["truncated"] == sum(g["finish"] == "limit" for g in games),
            "汇总统计错误",
        )
    return games


def summarize(games):
    worst = max(games, key=lambda g: g["max_loss"])
    totals = {k: sum(g[k] for g in games) for k in ("steps", "our100", "their100", "our", "their")}
    return dict(
        games=len(games),
        wins=sum(g["margin"] > 0 for g in games),
        mean_margin=sum(g["margin"] for g in games) / len(games),
        truncated=sum(g["finish"] == "limit" for g in games),
        max_loss=worst["max_loss"],
        max_loss_run=worst["run"],
        max_loss_episode=worst["episode"],
        max_loss_ply=worst["max_loss_ply"],
        **totals,
    )


def main():
    parser = argparse.ArgumentParser(description="独立核对 19 路 GTP 传输、SGF、每手盘面及数子")
    parser.add_argument("directories", nargs="*", type=Path)
    parser.add_argument("--require", type=int, help="严格检查每组完成的局数、汇总与棋谱总长度")
    parser.add_argument("--json", action="store_true", help="输出逐局统计及汇总")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1] / "runs"
    paths = args.directories or [base / name for name in DEFAULTS]
    starts, games, stats = {}, [], {}
    for root in paths:
        try:
            part = verify(root, args.require, starts)
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            sys.exit(f"{root}  核验失败  {exc}")
        games.extend(part)
        stats[root.name] = summarize(part)
    if len(paths) > 1:
        stats["总计"] = summarize(games)
    if args.json:
        print(json.dumps(dict(stats=stats, games=games), ensure_ascii=False, indent=2))
        return
    print("核验通过。提子数按我方／对方累计，前 100 手包含预设开局。")
    for label, s in stats.items():
        print(
            f"{label:<10}  {s['wins']}/{s['games']} 胜  {s['steps']} 手  截断 {s['truncated']}  "
            f"均净分 {s['mean_margin']:+.2f}  前100 {s['our100']}/{s['their100']}  "
            f"全局 {s['our']}/{s['their']}  单手最多被提 {s['max_loss']} "
            f"({s['max_loss_run']} 第{s['max_loss_episode']}局 第{s['max_loss_ply']}手)"
        )


if __name__ == "__main__":
    main()
