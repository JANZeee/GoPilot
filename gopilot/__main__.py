"""Run locally via python -m gopilot, from the GoPilot directory."""

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cli():
    cmd = argparse.ArgumentParser(prog="python -m gopilot", description="GoPilot · 9 / 13 / 19 路围棋")
    actions = cmd.add_subparsers(dest="mode", required=True)
    for mode, desc in [
        ("play", "操控 Offline Games 的 Go 窗口"),
        ("train", "自我对弈强化学习"),
        ("eval", "配对换色评估"),
        ("warmup", "重新生成模仿学习起点"),
    ]:
        p = actions.add_parser(mode, help=desc, description=desc)
        p.add_argument("--size", type=int, choices=[9, 13, 19], default=os.getenv("GOPILOT_SIZE"))
        p.add_argument("--out", type=Path, help="新运行的空目录，默认按时间创建")
        p.add_argument("--device", dest="dev", choices=["mps", "cpu"], default="mps")
        p.add_argument("--port", type=int, default=-1, help="本地监控端口，0 为动态端口，-1 关闭")
        p.add_argument("--open", dest="show", action="store_true", help="打开本地监控页")
        if mode != "warmup":
            p.add_argument("--checkpoint", "--resume", type=Path, default=None)
            p.add_argument(
                "--sims", type=int, default={"train": 12, "play": None, "eval": 8}[mode],
                help="搜索预算。新版实机默认 1 次前向，原版实机默认 48 次模拟" if mode == "play" else None,
            )
            p.add_argument("--mix", type=float, default=0.32, help="战术先验权重 0–1")
        if mode != "train":
            p.add_argument("--seed", type=int, default={"warmup": 13, "play": 14, "eval": 17000}[mode])
        if mode in ("eval", "train"):
            p.add_argument("--parallel", type=int, default=32 if mode == "train" else 50)
        if mode == "play":
            p.add_argument(
                "--student", action="store_true",
                help="使用 19 路新版策略，默认 weights/student-19.pt，仅推理",
            )
            p.add_argument("--games", type=int, default=1, help="对局数，0 为持续对局")
            p.add_argument("--max-plies", type=int, help="实机双方合计手数上限，达到后提交数子")
            p.add_argument(
                "--recover", type=Path, help="从中断的首局日志目录核对并恢复，需同时指定 --level"
            )
            p.add_argument("--level", choices=["Hard", "Medium"], help="实机难度，默认保持游戏中的选择")
            p.add_argument("--restart", action="store_true", help="允许放弃当前未完局并重开")
            p.add_argument("--delay", type=float, default=0.0, help="落子前额外等待秒数")
            p.add_argument("--learn", action="store_true", help="按实战胜负继续微调，权重写入新目录")
        if mode == "eval":
            p.add_argument("--opponent", default="tactics", help="tactics、random 或另一 .pt 文件")
            p.add_argument("--pairs", type=int, default=50)
        if mode == "train":
            p.add_argument("--rounds", type=int, default=8, help="每轮更新一次权重文件，0 表示持续训练")
            p.add_argument("--steps", type=int, default=84)
            p.add_argument("--lr", type=float, default=0.00065)
            p.add_argument(
                "--trace", action="store_true", help="保存每局完整棋谱，长期运行会占用较多空间"
            )
        if mode == "warmup":
            p.add_argument("--games", dest="ngames", type=int, default=320)
            p.add_argument("--steps", type=int, default=550)
    args = vars(cmd.parse_args())
    mode = args.pop("mode")
    student = args.get("student", False)
    size = args.pop("size") or (19 if student else 9)
    if student and size != 19:
        cmd.error("--student 仅支持 19 路，请指定 --size 19")
    if student and (args["learn"] or args["recover"] is not None):
        cmd.error("--student 仅支持新局推理，不能与 --learn 或 --recover 同用")
    if mode == "play" and args["sims"] is None:
        args["sims"] = 1 if student else 48
    os.environ["GOPILOT_SIZE"] = str(size)
    if mode != "warmup" and args["checkpoint"] is None:
        name = "student-19.pt" if student else ("policy.pt" if size == 9 else f"policy-{size}.pt")
        ckpt = ROOT / "weights" / name
        if not ckpt.is_file():
            cmd.error(f"找不到权重 {ckpt}，请用 --checkpoint 指定匹配的权重")
        args["checkpoint"] = ckpt
    if args.get("max_plies") is not None and (args["max_plies"] < 2 or args["max_plies"] % 2):
        cmd.error("实机手数上限须为正偶数")
    if not -1 <= args["port"] <= 65535:
        cmd.error("端口范围 -1 到 65535")
    for k in ("parallel", "steps", "ngames", "pairs", "lr", "sims"):
        if not math.isfinite(args.get(k, 1)) or args.get(k, 1) <= 0:
            cmd.error(f"{k} 须大于 0")
    for k in ("games", "rounds", "delay", "seed"):
        if not math.isfinite(args.get(k, 0)) or args.get(k, 0) < 0:
            cmd.error(f"{k} 不能为负")
    if not 0 <= args.get("mix", 0.32) <= 1:
        cmd.error("mix 超出范围")
    if args["show"] and args["port"] < 0:
        args["port"] = 0
    path = args["out"] = args["out"] or ROOT / "runs" / datetime.now().strftime(
        mode + "-%Y%m%d-%H%M%S-%f"
    )
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        cmd.error("输出目录非空，请指定新目录")
    if mode == "play":
        from .desktop import play as run
    elif mode == "train":
        from .training import train as run
    elif mode == "warmup":
        from .training import warmup as run
    else:
        from .arena import evaluate as run
    print("记录目录", path.resolve(), flush=True)
    interrupted = False
    try:
        run(**args)
    except KeyboardInterrupt:
        interrupted = True
        print("操作已停止，已完成的记录会保留。")
    except (ValueError, RuntimeError, OSError) as e:
        cmd.exit(1, f"已停止 · {e}\n")
    if mode == "play" and (path / "episodes.jsonl").exists():
        from .sgf import export_run

        export_run(path)
    if (path / "latest.json").exists():
        from .report import export

        export([path], path / "report.html")
        print("离线复盘", (path / "report.html").resolve(), flush=True)
        if args["show"]:
            import subprocess

            subprocess.run(["/usr/bin/open", str((path / "report.html").resolve())], check=True)
    if interrupted:
        raise SystemExit(130)


if __name__ == "__main__":
    cli()
