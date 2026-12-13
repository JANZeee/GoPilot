"""Export a self-contained, offline GoPilot report with the recorded games."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from .dashboard import Run


def read_run(path: Path):
    log = Run(path)
    view = log.state({})
    if view["skipped"]:
        raise ValueError(f"{path.name} 有 {view['skipped']} 行记录无效，已取消导出")
    if not view["games"] and not view["latest"] and not view["counts"]:
        raise ValueError(f"{path} 没有可展示的记录")
    photo = ""
    if view["frame"] and not (path / "frame.jpg").is_symlink():
        photo = "data:image/jpeg;base64," + base64.b64encode((path / "frame.jpg").read_bytes()).decode(
            "ascii"
        )
    results = {}
    for row in view["games"]:
        if row["mode"] != "play":
            continue
        episode = int(row["episode"])
        screenshot = path / f"result-{episode:03}.png"
        if screenshot.is_file() and not screenshot.is_symlink():
            encoded = base64.b64encode(screenshot.read_bytes()).decode("ascii")
            results[episode] = "data:image/png;base64," + encoded
    moves = {episode: log.moves.replay(episode) for episode in log.moves.positions}
    return dict(
        name=path.name,
        latest=view["latest"],
        games=view["games"],
        moves=moves,
        photo=photo,
        results=results,
        losses=view["losses"],
    )


def export(paths: list[Path], out: Path):
    write_groups([read_run(p) for p in paths], out)


def write_groups(groups, out):
    data = json.dumps(groups, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    html = template.replace("connect-src 'self'", "connect-src 'none'").replace(
        '<script id="offline" type="application/json">null</script>',
        '<script id="offline" type="application/json">' + data.replace("<", r"\u003c") + "</script>",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将多份 GoPilot 记录导出为一份离线 HTML")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.suffix.lower() not in {".html", ".htm"}:
        parser.error("--out 请指定 HTML 文件")
    export(args.runs, args.out)
    print(args.out)
