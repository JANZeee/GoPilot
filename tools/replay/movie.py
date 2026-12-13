from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
from pathlib import Path
import json, sys, glob, hashlib, subprocess, functools, math, bisect

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "runs/challenge-rl"


def read_rows(name):
    return [
        json.loads(s) for s in (DATA / name).read_text().splitlines() if s.startswith('{"episode":3,')
    ]


g = read_rows("episodes.jsonl")[0]
t = read_rows("moves.jsonl")
summary = json.loads((DATA / "summary.json").read_text())
assert (
    hashlib.sha256((ROOT / "weights/student-19.pt").read_bytes()).hexdigest()
    == summary["checkpoint_sha256"]
)
assert (
    len(t) == 347
    and g["updates"] == 1090
    and g["side"] == 1
    and g["margin"] == 25.5
    and g["finish"] == "passes"
)
fps = 60
total = 990
elapsed = np.cumsum([x["ms"] for x in t[:-1]])
times = np.array(
    [0] + [0.15 * k for k in range(1, 7)] + list(1.8 + elapsed[6:] * g["seconds"] / elapsed[-1])
)


# Explicit distinct frames at 60Hz with the smallest possible quantization error.
def timing(ts):
    dp = np.zeros(total + 1)
    prev = []
    for time in ts:
        v = dp + (np.arange(total + 1) - time * fps) ** 2
        opt = np.minimum.accumulate(v)
        indexes = np.maximum.accumulate(np.where(v == opt, np.arange(total + 1), 0))
        dp = np.concatenate([[float("inf")], opt[:-1]])
        prev.append(indexes)
    end = int(dp.argmin())
    out = []
    for row in reversed(prev):
        end = int(row[end - 1])
        out.append(end)
    return np.array(out[::-1])


F = timing(times)
assert F[0] == 0 and (np.diff(F) > 0).all()
print("timeline", F[6], F[7], F[244], F[259], F[-1], np.max(abs(F / fps - times)), flush=True)
CAP = [(0, 0)]
lost = [[]]
for i, (a, b) in enumerate(zip(t, t[1:])):
    assert a["ply"] == i and a["turn"] == (1 if i % 2 == 0 else -1)
    ob, nb = np.array(a["board"]).ravel(), np.array(b["board"]).ravel()
    removed = np.flatnonzero((ob == -a["turn"]) & (nb == 0)).tolist()
    lost.append(removed)
    bc, wc = CAP[-1]
    if a["turn"] == 1:
        bc += len(removed)
    else:
        wc += len(removed)
    CAP.append((bc, wc))
assert CAP[-1] == (45, 33) and len(lost[259]) == 12 and len(lost[244]) == 11


def coord(a):
    return "ABCDEFGHJKLMNOPQRST"[a % 19] + str(19 - a // 19) if a < 361 else "停一手"


def xy(a):
    return 117 + (a % 19) * 48, 108 + (a // 19) * 48


W, H = 1920, 1080
C = "#F6F5EB"
M = "#ABBFBA"
mint = "#72E3BC"
gold = "#F3C580"
line = "#314943"
dim = "#84A59A"
red = "#E86538"
fonts = {
    "cn": (
        glob.glob("/System/Library/AssetsV2/com_apple_MobileAsset_Font*/**/AssetData/PingFang.ttc")[0],
        3,
    ),
    "en": ("/System/Library/Fonts/Avenir Next.ttc", 5),
}
fonts.update(
    {
        "md": (fonts["cn"][0], 7),
        "bd": (fonts["cn"][0], 11),
        "bold": (fonts["en"][0], 0),
        "med": (fonts["en"][0], 2),
        "num": ("/System/Library/Fonts/Menlo.ttc", 0),
    }
)


@functools.lru_cache(None)
def font(style, n):
    fn, idx = fonts[style]
    return ImageFont.truetype(fn, n, index=idx)


def label(img, x, y, s, n, color=C, style="md", align="l"):
    d = ImageDraw.Draw(img)
    d.text((x, y), str(s), fill=color, font=font(style, n), anchor=align + "m")


def paste(im, obj, x, y):
    im.paste(obj, (int(x - obj.width // 2), int(y - obj.height // 2)), obj)


def stone(black, r):
    width = int((r + 8) * 2)
    q = 4
    u = (np.arange(width * q) + 0.5 - width * q * 0.5) / (q * r)
    xx, yy = np.meshgrid(u, u)
    g = xx**2 + yy**2
    z = np.sqrt(np.maximum(1.0 - g, 0))
    lam = 0.82 * z - 0.34 * xx - 0.46 * yy
    spec = np.exp(
        -((xx + 0.31) ** 2 / 0.075 + (yy + 0.44) ** 2 / 0.042 + 0.9 * (xx + 0.3) * (yy + 0.44))
    )
    halo = np.exp(-((xx + 0.25) ** 2 / 0.54 + (yy + 0.4) ** 2 / 0.3))
    edge = np.exp(-(((np.sqrt(g) - 0.976) / 0.018) ** 2))
    if black:
        luminosity = 7 + 13 * lam + 22 * halo + 27 * spec + np.maximum(0, -lam) * 18 + 10 * edge
        rgb = np.dstack([luminosity * 0.94, luminosity * 1.01 + 1, luminosity * 1.045 + 3])
    else:
        luminosity = 166 + 78 * np.maximum(0, lam) + 10 * spec + 11 * halo + 9 * edge
        rgb = np.dstack([luminosity + 6, luminosity + 5, luminosity])
    shadow = Image.new("RGBA", (width * q,) * 2, (0, 0, 0, 0))
    for dx, dy, alpha, blur in [(1.75, 3.4, 100, 2.35), (0.2, 1.3, 142, 0.84)]:
        mask = Image.fromarray(
            (((xx - dx / r) ** 2 + (yy - dy / r) ** 2 < 1) * alpha).astype("uint8")
        ).filter(ImageFilter.GaussianBlur(blur * q))
        layer = Image.new("RGBA", shadow.size, (21, 11, 4, 0))
        layer.putalpha(mask)
        shadow = Image.alpha_composite(shadow, layer)
    top = Image.fromarray(np.clip(np.dstack([rgb, 255 * (g < 1)]), 0, 255).astype("uint8"))
    return Image.alpha_composite(shadow, top).resize((width, width), Image.Resampling.LANCZOS)


stones = {1: stone(True, 23.3), -1: stone(False, 23.3)}


def dotmark(color, r=8, thick=3):
    scale = 5
    s = (r + 2) * 2
    obj = Image.new("RGBA", (s * scale,) * 2)
    ImageDraw.Draw(obj).ellipse(
        (2 * scale, 2 * scale, (s - 2) * scale - 1, (s - 2) * scale - 1),
        outline=color,
        width=thick * scale,
    )
    return obj.resize((s, s), Image.Resampling.LANCZOS)


mark = {1: dotmark("#7bffdb", 9, 4), -1: dotmark("#cb471d", 9, 4)}


def canvas():
    rng = np.random.default_rng(909)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    l = (
        14 * np.exp(-((x - 680) ** 2 / 860000 + (y - 280) ** 2 / 530000))
        + 4 * np.exp(-((x - 1810) ** 2) / 135000 - (y - 920) ** 2 / 105000)
        + rng.normal(0, 0.57, x.shape)
    )
    bg = Image.fromarray(np.stack([l * 0.6 + 10, l * 1.08 + 28, l * 0.94 + 26], 2).astype("uint8"))
    mask = Image.new("L", bg.size)
    ImageDraw.Draw(mask).rounded_rectangle((48, 60, 1051, 1056), 23, 140)
    bg.paste((0, 4, 4), (0, 0, W, H), mask.filter(ImageFilter.GaussianBlur(23)))
    # Longitudinal cut timber, quiet grain on the playing surface.
    S = 990
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)

    def noise(c, r):
        data = rng.normal(size=(r, c)).astype("float32")
        return np.array(Image.fromarray(data).resize((S, S), Image.Resampling.BICUBIC))

    warp = x + noise(5, 4) * 2.5 + noise(14, 6) * 0.3 + np.cos(y / 172 + x / 160)
    lum = (
        noise(10, 2) * 2.3
        + noise(72, 4) * 1.25
        + noise(580, 8) * 1.5
        + noise(930, 24) * 1.45
        + noise(990, 990) * 1.25
        + np.sin(warp * 1.4) * 1.15
        + np.sin(warp * 0.3) * 1.1
    )
    lum += 12 - 0.012 * y - 0.003 * x - ((x - 500) ** 2 + (y - 480) ** 2) / 61000
    rgb = np.dstack([lum * 0.82 + 224, lum * 0.99 + 172, lum * 1.06 + 104])
    wood = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(wood)
    d.rounded_rectangle((1, 1, S - 2, S - 2), 19, outline="#F7D198", width=2)
    d.rounded_rectangle((4, 4, S - 5, S - 5), 17, outline="#D9A568", width=1)
    grid = Image.new("RGBA", (S, S))
    d = ImageDraw.Draw(grid)
    for i in range(19):
        pos = 63 + 48 * i
        k = 2 if i in (0, 18) else 1
        d.line((63, pos, 927, pos), fill=(57, 33, 11, 215), width=k)
        d.line((pos, 63, pos, 927), fill=(57, 33, 11, 215), width=k)
        for other in (21, 969):
            label(grid, pos, other, "ABCDEFGHJKLMNOPQRST"[i], 20, "#62411F", "med", "m")
            label(grid, other, pos, str(19 - i), 19, "#62411F", "med", "m")
    for x in [207, 495, 783]:
        for y in [207, 495, 783]:
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#362716")
    wood.paste(grid, mask=grid)
    edge = Image.new("L", (S, S))
    ImageDraw.Draw(edge).rounded_rectangle((0, 0, S - 1, S - 1), 20, 255)
    ImageDraw.Draw(bg).rounded_rectangle((54, 49, 1043, 1041), 20, fill="#9C6436")
    bg.paste(wood, (54, 45), edge)
    d = ImageDraw.Draw(bg)
    for y in [134, 368, 795]:
        d.line((1110, y, 1856, y), line, width=2)
    # Header insignia
    d.rounded_rectangle((1110, 55, 1170, 115), 14, fill=gold)
    for n in [1125, 1140, 1155]:
        d.line((n, 62, n, 108), "#81562B", 2)
        d.line((1117, n - 1055, 1163, n - 1055), "#81562B", 2)
    d.ellipse((1115, 60, 1135, 80), "#152622")
    d.ellipse((1144, 89, 1166, 111), C)
    label(bg, 1191, 85, "19 路围棋", 37, C, "bd")
    label(bg, 1397, 85, "训练后对战", 29, M, "md")
    d.line((1371, 69, 1371, 101), line, 2)
    label(bg, 1854, 85, "棋谱回放  03", 25, gold, "md", "r")
    label(bg, 1111, 174, "对弈双方", 23, M)
    label(bg, 1652, 174, "平均每手", 23, M, "md", "r")
    label(bg, 1854, 174, "提子", 23, M, "md", "r")
    for y, side, name, latency in [
        (235, 1, "GoPilot", g["our_ms"]),
        (315, -1, "KataGo B6", g["their_ms"]),
    ]:
        if side == 1:
            d.ellipse((1110, y - 28, 1166, y + 28), fill="#7B918B")
        paste(bg, stone(side == 1, 26), 1138, y)
        label(bg, 1190, y, name, 47, mint if side == 1 else C, "bold" if side == 1 else "med")
        label(bg, 1652, y, f"{latency:.1f} ms", 32, C, "med", "r")
    label(bg, 1110, 428, "第", 32, M)
    label(bg, 1312, 428, "手", 32, M)
    label(bg, 1367, 428, "/  346", 29, dim, "med")
    label(bg, 1110, 530, "GoPilot 局面估值", 30, C, "md")
    for y, txt in [(597, "黑优"), (667, "均势"), (737, "白优")]:
        label(bg, 1110, y, txt, 22, M, "md")
        for x in range(1180, 1855, 13):
            d.line((x, y, x + 6, y), "#557069" if y == 667 else line, 1)
    return bg


BASE = canvas()
values = [(i + 1, a["value"]) for i, a in enumerate(t) if a.get("source") == "candidate"]


def graph(im, k):
    v = [(n, s) for n, s in values if n <= k]
    if not v:
        label(im, 1855, 530, "等待黑方落子", 24, M, "md", "r")
        return
    u = v[-1][1]
    label(im, 1854, 529, f"{u:+.2f}", 37, mint if u >= 0 else gold, "med", "r")
    sc = 3
    canvas = Image.new("RGBA", (700 * sc, 176 * sc))
    d = ImageDraw.Draw(canvas)
    pts = [(round((11 + (n - 7) * 673 / 338) * sc), round((88 - s * 70) * sc)) for n, s in v]
    if len(pts) > 1:
        d.polygon([(pts[0][0], 88 * sc)] + pts + [(pts[-1][0], 88 * sc)], fill=(83, 201, 157, 32))
        d.line(pts, fill=mint, width=4 * sc, joint="curve")
    x, y = pts[-1]
    d.ellipse((x - 8 * sc, y - 8 * sc, x + 8 * sc, y + 8 * sc), mint)
    d.ellipse((x - 3 * sc, y - 3 * sc, x + 3 * sc, y + 3 * sc), C)
    curve = canvas.resize((700, 176), Image.Resampling.LANCZOS)
    im.paste(curve, (1169, 579), curve)


def caption(im, k):
    d = ImageDraw.Draw(im)
    if k == 346:
        label(im, 1110, 856, "终局    双方停一手", 28, M)
        label(im, 1110, 935, "GoPilot", 53, mint, "bold")
        label(im, 1325, 935, "执黑胜", 46, C, "bd")
        label(im, 1500, 936, "25.5", 67, gold, "bold")
        label(im, 1664, 935, "目", 46, C, "bd")
        label(im, 1110, 1007, "黑 195    ·    白 162    ·    黑贴 7.5 目", 28, M)
    elif k >= 244:
        label(im, 1110, 849, "关键提子", 27, gold, "md")
        for j, n in enumerate([244, 259]):
            if k < n:
                continue
            y = 917 + j * 74
            label(im, 1110, y, "第 " + str(n) + " 手", 30, M)
            paste(im, stones[t[n - 1]["turn"]], 1346, y)
            label(
                im, 1392, y, "白棋  M2" if n == 244 else "黑棋  E14", 34, C if n == 244 else mint, "bd"
            )
            label(im, 1854, y, "提 " + str(len(lost[n])) + " 子", 35, C if n == 244 else mint, "bd", "r")
    else:
        title, a, b = (
            ("指定开局", "前 6 手按预设棋谱落子", "从第 7 手起，双方自主选点。")
            if k <= 6
            else ("本局设置", "GoPilot 执黑先行", "黑贴 7.5 目，KataGo 每手最多访问 6 次。")
            if k < 88
            else ("训练记录", "72 局自我对弈", "教师蒸馏 600 步，PPO 强化学习 490 步。")
            if k < 185
            else ("下边交锋", "黑棋在 M1 提 3 子", "第 185 手，黑方累计提子达到 6 子。")
        )
        label(im, 1110, 850, title, 27, gold)
        label(im, 1109, 926, a, 46, C, "bd")
        label(im, 1110, 1002, b, 28, M, "md")


def render(k):
    im = BASE.copy()
    row = t[k]
    for a, s in enumerate(np.array(row["board"]).ravel()):
        if s:
            paste(im, stones[s], *xy(a))
    d = ImageDraw.Draw(im)
    for y, c in zip([235, 315], CAP[k]):
        label(im, 1855, y, c, 43, C, "med", "r")
    label(im, 1285, 425, str(k), 70, C, "bold", "r")
    if k == 0:
        label(im, 1854, 427, "准备开局", 31, gold, "md", "r")
    elif k == 346:
        label(im, 1854, 427, "对局结束", 31, gold, "md", "r")
    else:
        move = t[k - 1]
        a = move["action"]
        side = move["turn"]
        if a < 361:
            paste(im, mark[side], *xy(a))
        label(
            im,
            1854,
            427,
            ("黑棋    " if side == 1 else "白棋    ") + coord(a),
            35,
            mint if side == 1 else C,
            "md",
            "r",
        )
    d.rounded_rectangle((1110, 479, 1855, 485), 3, "#344D46")
    if k:
        d.rounded_rectangle(
            (1110, 479, 1110 + max(6, int(745 * k / 346)), 485), 3, gold if k == 346 else mint
        )
    graph(im, k)
    caption(im, k)
    return im


if __name__ == "__main__":
    if "encode" not in sys.argv:
        for k in (6, 136, 244, 259, 346):
            render(k).save(f"preview-{k}.png")
    else:
        out = Path("match.mp4")
        ff = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1920x1080",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-i",
                "sound.wav",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-threads",
                "5",
                "-g",
                "120",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "scale=out_color_matrix=bt709",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-movflags",
                "+faststart",
                "-metadata",
                "title=GoPilot 对战 KataGo B6 · 第 3 局",
                "-metadata",
                "comment=19×19 棋谱回放。按记录用时重建对局，配合成音效。",
                "-metadata",
                "artist=GoPilot",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )
        for idx, start in enumerate(F):
            data = render(idx).tobytes()
            end = F[idx + 1] if idx < 346 else total
            for _ in range(start, end):
                ff.stdin.write(data)
            if idx % 100 == 0:
                print(idx, flush=True)
        ff.stdin.close()
        assert ff.wait() == 0
        print(out.stat().st_size, flush=True)
