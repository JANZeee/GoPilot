from movie import *
from collections import Counter
import re

sys.path.insert(0, str(ROOT / "tests"))
from verify_open import area

sgf = (DATA / "game-03.sgf").read_text()
seq = re.findall(r";([BW])\[([a-s]{0,2})\]", sgf)
assert len(seq) == 346
for j, (player, vertex) in enumerate(seq):
    assert player == "BW"[j % 2]
    assert (
        t[j]["action"] == (ord(vertex[1]) - 97) * 19 + ord(vertex[0]) - 97
        if vertex
        else t[j]["action"] == 361
    )
assert area(np.array(t[-1]["board"]).ravel().tolist()) == (195, 162) and "RE[B+25.5]" in sgf
p = subprocess.Popen(
    [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        "match.mp4",
        "-an",
        "-vf",
        "crop=960:960:70:60,format=gray",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "pipe:1",
    ],
    stdout=subprocess.PIPE,
)
counter = Counter()
for i in range(total):
    k = bisect.bisect_right(F, i) - 1
    raw = p.stdout.read(960 * 960)
    pic = np.frombuffer(raw, dtype=np.uint8).reshape(960, 960)
    sample = pic[36 : 36 + 48 * 19 : 48, 39 : 39 + 48 * 19 : 48]
    estimate = np.where(sample < 100, 1, np.where(sample > 214, -1, 0))
    ref = np.array(t[k]["board"])
    if not np.array_equal(ref, estimate):
        print(
            i,
            k,
            "errors",
            np.argwhere(estimate != ref)[:8],
            sample[estimate != ref][:8],
            ref[estimate != ref][:8],
        )
        sys.exit(1)
    counter[k] += 1
assert p.stdout.read() == b"" and p.wait() == 0 and len(counter) == 347
print(
    "Verified",
    len(seq),
    "moves and",
    sum(counter.values()),
    "frames, min/max frames for each move",
    min(counter.values()),
    max(counter.values()),
)
