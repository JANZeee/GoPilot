"""Original foley for challenge game 3. Uses only the archived public move trace."""

from pathlib import Path
import json
import wave
import numpy as np

ROOT = Path(__file__).resolve().parent
TRACE = ROOT / "../../runs/challenge-rl/moves.jsonl"
SR = 48000
rng = np.random.default_rng(72312)
rows = [json.loads(s) for s in TRACE.open() if s.startswith('{"episode":3,')]
boards = np.array([x["board"] for x in rows], np.int16)
acts = np.array([x["action"] for x in rows[:-1]])
ms = np.array([x["ms"] for x in rows[:-1]])
times = 1.8 + 11.242251207993831 * ms.cumsum() / ms.sum()
times[:6] = 0.15 * np.arange(1, 7)
captures = abs(boards[:-1]).sum((1, 2)) + (acts != 361) - abs(boards[1:]).sum((1, 2))
assert list(acts[-2:]) == [361, 361] and times[-1] < 13.043 and captures[258] == 12
audio = np.zeros((int(16.5 * SR), 2), float)


def place(t, sample, amp, pan):
    i = int(round(t * SR))
    audio[i : i + len(sample)] += sample[:, None] * amp * np.sqrt([1 - pan, 1 + pan])


def tone_noise(t, f, width):
    k = np.fft.rfftfreq(t.size, 1 / SR)
    spec = np.exp(-0.5 * ((k - f) / width) ** 2) * np.minimum(k / 150.0, 1)
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=t.size)) * spec, n=t.size)
    return x / np.std(x)


def stone(white, x, y, lift=False):
    t = np.arange(round(SR * 0.096)) / SR
    attack = 1 - np.exp(-t / 0.00018)
    # Several inharmonic wooden board modes, plus the much shorter stone transient.
    p = rng.uniform(0.91, 1.095) * (1.065 if white else 0.955)
    q = rng.uniform(0.955, 1.035)
    if lift:
        p *= 1.36
    modes = [
        (295 * q, 0.265, 0.015),
        (483 * q, 0.27, 0.0108),
        (744 * q, 0.225, 0.012),
        (1065 * p, 0.91, 0.0047),
        (1547 * p, 0.59, 0.0035),
        (2131 * p, 0.36, 0.0028),
        (3180 * p, 0.31, 0.0018),
        (4182 * p, 0.13, 0.0016),
    ]
    v = 0.0
    for f, a, d in modes:
        if f < 900:
            a *= 0.12 if lift else 0.72 + 0.24 * np.cos(x * np.pi / 8) * np.cos(y * np.pi / 7)
        v += (
            a
            * rng.uniform(0.78, 1.18)
            * np.sin(2 * np.pi * t * f + rng.uniform(-1.4, 1.4))
            * np.exp(-t / (d * rng.uniform(0.92, 1.08)))
        )
    v += 0.59 * tone_noise(t, 2030 * p, 1460) * np.exp(-t / 0.0017)
    v += 0.18 * tone_noise(t, 4210 * p, 2080) * np.exp(-t / 0.00078)
    v += 0.14 * tone_noise(t, 685, 420) * np.exp(-t / 0.006)
    v *= attack
    return v / np.max(abs(v))


# Every legal placement has a tick. The ear hears only a small irregular subset in full.
highlights = {0, 1, 2, 3, 4, 5, 6, 184, 231, 243, 258, 318, 343}
prev = times[6]
for i in range(7, len(acts) - 2):
    if i in highlights:
        prev = times[i]
        continue
    if min(abs(times[i] - times[j]) for j in highlights) < 0.186:
        continue
    if times[i] - prev > rng.uniform(0.225, 0.54) and (rng.random() < 0.16 or captures[i]):
        highlights.add(i)
        prev = times[i]

for i, (t, a, c) in enumerate(zip(times, acts, captures)):
    if a == 361:
        continue
    y, x = divmod(int(a), 19)
    pan = (x - 9) * 0.039 - 0.07
    amp = rng.uniform(0.0021, 0.0049)
    if i in highlights:
        amp = rng.uniform(0.158, 0.216) if i <= 6 else rng.uniform(0.070, 0.143)
        if c >= 3:
            amp = 0.20 if c < 10 else 0.257
    place(t, stone(i % 2, x, y), amp, pan)
    if c >= 3:
        lifted = np.argwhere((boards[i] != 0) & (boards[i + 1] == 0))
        assert len(lifted) == c
        delay = 0.026
        for j in range(min(5, 1 + int(c) // 3)):
            yy, xx = lifted[rng.integers(c)]
            delay += rng.uniform(0.012, 0.036)
            place(
                t + delay,
                stone(not i % 2, xx, yy, True),
                rng.uniform(0.030, 0.062),
                (xx - 9) * 0.038 - 0.06,
            )

# Short closing cue, warm fundamental with soft glass overtones.
t = np.arange(SR * 2) / SR
cue = sum(
    a * np.cos(2 * np.pi * t * f) * np.exp(-t / d)
    for f, a, d in [
        (659.26, 1, 0.31),
        (660.9, 0.25, 0.29),
        (1318.2, 0.23, 0.15),
        (2014, 0.068, 0.091),
        (2885, 0.024, 0.08),
    ]
)
cue *= (1 - np.exp(-t / 0.008)) * np.clip((2 - t) * 4, 0, 1)
place(times[-1] + 0.083, cue, 0.046, 0)

dry = audio.copy()
for off, g, bal in [
    (0.008, 0.080, 0.24),
    (0.0125, 0.066, -0.2),
    (0.021, 0.040, 0.28),
    (0.031, 0.026, -0.25),
    (0.046, 0.015, 0.17),
    (0.061, 0.008, -0.13),
]:
    d = round(off * SR)
    audio[d:] += g * dry[:-d, ::-1] * np.array([1 + bal, 1 - bal])
audio -= audio.mean(axis=0)
audio *= 1.9
with wave.open(str(ROOT / "sound.wav"), "wb") as out:
    out.setparams((2, 2, SR, len(audio), "NONE", "not compressed"))
    out.writeframes((np.clip(audio, -1, 1) * 32767).round().astype("<i2").tobytes())
print(
    "duration",
    len(audio) / SR,
    "peak dB",
    round(20 * np.log10(abs(audio).max()), 2),
    "highlights",
    len(highlights),
    "captures",
    [(i + 1, round(float(times[i]), 3), int(c)) for i, c in enumerate(captures) if c >= 3],
)
