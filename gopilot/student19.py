"""Frozen 19x19 towers, trainable local policy residual and pooled pass/value residuals."""

import gzip
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .network import ROOT, Net
from .network import device as get_device
from .rules import PASS, SIZE, State, _unpack

LZ = ROOT / "external/local/leela/39d46507.gz"
LZ_SHA = "39d465076ed1bdeaf4f85b35c2b569f604daa60076cbee9bbaab359f92a7c1c4"
OLD = ROOT / "weights/policy-19.pt"
OLD_SHA = "29aedc7a301ff938bd98f78acc8ed575e65f564da0e5626a9a55a3f653cb215e"
CH = 47


def encode(history):
    """Leela uses A1 at the first index. Public position features use A19."""
    s = history[-1]
    boards = history[-8:][::-1]
    planes = np.zeros((18, 19, 19), np.float32)
    masks = [z.black for z in boards] + [z.white for z in boards]
    black, white = _unpack(masks).reshape(2, len(boards), 19, 19)
    planes[: len(boards)], planes[8 : 8 + len(boards)] = (
        (black, white) if s.turn == 1 else (white, black)
    )
    planes[16 if s.turn == 1 else 17] = 1
    return np.concatenate([planes[:, ::-1], s.features()])


def step(s, a):
    if a == PASS and not s._analysis[3] and s.passes < 2:
        return State(s.black, s.white, -s.turn, -1, s.passes + 1, s.ply + 1, PASS)
    return s.play(a)


class Frozen(nn.Module):
    """Import v1 text coefficients with batch normalization folded into convolutions."""

    def __init__(self):
        super().__init__()
        if not LZ.exists():
            raise FileNotFoundError("请先运行 bash external/fetch-19.sh")
        with gzip.open(LZ, "rb") as f:
            raw = f.read()
        if (
            hashlib.sha256(raw).hexdigest() != LZ_SHA
            or hashlib.sha256(OLD.read_bytes()).hexdigest() != OLD_SHA
        ):
            raise ValueError("19x19 backbone hash mismatch")
        it = iter(raw.splitlines())
        if next(it) != b"1":
            raise ValueError("Requires side-to-move v1 value head")

        def row():
            return torch.from_numpy(np.fromstring(next(it), dtype=np.float32, sep=" "))

        def conv(cin, cout, k=3):
            module = nn.Conv2d(cin, cout, k, padding=k // 2)
            w, b, m, v = row(), row(), row(), row()
            inv = torch.rsqrt(v + 1e-5)
            module.weight.data.copy_(w.view_as(module.weight) * inv[:, None, None, None])
            module.bias.data.copy_((b - m) * inv)
            return module

        def linear(cin, cout):
            module = nn.Linear(cin, cout)
            module.weight.data.copy_(row().view_as(module.weight))
            module.bias.data.copy_(row())
            return module

        self.start = conv(18, 128)
        self.tower = nn.ModuleList(
            [nn.Sequential(conv(128, 128), nn.ReLU(), conv(128, 128)) for _ in range(10)]
        )
        self.p = conv(128, 2, 1)
        self.pl = linear(722, 362)
        self.v = conv(128, 1, 1)
        self.vl = nn.Sequential(linear(361, 256), nn.ReLU(), linear(256, 1))
        if next(it, None) is not None:
            raise ValueError("Unexpected data")
        base = Net()
        base.load_state_dict(torch.load(OLD, weights_only=True, map_location="cpu")["model"])
        self.local = base.body
        self.eval().requires_grad_(False)

    def forward(self, x):
        local = x[:, 18:]
        h = self.start(x[:, :18]).relu()
        for block in self.tower:
            h = (h + block(h)).relu()
        p, v = self.p(h).relu(), self.v(h).relu()
        logit = self.pl(p.flatten(1))
        points = logit[:, :361].reshape(-1, 1, 19, 19).flip(2)
        policy = torch.cat([points.flatten(1), logit[:, 361:]], 1).float()
        val = self.vl(v.flatten(1)).float()
        logp = (points - logit.amax(1)[:, None, None, None]).clamp_min(-20) / 5
        feat = torch.cat(
            [
                local,
                self.local(local),
                p.flip(2),
                v.flip(2),
                logp,
                val.tanh().to(x.dtype)[:, :, None, None].expand_as(v),
            ],
            1,
        )
        return feat, policy, val


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(CH, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1), nn.SiLU()
        )
        self.policy = nn.Conv2d(32, 1, 1)
        self.global_head = nn.Linear(32, 2)
        for layer in [self.policy, self.global_head]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, feat, prior, raw):
        x = self.body(feat.float())
        glob = self.global_head(x.mean((2, 3)))
        delta = torch.cat((self.policy(x).flatten(1), glob[:, :1]), 1)
        logits = prior.float() + 3 * (delta / 3).tanh()
        points = logits[:, :361].masked_fill(feat[:, 6].flatten(1) < 0.5, -1e4)
        value = (raw[:, 0].float() + 1.6 * (glob[:, 1] / 1.6).tanh()).tanh()
        return torch.cat([points, logits[:, 361:]], 1), value


class Student:
    def __init__(self, device="cpu", seed=1971):
        if SIZE != 19:
            raise ValueError("GOPILOT_SIZE=19 required")
        self.device = get_device(device)
        self.dtype = torch.float16 if self.device == "mps" else torch.float32
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.frozen = Frozen().to(
            device=self.device, dtype=self.dtype, memory_format=torch.channels_last
        )
        self.head = Adapter().to(device=self.device, memory_format=torch.channels_last)
        self.rng = np.random.default_rng(seed)
        self.updates = self.games = self.rounds = 0
        self.stage = "transfer"
        self.opt = None
        self.info = {}

    @torch.no_grad()
    def features(self, histories):
        x = torch.from_numpy(np.stack([encode(h) for h in histories]))
        x = x.to(device=self.device, dtype=self.dtype, memory_format=torch.channels_last)
        return self.frozen(x)

    @torch.no_grad()
    def predict(self, histories):
        logits, v = self.head(*self.features(histories))
        return logits.softmax(1).cpu().numpy(), v.cpu().numpy()

    @torch.no_grad()
    def decide(self, history, sims=1):
        """One forward pass, or re-rank the top k legal candidates in a single batch."""
        s = history[-1]
        if s.passes >= 2 or sims < 1:
            raise ValueError("invalid state or budget")
        probs, values = self.predict([history])
        pi, v = probs[0], float(values[0])
        if sims > 1:
            candidates = [int(a) for a in np.argsort(-pi)[: sims - 1] if pi[a] > 1e-6]
            nxt = [step(s, a) for a in candidates]
            _, opp = self.predict([history[-7:] + [child] for child in nxt])
            scores = np.zeros_like(pi)
            for a, child, w in zip(candidates, nxt, opp):
                q = -float(w) if child.passes < 2 else float(np.sign(child.score()) * s.turn)
                scores[a] = pi[a] * np.exp(3.5 * (q - v))
            pi = scores / scores.sum()
        return int(pi.argmax()), pi, v

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        torch.save(
            {
                "format": "student19-v1",
                "lz": LZ_SHA,
                "old": OLD_SHA,
                "head": self.head.state_dict(),
                "optimizer": self.opt.state_dict() if self.opt else None,
                "stage": self.stage,
                "updates": self.updates,
                "games": self.games,
                "rounds": self.rounds,
                "info": self.info,
                "rng": self.rng.bit_generator.state,
            },
            tmp,
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, device="cpu", resume=False):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["format"], data["lz"], data["old"]) != ("student19-v1", LZ_SHA, OLD_SHA):
            raise ValueError("Incompatible checkpoint")
        obj = cls(device)
        obj.head.load_state_dict(data["head"])
        for k in ["stage", "updates", "games", "rounds", "info"]:
            setattr(obj, k, data[k])
        obj.rng.bit_generator.state = data["rng"]
        if resume and data["optimizer"]:
            obj.opt = torch.optim.AdamW(obj.head.parameters())
            obj.opt.load_state_dict(data["optimizer"])
        return obj
