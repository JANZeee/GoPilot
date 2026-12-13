"""Small residual policy / value network with auxiliary ownership supervision."""

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rules import PASS, SIZE

ROOT = Path(__file__).resolve().parents[1]


def device(wanted="mps"):
    if wanted == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    return wanted


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(n, n, 3, padding=1, bias=False),
            nn.BatchNorm2d(n),
            nn.ReLU(),
            nn.Conv2d(n, n, 3, padding=1, bias=False),
            nn.BatchNorm2d(n),
        )

    def forward(self, x):
        return F.relu(x + self.conv(x))


class Net(nn.Module):
    def __init__(self, n=32, blocks=3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(10, n, 3, padding=1, bias=False),
            nn.BatchNorm2d(n),
            nn.ReLU(),
            *[Block(n) for _ in range(blocks)],
        )
        self.point = nn.Sequential(nn.Conv2d(n, 16, 1), nn.ReLU(), nn.Conv2d(16, 1, 1))
        self.territory = nn.Conv2d(n, 1, 1)
        self.pooled = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        z = self.body(x)
        glob = self.pooled(z.mean((-2, -1)))
        pol = torch.cat((self.point(z).flatten(1), glob[:, :1]), dim=1)
        return pol, glob[:, 1].tanh(), self.territory(z).flatten(1).tanh()


class Engine:
    def __init__(self, seed=13, dev="mps", lr=0.002):
        self.device = device(dev)
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.model = Net().to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        self.games = 0
        self.stage = "initial"
        self.model.eval()

    @torch.inference_mode()
    def predict(self, features):
        x = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(self.device)
        p, v, _ = self.model(x)
        y = torch.cat((p, v[:, None]), 1).cpu().numpy()
        return y[:, : (PASS + 1)], y[:, (PASS + 1)]

    def learn(self, buffer, steps, batch=192, lr=0.002):
        self.model.train()
        for group in self.opt.param_groups:
            group["lr"] = lr
        xs, ps, vs, oside = buffer
        totals = []
        for it in range(steps):
            idx = self.rng.integers(len(xs), size=batch)
            a = int(self.rng.integers(8))

            def sym(arr):
                arr = np.rot90(arr, a % 4, axes=(-2, -1))
                if a >= 4:
                    arr = np.flip(arr, -1)
                return np.ascontiguousarray(arr, dtype=np.float32)

            x = sym(xs[idx])
            pi = ps[idx].copy()
            pi[:, :PASS] = sym(pi[:, :PASS].reshape(-1, SIZE, SIZE)).reshape(-1, PASS)
            own = sym(oside[idx]).reshape(-1, PASS)
            x, pi, z, own = [torch.from_numpy(u).to(self.device) for u in (x, pi, vs[idx], own)]
            logits, v, area = self.model(x)
            masked = logits[:, :PASS] + (x[:, 6].flatten(1) - 1) * 1e4
            logits = torch.cat((masked, logits[:, PASS:]), dim=1)
            policy = -(F.log_softmax(logits, 1) * pi).sum(1).mean()
            val = F.mse_loss(v, z)
            ownership = F.mse_loss(area, own)
            loss = policy + val + 0.45 * ownership
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.opt.step()
            self.updates += 1
            totals.append(
                torch.stack((loss.detach(), policy.detach(), val.detach(), ownership.detach()))
            )
        self.model.eval()
        return torch.stack(totals).mean(0).cpu().numpy().tolist()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                format=1,
                board_size=SIZE,
                model=self.model.state_dict(),
                optimizer=self.opt.state_dict(),
                games=self.games,
                updates=self.updates,
                stage=self.stage,
                rng=self.rng.bit_generator.state,
            ),
            tmp,
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, dev="mps", resume=False):
        obj = cls(dev=dev)
        d = torch.load(path, map_location="cpu", weights_only=True)
        assert d["format"] == 1
        obj.model.load_state_dict(d["model"])
        if resume:
            obj.opt.load_state_dict(d["optimizer"])
        obj.games, obj.updates, obj.stage = d["games"], d["updates"], d["stage"]
        obj.rng.bit_generator.state = d["rng"]
        return obj
