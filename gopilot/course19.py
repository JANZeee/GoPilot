"""19x19 frozen-feature distillation and on-policy clipped actor-critic training."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["GOPILOT_SIZE"] = "19"
import numpy as np
import torch
from torch.nn import functional as F

from .logs import write_json
from .network import ROOT
from .student19 import CH, State, Student, step


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def source(folder, n):
    path = folder / f"game-{n:03d}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["truncated"] or meta["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Truncated or corrupt teacher game {path}")
    return path, meta


class Cache:
    """Compact CPU half-precision backbone features, no autograd history."""

    def __init__(self, n):
        self.x = torch.empty((n, CH, 19, 19), dtype=torch.float16, memory_format=torch.channels_last)
        self.p = torch.empty((n, 362))
        self.v = torch.empty((n, 1))
        self.end = 0

    def add(self, batch):
        nxt = self.end + len(batch[0])
        for a, b in zip([self.x, self.p, self.v], batch):
            a[self.end : nxt].copy_(b.detach())
        self.end = nxt

    def get(self, idx, dev):
        return [x[idx].to(dev) for x in [self.x, self.p, self.v]]


def teacher(net, folder, train, valid):
    manifest = [source(folder, n) for n in range(1, train + valid + 1)]
    total = sum(m["steps"] for p, m in manifest)
    boundary = sum(m["steps"] for p, m in manifest[:train])
    sha = hashlib.sha256("".join(m["sha256"] for p, m in manifest).encode()).hexdigest()
    if net.info.get("data_sha", sha) != sha:
        raise ValueError("Teacher corpus changed during resume")
    net.info.update(
        data_sha=sha, train_games=train, val_games=valid, train_n=boundary, val_n=total - boundary
    )
    # Subsequent PPO rounds only read the validation set. Still check every source hash.
    if "imitation_updates" in net.info:
        manifest = manifest[train:]
        total -= boundary
        boundary = 0
    cache = Cache(total)
    target = np.empty((total, 362), np.float32)
    value = np.empty(total, np.float32)
    pending = []
    i = 0
    for n, (path, meta) in enumerate(manifest, 1):
        with np.load(path) as data:
            a = data["actions"]
            j = i + len(a)
            if len(a) != meta["steps"]:
                raise ValueError(path)
            target[i:j] = data["policy"]
            value[i:j] = data["value"]
            h = [State()]
            for action in a:
                pending.append(h)
                if len(pending) == 80:
                    cache.add(net.features(pending))
                    pending = []
                h = h[-7:] + [step(h[-1], int(action))]
            if h[-1].passes != 2:
                raise ValueError(f"Missing terminal passes in {path}")
            i = j
        if n % 10 == 0:
            print(f"cache {n}/{len(manifest)}  {i} positions", flush=True)
    if pending:
        cache.add(net.features(pending))
    if cache.end != total:
        raise RuntimeError("incomplete cache")
    return cache, torch.from_numpy(target), torch.from_numpy(value), boundary


def supervised(net, corpus, idx):
    cache, probs, value, _ = corpus
    logits, v = net.head(*cache.get(idx, net.device))
    target = probs[idx].to(net.device)
    ce = -(F.log_softmax(logits, 1) * target).sum(1)
    mse = (v - value[idx].to(net.device)) ** 2
    top = (logits.argmax(1) == target.argmax(1)).float()
    return ce, mse, top


@torch.no_grad()
def evaluate(net, corpus):
    first = corpus[3]
    stop = corpus[0].end
    chunks = []
    for a in range(first, stop, 128):
        chunks.append(torch.stack(supervised(net, corpus, slice(a, min(a + 128, stop))), 1))
    metrics = torch.cat(chunks, 0).mean(0).cpu().tolist()
    row = dict(zip(["ce", "value_mse", "top1"], metrics))
    net.info.setdefault("validation", {})[net.stage] = row
    print("validation", net.stage, row, flush=True)


def optimize(net, loss):
    net.opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1.0)
    net.opt.step()
    net.updates += 1


def log_loss(net, folder, losses, n):
    averages = torch.stack(losses).mean(0).cpu().tolist()
    losses.clear()
    row = {
        "stage": net.stage,
        "updates": net.updates,
        "positions": n,
        "loss": averages[0],
        "policy": averages[1],
        "value": averages[2],
        "round": net.rounds,
    }
    append(folder / "losses.jsonl", row)
    print(
        f"{net.stage} step {net.updates} loss {averages[0]:.4f} policy {averages[1]:.4f} value {averages[2]:.4f}",
        flush=True,
    )


def save(net, out):
    net.save(out / "latest.pt")
    write_json(
        out / "summary.json",
        dict(
            stage=net.stage,
            updates=net.updates,
            games=net.games,
            rounds=net.rounds,
            device=net.device,
            **net.info,
        ),
    )


def imitate(net, corpus, out, steps):
    if net.stage == "transfer":
        evaluate(net, corpus)
        net.opt = torch.optim.AdamW(net.head.parameters(), lr=0.0014, weight_decay=0.0001)
        net.stage = "imitation"
    losses = []
    while net.updates < steps:
        idx = net.rng.integers(corpus[3], size=96)
        p, v, _ = supervised(net, corpus, idx)
        p, v = p.mean(), v.mean()
        loss = p + 0.65 * v
        optimize(net, loss)
        losses.append(torch.stack((loss, p, v)).detach())
        if net.updates % 20 == 0 or net.updates in (1, steps):
            log_loss(net, out, losses, corpus[3])
        if net.updates % 100 == 0:
            save(net, out)
    evaluate(net, corpus)
    net.info["imitation_updates"] = net.updates
    net.save(out / "imitation.pt")
    save(net, out)


@torch.no_grad()
def rollout(net, out, num):
    """Parallel, complete games. All moves (including pass) sampled from stored behavior."""
    histories = [[State()] for _ in range(num)]
    actions = [[] for _ in histories]
    which = []
    temp = []
    chosen = []
    old_value = []
    old_probs = []
    cache = Cache(num * 722)
    started = time.perf_counter()
    for ply in range(722):
        ids = [i for i, h in enumerate(histories) if h[-1].passes < 2]
        if not ids:
            break
        features = net.features([histories[i] for i in ids])
        # Match the representation used for gradient updates, including CPU fallback.
        features = (features[0].half(), features[1], features[2])
        cache.add(features)
        logits, v = net.head(*features)
        t = 1.0 if ply < 40 else 0.80 if ply < 230 else 0.6
        log_probs = F.log_softmax(logits / t, 1).cpu().numpy()
        probs = np.exp(log_probs.astype(np.float64))
        probs /= probs.sum(1, keepdims=True)
        old_probs.append(log_probs)
        old_value.extend(v.cpu().numpy().tolist())
        for i, p in zip(ids, probs):
            a = int(net.rng.choice(362, p=p))
            which.append(i)
            temp.append(t)
            chosen.append(a)
            h = histories[i]
            actions[i].append(a)
            histories[i] = h[-7:] + [step(h[-1], a)]
        if ply % 100 == 99:
            print(f"round {net.rounds + 1} ply {ply + 1} active {len(ids)}", flush=True)
    scores = np.array([h[-1].score() for h in histories], np.float32)
    done = np.array([h[-1].passes == 2 for h in histories])
    if not done.any():
        raise RuntimeError("no completed games")
    games = []
    for i, (moves, h) in enumerate(zip(actions, histories)):
        games.append(
            {
                "episode": net.games + i + 1,
                "round": net.rounds + 1,
                "score": float(scores[i]),
                "terminal": bool(done[i]),
                "moves": moves,
                "steps": len(moves),
            }
        )
    player = np.array(
        [
            1 if ply % 2 == 0 else -1
            for ply in range(max(map(len, actions)))
            for a in actions
            if ply < len(a)
        ],
        np.float32,
    )
    z = np.sign(scores[which]) * player
    idx = np.flatnonzero(done[which])
    data = [
        torch.from_numpy(x)
        for x in [
            np.array(chosen, np.int64),
            np.array(temp, np.float32),
            np.concatenate(old_probs),
            np.array(old_value, np.float32),
            z,
        ]
    ]
    net.games += num
    net.rounds += 1
    net.info["rl_positions"] = net.info.get("rl_positions", 0) + len(idx)
    report = {
        "round": net.rounds,
        "games": num,
        "positions": len(idx),
        "truncated": int((~done).sum()),
        "black_wins": int(((scores > 0) & done).sum()),
        "seconds": time.perf_counter() - started,
    }
    print(report, flush=True)
    write_json(out / f"selfplay-{net.rounds:03d}.json", games)
    return cache, data, idx, report


def reinforce(net, out, num, epochs):
    """Clipped PPO with a full-game terminal return and a KL penalty."""
    if net.stage != "selfplay":
        net.stage = "selfplay"
        net.opt = torch.optim.AdamW(net.head.parameters(), lr=0.00012, weight_decay=0.0001)
    before = torch.cat([p.detach().cpu().flatten() for p in net.head.parameters()])
    cache, data, valid, report = rollout(net, out, num)
    losses = []
    for epoch in range(epochs):
        net.rng.shuffle(valid)
        for start in range(0, len(valid), 128):
            idx = valid[start : start + 128]
            a, t, old, base, z = [x[idx].to(net.device) for x in data]
            logits, v = net.head(*cache.get(idx, net.device))
            lp = F.log_softmax(logits / t[:, None], 1)
            ratio = (lp - old).gather(1, a[:, None]).squeeze(1).exp()
            adv = z - base
            policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.85, 1.15)).mean()
            val = F.mse_loss(v, z)
            kl = (old.exp() * (old - lp)).sum(1).mean()
            loss = policy + 0.25 * val + 0.12 * kl
            optimize(net, loss)
            losses.append(torch.stack((loss, policy, val)).detach())
            if len(losses) >= 20 or start == 0 or start + 128 >= len(valid):
                log_loss(net, out, losses, net.info["rl_positions"])
    after = torch.cat([p.detach().cpu().flatten() for p in net.head.parameters()])
    report.update(delta_l2=float(torch.linalg.vector_norm(after - before)), updates=net.updates)
    if not report["delta_l2"] > 0 or not torch.isfinite(after).all():
        raise RuntimeError("bad optimizer update")
    net.info.setdefault("selfplay", []).append(report)


def restore_losses(path, updates):
    # Keep completed records only, ignoring a torn last write or updates past the last checkpoint.
    lines = path.read_bytes().splitlines(keepends=True)
    good = [ln for ln in lines if ln.endswith(b"\n") and json.loads(ln)["updates"] <= updates]
    tmp = path.with_suffix(".part")
    tmp.write_bytes(b"".join(good))
    tmp.replace(path)


def run(out, folder, train, valid, steps, rounds, games, epochs, device, resume, seed):
    out.mkdir(exist_ok=True, parents=True)
    if min(train, valid, steps, games, epochs) < 1 or rounds < 0:
        raise ValueError("Use positive counts")
    if resume:
        net = Student.load(out / "latest.pt", device, resume=True)
        for k, v in [
            ("train_games", train),
            ("val_games", valid),
            ("planned_steps", steps),
            ("games_per_round", games),
            ("epochs", epochs),
            ("seed", seed),
        ]:
            if net.info.get(k, v) != v:
                raise ValueError(f"resume requires matching {k}")
        losses = out / "losses.jsonl"
        if losses.is_file():
            restore_losses(losses, net.updates)
    else:
        if (out / "latest.pt").exists() or (out / "losses.jsonl").exists():
            raise FileExistsError("Use a separate --out or --resume")
        if (out / "transfer.pt").exists():
            net = Student.load(out / "transfer.pt", device)
            if net.stage != "transfer" or net.updates != 0:
                raise ValueError("Expected an untrained transfer checkpoint")
        else:
            net = Student(device, seed)
            net.save(out / "transfer.pt")
        net.info.update(
            seed=seed, planned_steps=steps, trainable=sum(p.numel() for p in net.head.parameters())
        )
    print("device", net.device, "stage", net.stage, "updates", net.updates, flush=True)
    net.info.update(games_per_round=games, epochs=epochs)
    if "imitation_updates" in net.info and rounds <= net.rounds:
        print(f"Already at round {net.rounds}. Use a larger --rounds to continue.", flush=True)
        return
    corpus = teacher(net, folder, train, valid)
    if net.stage == "transfer":
        save(net, out)
    if "imitation_updates" not in net.info:
        imitate(net, corpus, out, steps)
    while net.rounds < rounds:
        reinforce(net, out, games, epochs)
        evaluate(net, corpus)
        net.info["selfplay"][-1]["validation"] = net.info["validation"]["selfplay"]
        net.save(out / f"round-{net.rounds:03d}.pt")
        net.save(out / "rl.pt")
        save(net, out)
    print("done", net.updates, net.games, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="19 路 KataGo 蒸馏与 PPO 自我对弈。--rounds 为累计轮数。")
    cli.add_argument("--out", type=Path, default=ROOT / "runs/course19-train")
    cli.add_argument("--folder", type=Path, default=ROOT / "runs/course19-teacher")
    for name, default in [
        ("train", 80),
        ("valid", 16),
        ("steps", 600),
        ("rounds", 3),
        ("games", 24),
        ("epochs", 2),
        ("seed", 1971),
    ]:
        cli.add_argument("--" + name, type=int, default=default)
    cli.add_argument("--device", choices=["cpu", "mps"], default="mps")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(**vars(args))
