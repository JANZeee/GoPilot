"""Frozen OpenAI CLIP ViT-B/32, direct inference from OpenCLIP safetensors.

Weights/config: https://huggingface.co/timm/vit_base_patch32_clip_224.openai
BPE vocabulary: https://github.com/openai/CLIP/blob/main/clip/bpe_simple_vocab_16e6.txt.gz
See assets/LICENSE-CLIP.txt. Network access is opt-in via python -m gopilot.clip --fetch.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import ftfy
import numpy as np
import regex
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

_ASSETS = Path(__file__).resolve().parents[1] / "assets"
_MODEL = "timm/vit_base_patch32_clip_224.openai"
_REV = "a6f597a30f7b82c51704746581f9a4e41421e878"
_SHA256 = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
_FILE = "open_clip_model.safetensors"
_MEAN = np.asarray([0.48145466, 0.45782750, 0.40821073], np.float32)
_STD = np.asarray([0.26862954, 0.26130258, 0.27577711], np.float32)


def model_path() -> Path:
    override = os.getenv("GOPILOT_CLIP")
    if override:
        return Path(override).expanduser()
    cache = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    hub = Path(os.environ.get("HF_HUB_CACHE", cache / "hub")).expanduser()
    existing = hub / ("models--" + _MODEL.replace("/", "--")) / "snapshots" / _REV / _FILE
    return existing if existing.is_file() else _ASSETS / _FILE


def fetch() -> Path:
    """Fetch the pinned checkpoint only on request. Never overwrite another file."""
    import urllib.request

    path = model_path()
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != _SHA256:
                raise ValueError(f"Unexpected checkpoint checksum at {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{_MODEL}/resolve/{_REV}/{_FILE}"
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / _FILE
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as f:
            while block := response.read(1 << 20):
                digest.update(block)
                f.write(block)
        if digest.hexdigest() != _SHA256:
            raise ValueError("CLIP download failed SHA-256 check")
        os.link(part, path)
    return path


@lru_cache(maxsize=1)
def _bpe():
    # Build the original byte alphabet and infer token IDs from merge order.
    direct = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174]
    other = sorted(set(range(256)) - set(direct))
    chars = [chr(b) for b in direct] + [chr(256 + i) for i in range(len(other))]
    with gzip.open(_ASSETS / "bpe_simple_vocab_16e6.txt.gz", "rt", encoding="utf8") as file:
        next(file)
        merges = [tuple(next(file).split()) for _ in range(48894)]
    vocab = chars + [c + "</w>" for c in chars] + ["".join(m) for m in merges]
    return (
        dict(zip(direct + other, chars)),
        dict(zip(merges, range(len(merges)))),
        {word: index for index, word in enumerate(vocab)},
    )


@lru_cache(maxsize=1024)
def _word(token: str) -> tuple[int, ...]:
    alphabet, rank, vocab = _bpe()
    pieces = [alphabet[b] for b in token.encode("utf-8")]
    pieces[-1] += "</w>"
    while len(pieces) > 1:
        ranked = (pair for pair in zip(pieces, pieces[1:]) if pair in rank)
        best = min(ranked, key=rank.__getitem__, default=None)
        if best is None:
            break
        out = []
        i = 0
        while i < len(pieces):
            if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == best:
                out.append(pieces[i] + pieces[i + 1])
                i += 2
            else:
                out.append(pieces[i])
                i += 1
        pieces = out
    return tuple(vocab[p] for p in pieces)


_TOKEN = regex.compile(r"'(?:re|ve|ll|s|t|m|d)|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+")


def tokenize(sentence: str) -> list[int]:
    cleaned = html.unescape(html.unescape(ftfy.fix_text(sentence))).lower()
    ids = [i for word in _TOKEN.findall(cleaned) for i in _word(word)]
    return [49406, *ids[:75], 49407]


def _pixels(tile: Image.Image) -> np.ndarray:
    rgb = tile.convert("RGB")
    w, h = rgb.size
    rgb = rgb.resize((w * 224 // min(w, h), h * 224 // min(w, h)), Image.Resampling.BICUBIC)
    x, y = round((rgb.width - 224) / 2), round((rgb.height - 224) / 2)
    return np.asarray(rgb.crop((x, y, x + 224, y + 224)))


class ClipEncoder:
    """Batch-first dual encoder. No optimizer state or gradients for backbone weights."""

    def __init__(self, device="mps"):
        self.device = torch.device(
            device if device != "mps" or torch.backends.mps.is_available() else "cpu"
        )
        self.dtype = torch.float16 if self.device.type == "mps" else torch.float32
        path = model_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} missing. Set GOPILOT_CLIP or run python -m gopilot.clip --fetch"
            )
        self.w = {k: v.to(self.device, dtype=self.dtype) for k, v in load_file(path).items()}
        if self.w["visual.positional_embedding"].shape != (50, 768):
            raise ValueError("Expected a ViT-B/32 OpenCLIP checkpoint")

    def _norm(self, x, name):
        return F.layer_norm(x, (x.shape[-1],), self.w[name + ".weight"], self.w[name + ".bias"])

    def _linear(self, x, name, sep="."):
        return F.linear(x, self.w[name + sep + "weight"], self.w[name + sep + "bias"])

    def _blocks(self, x, visual: bool):
        batch, steps, width = x.shape
        for i in range(12):
            block = ("visual." if visual else "") + f"transformer.resblocks.{i}."
            z = self._norm(x, block + "ln_1")
            qkv = self._linear(z, block + "attn.in_proj", "_")
            q, k, v = qkv.reshape(batch, steps, 3, width // 64, 64).permute(2, 0, 3, 1, 4).unbind()
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=not visual)
            z = attended.transpose(1, 2).reshape(batch, steps, width)
            x = x + self._linear(z, block + "attn.out_proj")
            z = self._linear(self._norm(x, block + "ln_2"), block + "mlp.c_fc")
            x = x + self._linear(z * torch.sigmoid(1.702 * z), block + "mlp.c_proj")
        return x

    @torch.inference_mode()
    def encode(self, tiles: list[Image.Image]) -> np.ndarray:
        """Return unit-norm float32 rows. Limit transient memory for large boards."""
        rows = []
        for i in range(0, len(tiles), 32):
            pixels = np.stack([_pixels(tile) for tile in tiles[i : i + 32]]).astype(np.float32)
            pixels = (pixels / 255.0 - _MEAN) / _STD
            x = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(self.device, dtype=self.dtype)
            patches = F.conv2d(x, self.w["visual.conv1.weight"], stride=32).flatten(2).transpose(1, 2)
            token = self.w["visual.class_embedding"].expand(len(x), 1, -1)
            x = torch.cat((token, patches), dim=1) + self.w["visual.positional_embedding"]
            x = self._blocks(self._norm(x, "visual.ln_pre"), visual=True)
            x = self._norm(x[:, 0], "visual.ln_post") @ self.w["visual.proj"]
            rows.append(F.normalize(x.float()).cpu().numpy())
        return np.concatenate(rows) if rows else np.empty((0, 512), np.float32)

    @torch.inference_mode()
    def text(self, prompts: list[str]) -> np.ndarray:
        """Encode natural-language prompts at the end-of-text position."""
        rows = []
        for i in range(0, len(prompts), 32):
            seqs = [tokenize(p) for p in prompts[i : i + 32]]
            n = max(map(len, seqs))
            ids = torch.tensor([s + [0] * (n - len(s)) for s in seqs], device=self.device)
            x = F.embedding(ids, self.w["token_embedding.weight"]) + self.w["positional_embedding"][:n]
            x = self._blocks(x, visual=False)
            eos = torch.tensor([len(s) - 1 for s in seqs], device=self.device)
            pooled = x[torch.arange(len(seqs), device=self.device), eos]
            x = self._norm(pooled, "ln_final") @ self.w["text_projection"]
            rows.append(F.normalize(x.float()).cpu().numpy())
        return np.concatenate(rows) if rows else np.empty((0, 512), np.float32)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Find or download the CLIP ViT-B/32 checkpoint")
    parser.add_argument("--fetch", action="store_true", help="Download if missing and verify checksum")
    print(fetch() if parser.parse_args().fetch else model_path())
