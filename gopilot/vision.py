"""Read 9×9, 13×13 or 19×19 Go boards from RGB window pixels only.

Each distinct intersection texture is classified by CLIP and checked against
an independent photometric observation. Reuse predictions only for identical
RGB patches so unchanged stones need no additional model inference.
"""

from __future__ import annotations

import argparse
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .clip import ClipEncoder

SIZE = int(os.environ.get("GOPILOT_SIZE", "9"))
_SIZES = (9, 13, 19)
_ROOT = Path(__file__).resolve().parents[1]
_HEAD = _ROOT / "weights" / "vision.npz"
_LABELS = np.array([0, 1, -1], dtype=np.int8)
_PROMPTS = [
    "an empty intersection of black grid lines on a brown wooden Go board",
    "a shiny round black Go stone on a brown wooden game board",
    "a shiny round white Go stone on a brown wooden game board",
]


@dataclass(frozen=True)
class Grid:
    left: int
    top: int
    side: int
    size: int = SIZE

    @property
    def step(self) -> float:
        return self.side / (self.size + 1)

    def point(self, r: int, c: int) -> tuple[int, int]:
        if not (0 <= r < self.size and 0 <= c < self.size):
            raise IndexError((r, c))
        return round(self.left + (c + 1) * self.step), round(self.top + (r + 1) * self.step)

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.top : self.top + self.side, self.left : self.left + self.side, :3]

    def tile(self, image: np.ndarray, r: int, c: int) -> Image.Image:
        x, y = self.point(r, c)
        radius = round(self.step / 2)
        return Image.fromarray(image[y - radius : y + radius, x - radius : x + radius, :3])


def _wood(pixels: np.ndarray) -> np.ndarray:
    r, g, b = np.moveaxis(pixels[..., :3], -1, 0)
    return (r >= 161) & (r <= 203) & (g >= 114) & (g <= 151) & (b >= 43) & (b <= 84)


def _groups(image: np.ndarray, grid: Grid, indices: np.ndarray) -> np.ndarray:
    # Look away from the center so red last-move dots and star points cannot
    # alter the brightness test. A partial stone/overlay must not trigger a click.
    row, col = np.divmod(indices, grid.size)
    x = np.rint(grid.left + (col + 1) * grid.step).astype(int)[:, None]
    y = np.rint(grid.top + (row + 1) * grid.step).astype(int)[:, None]
    offsets = np.rint(np.array([-0.24, -0.16, 0.16, 0.24]) * grid.step).astype(int)
    ring = image[y + np.repeat(offsets, 4), x + np.tile(offsets, 4), :3]
    neutral = np.ptp(ring, axis=-1) <= 22
    votes = np.stack(
        [_wood(ring), neutral & (ring[..., 1] <= 125), neutral & (ring[..., 1] >= 153)], axis=-1
    ).sum(axis=1)
    if np.any(votes.max(axis=1) < 14):
        raise ValueError("Go board obscured or moving, color samples are inconsistent")
    groups = votes.argmax(axis=1)

    # Empty intersections need visible grid lines, not a plain area of wood.
    d = max(2, round(grid.step * 0.032))
    dx, dy = np.meshgrid(np.arange(-d, d + 1), np.arange(-d, d + 1))
    centers = image[y + dy.ravel(), x + dx.ravel(), :3]
    if np.any((groups == 0) & (centers[..., 0].min(axis=1) > 155)):
        raise ValueError(f"Expected {grid.size}×{grid.size} intersection missing")
    dot = ((centers[..., 0] > 210) & (centers[..., 1] < 146)).mean(axis=1) > 0.6
    if np.any(dot & (groups == 0)):
        raise ValueError("Unexpected red mark on empty intersection")
    return groups + 3 * dot.astype(int)


def locate(image: np.ndarray, size: int = SIZE) -> Grid:
    """Locate the complete wooden square and verify the requested line spacing."""
    if size not in _SIZES:
        raise ValueError(f"Unsupported Go board size {size}")
    if image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB window screenshot")
    h, w = image.shape[:2]
    if min(h, w) < 240:
        raise ValueError("Window too small")
    sample = np.linspace(w // 2 - min(w, h) // 5, w // 2 + min(w, h) // 5, 9, dtype=int)
    rows = np.flatnonzero(_wood(image[:, sample]).sum(axis=1) >= 6)
    if len(rows) < 20:
        raise ValueError("Go board not visible")
    top, side = int(rows[0]), int(rows[-1] - rows[0] + 1)
    if side < 230 or side < min(h, w) * 0.47:
        raise ValueError("Go board size or window layout not supported")
    cols = np.flatnonzero(_wood(image[top + round(side * 0.022)]))
    if not len(cols) or abs(int(cols[-1] - cols[0] + 1) - side) > 3:
        raise ValueError("Could not locate a square Go board")
    left = int(cols[0])
    if left <= 0 or left + side >= w or top <= 0 or top + side >= h:
        raise ValueError("Go board clipped")
    grid = Grid(left, top, side, size)
    if grid.step < 18:
        raise ValueError("Intersections too small to classify reliably")
    outer = np.arange(size)
    _groups(image, grid, np.r_[outer, outer + size * (size - 1)])
    # Every other line on a 19×19 board coincides with a 9×9 line. Check
    # the spaces *between* these points for additional lines or stones.
    if size == 9:
        halfway = np.rint((np.arange(8) + 1.5) * grid.step).astype(int)
        x, y = np.meshgrid(halfway + left, halfway + top)
        dx, dy = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
        centers = image[y[..., None] + dy.ravel(), x[..., None] + dx.ravel(), :3]
        if _wood(centers).all(axis=-1).mean() < 0.75:
            raise ValueError("Unexpected intersections between 9×9 lines")
    return grid


def _fit_head(device: str) -> dict[str, np.ndarray]:
    """Fit a ridge classifier using only 9-line training crops and text anchors."""
    image = np.asarray(Image.open(_ROOT / "tests/fixtures/more.png").convert("RGB"))
    grid = locate(image, size=9)
    samples = [
        [(0, 0), (0, 8), (4, 4), (5, 5), (5, 0), (8, 5), (0, 4), (6, 6)],
        [(1, 3), (2, 2), (3, 2), (3, 3)],
        [(2, 3), (2, 4), (2, 5), (2, 6)],
    ]
    encoder = ClipEncoder(device)
    # The nominal game window renders 13/19-line cells at roughly 32/22 px.
    # A three-pixel translation on the 60-pixel source equals about one pixel
    # on the smallest board. Keep 13- and 19-line captures out of training.
    variants = [(60, 0, 0), (32, 0, 0), (22, 0, 0)]
    variants.extend((22, dx, dy) for dx in (-3, 3) for dy in (-3, 3))
    tiles = []
    ids = []
    for width, dx, dy in variants:
        shifted = Grid(grid.left + dx, grid.top + dy, grid.side, 9)
        for label, group in enumerate(samples):
            for rc in group:
                crop = shifted.tile(image, *rc)
                tiles.append(crop.resize((width, width), Image.Resampling.BICUBIC))
                ids.append(label)
    visual = encoder.encode(tiles)
    text = encoder.text(_PROMPTS)
    x = np.vstack([visual, text]).astype(np.float64)
    target = np.eye(3)[ids + [0, 1, 2]]
    # Solve in sample space instead of forming a 512×512 feature covariance.
    kernel = x @ x.T + 0.05 * np.eye(len(x))
    head = x.T @ np.linalg.solve(kernel, target)
    return dict(head=head.astype(np.float32), text=text, labels=_LABELS)


def fit(device="mps") -> None:
    """Recreate the small classifier without modifying the CLIP backbone."""
    np.savez_compressed(_HEAD, **_fit_head(device))


class Reader:
    def __init__(self, device="mps", size: int = SIZE):
        if size not in _SIZES:
            raise ValueError(f"Unsupported Go board size {size}")
        self.size = size
        with np.load(_HEAD, allow_pickle=False) as f:
            self.head = f["head"]
            self.text = f["text"]
            self.labels = f["labels"]
        self.encoder = ClipEncoder(device)
        self.cache: OrderedDict[bytes, int] = OrderedDict()
        self._last_grid = None
        self._last_rgb = None
        self._last_labels = None

    def classify(self, tiles: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        x = self.encoder.encode(tiles)
        scores = x @ self.head + 0.2 * (x @ self.text.T)
        classes = scores.argmax(axis=1)
        margin = np.diff(np.sort(scores, axis=1)[:, -2:], axis=1).ravel()
        return self.labels[classes], margin

    def read(self, image: np.ndarray) -> np.ndarray:
        grid = locate(image, self.size)
        board_rgb = grid.crop(image)
        if grid == self._last_grid and np.array_equal(board_rgb, self._last_rgb):
            return self._last_labels.copy()
        groups = _groups(image, grid, np.arange(grid.size**2))
        # Fingerprint only the center of a cell. The rest can change under a
        # neighboring stone's drop shadow, even when this point is unchanged.
        half = max(3, round(min(grid.step * 0.35, grid.step * 0.5 - 8)))
        keys = []
        missing = {}
        for i in range(grid.size**2):
            x, y = grid.point(*divmod(i, grid.size))
            pixels = image[y - half : y + half, x - half : x + half, :3]
            key = np.ascontiguousarray(pixels).tobytes()
            keys.append(key)
            if key not in self.cache:
                missing[key] = i
        if missing:
            tiles = [grid.tile(image, *divmod(i, grid.size)) for i in missing.values()]
            predicted, margins = self.classify(tiles)
            if not np.all(np.isfinite(margins)) or margins.min() < 0.14:
                raise ValueError("Uncertain CLIP prediction")
            if np.any(predicted != _LABELS[groups[list(missing.values())] % 3]):
                raise ValueError("CLIP disagrees with brightness")
            self.cache.update(zip(missing, predicted))
        labels = np.array([self.cache[k] for k in keys], dtype=np.int8)
        if np.any(labels != _LABELS[groups % 3]):
            raise ValueError("Cached CLIP classification disagrees with brightness")
        for key in keys:
            self.cache.move_to_end(key)
        while len(self.cache) > max(512, 3 * grid.size**2):
            self.cache.popitem(last=False)
        self._last_grid = grid
        self._last_rgb = board_rgb.copy()
        self._last_labels = labels.reshape(grid.size, grid.size)
        return self._last_labels.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the Go intersection classifier")
    parser.add_argument("--fit", action="store_true", required=True)
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    fit(parser.parse_args().device)
