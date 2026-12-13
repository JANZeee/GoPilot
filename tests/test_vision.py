"""Offline regression tests on window screenshots from the local Go app."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gopilot.clip import model_path
from gopilot.vision import Grid, Reader, locate


def load(name):
    with Image.open(Path(__file__).parent / f"fixtures/{name}.png") as image:
        return np.array(image.convert("RGB"))


def expected_late():
    board = np.zeros((9, 9), dtype=np.int8)
    board[0, [3, 5]] = -1
    board[1, [2, 4, 6]] = -1
    board[2, [2, 7]] = 1
    board[2, 3:7] = -1
    board[3, 2:7] = 1
    return board


class GridTest(unittest.TestCase):
    def test_board_sizes_and_clipping(self):
        for size in (9, 13, 19):
            with self.subTest(size=size):
                frame = load("empty" if size == 9 else f"empty{size}")
                grid = locate(frame, size)
                self.assertEqual(grid.side, 602 if size == 9 else 452)
                self.assertAlmostEqual(grid.step, grid.side / (size + 1))
                # A 19-line board contains the 9-line grid as a sublattice.
                for wrong in {9, 13, 19, 15} - {size}:
                    with self.assertRaises(ValueError):
                        locate(frame, wrong)
                for clipped in (
                    frame[grid.top + 10 :],
                    frame[:, grid.left + 10 :],
                    frame[: grid.top + grid.side - 10],
                    frame[:, : grid.left + grid.side - 10],
                ):
                    with self.assertRaises(ValueError):
                        locate(clipped, size)
                larger = np.asarray(
                    Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2))
                )
                self.assertAlmostEqual(locate(larger, size).step, grid.step * 2, delta=0.3)

    def test_window_geometry(self):
        frame = load("empty")
        grid = locate(frame, 9)
        self.assertAlmostEqual(grid.step, 60.2)
        self.assertEqual(grid.point(0, 0), (308, 190))
        self.assertEqual(grid.point(8, 8), (790, 672))
        self.assertEqual(grid.crop(frame).shape, (602, 602, 3))
        with self.assertRaises(IndexError):
            grid.point(0, 9)

    def test_missing_and_inconsistent_grid(self):
        frame = load("empty")
        with self.assertRaises(ValueError):
            locate(np.zeros_like(frame), 9)
        frame[183:198, 302:316] = (185, 134, 63)
        with self.assertRaises(ValueError):
            locate(frame, 9)


@unittest.skipUnless(model_path().is_file(), "CLIP weights unavailable")
class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = Reader(size=9)

    def test_held_out_clip_predictions(self):
        # Independently classify every intersection, bypassing the color cache.
        image = load("more2")
        grid = locate(image, 9)
        tiles = [grid.tile(image, *divmod(i, 9)) for i in range(81)]
        predictions, margins = self.reader.classify(tiles)
        np.testing.assert_array_equal(predictions.reshape(9, 9), expected_late())
        self.assertGreater(float(margins.min()), 0.14)

    def test_real_13_and_19_line_games(self):
        for size, black, white in ((13, (4, 3), (3, 3)), (19, (3, 3), (3, 4))):
            with self.subTest(size=size):
                reader = Reader(size=size)
                expected = np.zeros((size, size), dtype=np.int8)
                np.testing.assert_array_equal(reader.read(load(f"empty{size}")), expected)
                expected[black], expected[white] = 1, -1
                image = load(f"one{size}")
                board = reader.read(image)
                np.testing.assert_array_equal(board, expected)
                # Ensure a caller modifying its copy cannot poison the cache.
                board[:] = 0
                np.testing.assert_array_equal(reader.read(image), expected)
                with self.assertRaises(ValueError):
                    reader.read(load("empty"))

    def test_tiny_white_marker_with_rounding_offsets(self):
        image = load("one19")
        grid = locate(image, 19)
        tiles = [
            Grid(grid.left + dx, grid.top + dy, grid.side, 19).tile(image, 3, 4)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        ]
        predictions, margins = self.reader.classify(tiles)
        np.testing.assert_array_equal(predictions, np.full(9, -1))
        self.assertGreater(float(margins.min()), 0.14)

    def test_sequence_and_cache(self):
        expected = np.zeros((9, 9), dtype=np.int8)
        np.testing.assert_array_equal(self.reader.read(load("empty")), expected)
        expected[2, 2], expected[2, 3] = 1, -1
        np.testing.assert_array_equal(self.reader.read(load("one")), expected)
        image = load("more2")
        np.testing.assert_array_equal(self.reader.read(image), expected_late())
        with patch.object(self.reader.encoder, "encode", side_effect=AssertionError):
            cached = self.reader.read(image)
            self.assertEqual(cached.dtype, np.int8)
            np.testing.assert_array_equal(cached, expected_late())
            # Blocking a point must still invalidate a cached frame.
            image[430:460, 520:580] = [255, 0, 255]
            with self.assertRaises(ValueError):
                self.reader.read(image)

    def test_black_marker_variant(self):
        # Stress-test the red marker over a black stone on a real screenshot.
        image = load("one")
        grid = locate(image, 9)
        x, y = grid.point(2, 2)
        dx, dy = np.meshgrid(np.arange(-6, 7), np.arange(-6, 7))
        disk = dx**2 + dy**2 <= 36
        image[y + dy[disk], x + dx[disk]] = [238, 109, 100]
        self.assertEqual(self.reader.read(image)[2, 2], 1)

    def test_new_textures_in_existing_color_classes(self):
        # Same color counts and same marker type, but different stone locations.
        self.reader.cache.clear()
        self.reader.read(load("one"))
        first = load("black0")
        expected = np.zeros((9, 9), dtype=np.int8)
        expected[4, 4] = 1
        expected[2, 2] = -1
        with patch.object(self.reader, "classify", wraps=self.reader.classify) as classify:
            np.testing.assert_array_equal(self.reader.read(first), expected)
            self.assertEqual(classify.call_count, 1)
            self.assertLessEqual(len(classify.call_args.args[0]), 4)


if __name__ == "__main__":
    unittest.main()
