"""19x19 tests run in a fresh process to isolate the board-size constant."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def probe():
    import numpy as np
    import torch

    from gopilot.course19 import optimize
    from gopilot.exam19 import openings
    from gopilot.student19 import State, Student, encode, step

    exam, _ = openings()
    dev, _ = openings(True)
    assert len(exam) == 10 and len(dev) == 3
    h = [State()]
    for a in (288, 72, 301):
        h.append(step(h[-1], a))
    x = encode(h)
    assert x[0, 15, 15] == 1 and x[8, 3, 16] == 1 and x[8, 3, 3] == 1
    assert x[1, 15, 15] == 1 and x[9, 3, 16] == 0 and x[9, 3, 3] == 1
    assert x[17].all() and not x[16].any() and not x[3:8].any()
    net = Student()
    a, p, v = net.decide(h)
    # Reference from local leelaz 0.17: D4 Q16 R4, heatmap 0.
    assert abs((1 + v) / 2 - 0.517297) < 0.00005
    assert a == 60 and 0.443 < p[a] < 0.446
    assert p.shape == (362,) and abs(p.sum() - 1) < 1e-5 and p[[288, 72, 301]].sum() == 0
    assert all(not par.requires_grad for par in net.frozen.parameters())
    assert net.decide(h, 4)[0] in h[-1].legal()
    net.opt = torch.optim.AdamW(net.head.parameters(), lr=0.0001)

    def update(obj):
        pred, val = obj.head(*obj.features([h]))
        optimize(obj, -torch.log_softmax(pred, 1)[0, 60] + (val[0] + 1) ** 2)

    update(net)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "resume.pt"
        net.save(dest)
        restored = Student.load(dest, resume=True)
        assert net.updates == restored.updates == 1
        assert np.array_equal(net.decide(h)[1], restored.decide(h)[1])
        assert restored.rng.random() == net.rng.random()
        update(net)
        update(restored)
        assert not np.array_equal(net.decide(h)[1], p)
        for t, u in zip(net.head.parameters(), restored.head.parameters()):
            torch.testing.assert_close(t, u, atol=0, rtol=0)
    end = step(step(h[-1], 361), 361)
    assert end.passes == 2
    try:
        net.decide(h + [end])
    except ValueError:
        pass
    else:
        raise AssertionError("terminal decision accepted")


class Student19Tests(unittest.TestCase):
    @unittest.skipUnless(
        (HERE / "external/local/leela/39d46507.gz").exists(), "run bash external/fetch-19.sh"
    )
    def test_encoding_import_mask_and_resume(self):
        subprocess.run(
            [sys.executable, "-c", "from tests.test_student19 import probe; probe()"],
            cwd=HERE,
            env={**os.environ, "GOPILOT_SIZE": "19"},
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
