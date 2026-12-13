import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gopilot.dashboard import serve
from gopilot.network import ROOT
from gopilot.release import combine_hard
from gopilot.report import export


class DashboardTests(unittest.TestCase):
    def test_saved_report_mixed_sizes(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "report.html"
            export([ROOT / "runs" / name for name in ("real-first", "real-13", "real-19")], p)
            html = p.read_text()
            data = json.loads(
                html.split('id="offline" type="application/json">')[1].split("</script>")[0]
            )
            self.assertEqual([len(g["latest"]["board"]) for g in data], [9, 13, 19])
            for g in data:
                self.assertTrue(g["results"]["1"].startswith("data:image/png;base64,"))
                self.assertEqual(g["moves"]["1"][-1]["ply"], g["games"][0]["steps"])
            self.assertIn("connect-src 'none'", html)

    def test_merged_sessions(self):
        g = combine_hard()
        self.assertEqual(len(g["results"]), 10)
        for i, game in enumerate(g["games"], start=1):
            self.assertEqual(game["episode"], i)
            self.assertTrue(all(row["episode"] == i for row in g["moves"][i]))

    def test_loopback_controls(self):
        with tempfile.TemporaryDirectory() as td:
            s = serve(Path(td), 0)
            try:
                base = "http://127.0.0.1:" + str(s.server_port)

                def act(action, origin=base):
                    with urlopen(
                        Request(base + "/api/" + action, headers={"Origin": origin}, data=b""), timeout=5
                    ) as r:
                        self.assertEqual(r.status, 204)

                def fetch():
                    with urlopen(base + "/api/state", timeout=5) as r:
                        return json.load(r)

                self.assertFalse(fetch()["paused"])
                with self.assertRaises(HTTPError) as denial:
                    act("pause", "https://example.com")
                self.assertEqual(denial.exception.code, 403)
                act("pause")
                self.assertTrue(fetch()["paused"])
                act("resume")
                self.assertFalse(fetch()["paused"])
                act("stop")
                self.assertTrue(fetch()["stop"])
            finally:
                s.shutdown()
                s.server_close()
