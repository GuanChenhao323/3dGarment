import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

import numpy as np

from sewable.pipeline.body import procedural_body
from sewable.pipeline.fixtures import tank_top
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import initial_placement
from sewable.pipeline.report import write_report, t5_results
from sewable.pipeline.viewer import write_html_viewer, THREE_URL
from sewable.pipeline.xpbd import XPBDConfig, simulate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ReportViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.body = procedural_body()
        cls.pattern = tank_top()
        cls.mesh = initial_placement(mesh_pattern(cls.pattern, 60.0), cls.body, cls.pattern, mode="heuristic")
        cls.sim = simulate(cls.mesh, cls.body, XPBDConfig(frame_cap=25, record_every=5, self_collision=False))

    def test_report_json(self):
        path = os.path.join(self.tmp, "r.report.json")
        check = {"levels": {"T2": "pass"}}
        rep = write_report(self.sim, check, path, pattern=self.pattern)
        with open(path) as fh:
            d = json.load(fh)
        self.assertEqual(d["format"], "sewable-pipeline-report")
        for key in ("runtime_s", "convergence", "penetration", "seam_alignment", "strain", "config", "versions", "t5"):
            self.assertIn(key, d)
        self.assertEqual(len(d["seam_alignment"]["per_stitch"]), len(self.pattern.stitches))
        self.assertEqual(d["convergence"]["frames_simulated"], 25)
        self.assertIsNone(d["convergence"]["static_frame"])           # 25 frames: still in the sewing ramp
        self.assertEqual(d["sewcheck"]["report"], check)
        self.assertEqual(d["versions"]["numpy"], np.__version__)
        self.assertEqual(rep["t5"], t5_results(self.sim))
        self.assertFalse(rep["t5"]["converged"])

    def test_viewer_html_contains_vertex_data(self):
        path = os.path.join(self.tmp, "v.html")
        out = write_html_viewer(self.sim, self.pattern, path, body=self.body, overlays={"source": self.pattern})
        with open(out["html"], encoding="utf-8") as fh:
            html = fh.read()
        self.assertIn(THREE_URL, html)
        self.assertRegex(THREE_URL, r"three\.js/r\d+/three\.min\.js$")        # exact pinned version
        m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
        data = json.loads(m.group(1))
        N = self.mesh.n_vertices
        self.assertEqual(len(data["frames"][-1]), 3 * N)
        np.testing.assert_allclose(np.asarray(data["frames"][-1]).reshape(N, 3), self.sim.final, atol=0.06)
        self.assertEqual(len(data["faces"]), 3 * self.mesh.n_faces)
        self.assertEqual([s["id"] for s in data["seams"]], list(range(len(self.pattern.stitches))))
        self.assertIn("body", data)
        self.assertTrue(os.path.getsize(out["png"]) > 1000)
        self.assertIn("data:image/png;base64,", html)


class ScriptTest(unittest.TestCase):
    def test_run_pipeline_script(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_pipeline
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "tank.pattern.json")
        tank_top().save(src)
        with contextlib.redirect_stdout(io.StringIO()):
            code = run_pipeline.main([src, "--mesh-mm", "60", "--placement", "heuristic", "--frame-cap", "15",
                                      "--out", tmp])
        self.assertEqual(code, 2)                     # not converged within 15 frames -> exit code 2
        for f in ("tank_top.report.json", "tank_top.drape.html", "tank_top.drape.panels.png", "tank_top.mesh.npz"):
            self.assertTrue(os.path.exists(os.path.join(tmp, f)), f)


if __name__ == "__main__":
    unittest.main()
