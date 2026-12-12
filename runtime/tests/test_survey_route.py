"""The autopilot's survey route file (data/survey/tabuhan_p1_lawnmower.json): the shape the C++
reader (AAUVPawn::BuildSurveyRoute) needs, reproducible from the DEM by tools/make_survey_route.py,
and inside the health map's DEM at survey altitude."""
import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
SIM_ROOT = os.path.dirname(RUNTIME)
sys.path.insert(0, os.path.join(RUNTIME, "tools"))
import make_survey_route as R  # noqa: E402

ROUTE = os.path.join(SIM_ROOT, "data", "survey", "tabuhan_p1_lawnmower.json")


@unittest.skipUnless(os.path.isfile(ROUTE) and os.path.isfile(R.DEFAULT_DEM), "route or DEM missing")
class TestSurveyRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROUTE, encoding="utf-8") as fh:
            cls.route = json.load(fh)
        cls.wps = np.asarray(cls.route["waypoints"], np.float64)

    def test_format_the_cpp_reads(self):
        self.assertEqual(self.wps.ndim, 2)
        self.assertEqual(self.wps.shape[1], 3)
        self.assertGreaterEqual(len(self.wps), 2)
        self.assertTrue(np.isfinite(self.wps).all())

    def test_regenerates_identically(self):
        p = self.route
        got = R.build(R.DEFAULT_DEM, spacing_cm=p["spacing_cm"], step_cm=p["step_cm"],
                      inset_cm=p["inset_cm"], altitude_cm=p["altitude_cm"])
        np.testing.assert_array_equal(np.asarray(got["waypoints"]), self.wps)

    def test_lawnmower_geometry_over_the_dem(self):
        d = np.load(R.DEFAULT_DEM)
        ox, oy = d["origin_cm"]
        ext = float(d["cell_cm"]) * int(d["nx"])
        self.assertTrue(((self.wps[:, 0] > ox) & (self.wps[:, 0] < ox + ext)).all())
        self.assertTrue(((self.wps[:, 1] > oy) & (self.wps[:, 1] < oy + ext)).all())
        # legs along X, stepped in +Y by the recorded spacing
        ys = np.unique(self.wps[:, 1])
        self.assertTrue(np.allclose(np.diff(ys)[:-1], self.route["spacing_cm"]))
        # every waypoint is exactly altitude_cm above the DEM cell under it
        h = d["height_filled"]
        ix = np.clip(np.round((self.wps[:, 0] - ox) / d["cell_cm"]).astype(int), 0, int(d["nx"]) - 1)
        iy = np.clip(np.round((self.wps[:, 1] - oy) / d["cell_cm"]).astype(int), 0, int(d["ny"]) - 1)
        np.testing.assert_allclose(self.wps[:, 2] - h[ix, iy], self.route["altitude_cm"], atol=0.06)


if __name__ == "__main__":
    unittest.main()
