"""Health map: one real capture pose over the real DEM -> votes, MAP_METRICS, minimap, reset."""
import io
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reefwatch_runtime import config  # noqa: E402
from reefwatch_runtime.healthmap import MapRunner, engine as E  # noqa: E402

# SegCapture pose of frame 1534 of a recorded Unreal flight (the bundled test frame)
POSE = dict(location_cm=(442.1152, -9.9996, -535.1036), rotation_deg=(-60.0, 0.0021, 0.0))

#: every MAP_METRICS key ULiveSegComponent::ParseMapMetrics reads
CPP_KEYS = ("frame_id", "frames", "surveyed_cells", "surveyed_area_m2", "coverage_fraction",
            "bleached_fraction", "bleached_area_m2", "cells_updated", "rays_cast", "rays_hit",
            "hit_rate", "map_ms", "class_area_m2", "agent_cell", "grid")


@unittest.skipUnless(config.DEFAULT_DEM.is_file(), f"DEM missing: {config.DEFAULT_DEM}")
class TestHealthMap(unittest.TestCase):
    def setUp(self):
        gt = config.DEFAULT_GT if config.DEFAULT_GT.is_file() else None
        self.r = MapRunner(dem=str(config.DEFAULT_DEM), gt=str(gt) if gt else None)
        self.mask = np.zeros((360, 640), np.uint8)            # LIVE ...
        self.mask[:, 320:] = E.BLEACHED                       # ... and BLEACHED on the right

    def test_update_metrics_minimap_reset(self):
        r = self.r
        pr = r.update(self.mask, POSE, fov_h_deg=78.0)
        self.assertEqual(r.hm.frames, 1)
        self.assertEqual(r.last_rays_cast, 160 * 90)          # subsample 4 at 640x360
        self.assertGreater(r.last_rays_hit, 0.5 * r.last_rays_cast)   # pitch -60, 1.2 m up
        self.assertGreater(r.last_cells_updated, 100)
        self.assertTrue(set(np.unique(pr["cls"][pr["hit"]])) <= {E.LIVE, E.BLEACHED})

        for _ in range(2):                                     # every hit cell reaches min_obs=3
            r.update(self.mask, POSE, fov_h_deg=78.0)
        m = json.loads(json.dumps(r.metrics(frame_id=3)))      # what goes on the wire
        for k in CPP_KEYS:
            self.assertIn(k, m)
        self.assertEqual(m["frames"], 3)
        self.assertGreater(m["surveyed_cells"], 0)
        live, bleached, degraded, other = m["class_area_m2"]
        self.assertGreater(live, 0)
        self.assertGreater(bleached, 0)
        self.assertEqual((degraded, other), (0.0, 0.0))
        self.assertAlmostEqual(m["surveyed_area_m2"], m["surveyed_cells"] * 0.0025, places=3)
        self.assertEqual(set(m["grid"]), {"nx", "ny", "cell_cm", "origin_cm", "mean_height_cm",
                                          "reef_cells"})
        ax, ay = m["agent_cell"]
        self.assertTrue(0 <= ax < m["grid"]["nx"] and 0 <= ay < m["grid"]["ny"])
        # the runner's single-pass numbers agree with the engine's own summary
        s = r.hm.summary(**r.gate)
        for k in ("surveyed_cells", "bleached_area_m2", "coverage_fraction", "bleached_fraction"):
            self.assertEqual(m[k], s[k], k)

        from PIL import Image
        png = r.minimap_png()
        im = Image.open(io.BytesIO(png))
        self.assertEqual((im.mode, im.size), ("RGBA", (512, 512)))
        alpha = np.asarray(im)[..., 3]
        self.assertTrue(set(np.unique(alpha)) <= {0, 255})
        self.assertGreater(int((alpha == 255).sum()), 0)

        r.reset()
        self.assertEqual((r.hm.frames, int(r.hm.obs.sum()), r.metrics()["surveyed_cells"]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
