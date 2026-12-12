"""Checkpoint-clip scoring: the reference decoder / confusion / scores (tools/prepare_checkpoint_gt.py,
mirrored by UCheckpointVideoComponent::ScorePin in C++) and the prepared GT files.

    <py> -m unittest discover -s tools/tests -v        (numpy + Pillow; no GPU, no CoralUnreal)
"""
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import prepare_checkpoint_gt as G  # noqa: E402
import prepare_checkpoint_clips as PC  # noqa: E402

CPP = ROOT / "unreal" / "ReefWatchSim" / "Source" / "ReefWatchSim" / "CheckpointVideoComponent.cpp"


def colour(ids, table):
    pal = np.array(table, np.uint8)
    out = np.zeros(ids.shape + (3,), np.uint8)
    m = ids < len(pal)
    out[m] = pal[ids[m]]
    return out


def ref_miou(gt7, pred7, scheme):
    """Straight milestone_eval-style computation: map both through the LUT, confusion, nanmean IoU."""
    lut, n = G.SCHEMES[scheme]
    L = np.full(256, 255, np.uint8)
    L[:7] = lut
    g, p = L[gt7], L[pred7]
    keep = g != 255
    cm = np.bincount(g[keep].astype(int) * n + p[keep], minlength=n * n).reshape(n, n).astype(float)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou)), iou, float(tp.sum() / max(1, cm.sum()))


class TestReferenceScorer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.gt = rng.integers(0, 7, (48, 64)).astype(np.uint8)
        self.gt[:5] = 255                                       # outside the photo
        self.pred = self.gt.copy()
        flip = rng.random(self.gt.shape) < 0.3
        self.pred[flip] = rng.integers(0, 7, int(flip.sum()))
        self.pred[self.pred == 255] = 3

    def test_decode_native_roundtrip(self):
        ids, pal = G.decode_mask(colour(self.pred, G.NATIVE_RGB))
        self.assertEqual(pal, "native")
        np.testing.assert_array_equal(ids, self.pred)

    def test_decode_health_and_unmatched(self):
        h = np.array([[0, 1], [2, 3]], np.uint8)
        rgb = colour(h, G.HEALTH_RGB)
        rgb[1, 1] = (1, 2, 3)                                  # not a palette colour
        ids, pal = G.decode_mask(rgb)
        self.assertEqual(pal, "health")
        np.testing.assert_array_equal(ids, [[0, 1], [2, 255]])

    def test_bgra_alpha_ignored(self):
        rgba = np.concatenate([colour(self.pred, G.NATIVE_RGB), np.full(self.pred.shape + (1,), 255, np.uint8)], -1)
        np.testing.assert_array_equal(G.decode_mask(rgba)[0], self.pred)

    def test_scores_match_milestone_eval(self):
        s = G.score_mask(self.gt, colour(self.pred, G.NATIVE_RGB))
        for scheme in G.SCHEMES:
            m, iou, acc = ref_miou(self.gt, self.pred, scheme)
            self.assertAlmostEqual(s[scheme]["miou"], m, places=12)
            self.assertAlmostEqual(s[scheme]["acc"], acc, places=12)
        self.assertAlmostEqual(s["bleached_iou"], ref_miou(self.gt, self.pred, "7c")[1][0], places=12)
        self.assertEqual(s["n_pixels"], int((self.gt != 255).sum()))

    def test_hand_example(self):
        gt = np.array([[0, 0], [2, 255]], np.uint8)            # BLEACHED, BLEACHED, ALIVE, ignore
        pred = np.array([[0, 2], [2, 0]], np.uint8)
        s = G.score_mask(gt, colour(pred, G.NATIVE_RGB))
        # BLEACHED: tp 1, union 2 -> 0.5; ALIVE: tp 1, union 2 -> 0.5; other classes empty
        self.assertAlmostEqual(s["7c"]["miou"], 0.5)
        self.assertAlmostEqual(s["7c"]["acc"], 2 / 3)
        self.assertAlmostEqual(s["bleached_iou"], 0.5)
        self.assertEqual(s["n_pixels"], 3)

    def test_health_fallback(self):
        """A server that ignores WANT_NATIVE_CLASSES: only 4c_health, GT collapsed through the LUT."""
        lut = np.array(G.SCHEMES["4c_health"][0], np.uint8)
        s = G.score_mask(self.gt, colour(lut[self.pred], G.HEALTH_RGB))
        self.assertEqual(set(k for k in s if isinstance(s[k], dict)), {"4c_health"})
        m, iou, acc = ref_miou(self.gt, self.pred, "4c_health")
        self.assertAlmostEqual(s["4c_health"]["miou"], m, places=12)
        self.assertAlmostEqual(s["bleached_iou"], iou[1], places=12)
        # and it equals the 4c score of the same prediction answered in native colours
        self.assertAlmostEqual(G.score_mask(self.gt, colour(self.pred, G.NATIVE_RGB))["4c_health"]["miou"], m, places=12)

    def test_nearest_resample_of_other_size(self):
        small = self.pred[::2, ::2]
        s = G.score_mask(self.gt, colour(small, G.NATIVE_RGB))
        up = np.repeat(np.repeat(small, 2, 0), 2, 1)
        self.assertAlmostEqual(s["7c"]["miou"], ref_miou(self.gt, up, "7c")[0], places=12)

    def test_cpp_tables_match(self):
        """The C++ scorer's palettes and LUTs are the reference's."""
        src = CPP.read_text(encoding="utf-8")

        def colours(name):
            body = re.search(name + r"\[\d\] = \{(.*?)\};", src, re.S).group(1)
            return tuple(tuple(int(v, 0) for v in c) for c in re.findall(r"FColor\(([^,]+), ([^,]+), ([^)]+)\)", body))

        def lut(name):
            return tuple(int(v) for v in re.search(name + r"\[7\] = \{([^}]*)\}", src).group(1).split(","))

        self.assertEqual(colours("NativeRgb"), G.NATIVE_RGB)
        self.assertEqual(colours("HealthRgb"), G.HEALTH_RGB)
        self.assertEqual(lut("Lut6c"), G.SCHEMES["6c_lenient"][0])
        self.assertEqual(lut("Lut4c"), G.SCHEMES["4c_health"][0])

    def test_runtime_palette_matches(self):
        try:
            sys.path.insert(0, str(ROOT / "runtime"))
            from reefwatch_runtime import model as M
        except Exception as e:                                  # torch missing
            self.skipTest(f"reefwatch_runtime.model not importable: {e}")
        self.assertEqual(tuple(M.SEVEN_NAMES), G.NATIVE_NAMES)
        self.assertEqual(tuple(tuple(int(v) for v in c[:3]) for c in M.SEVEN_PALETTE_RGBA), G.NATIVE_RGB)
        self.assertEqual(tuple(M.SEVEN_TO_HEALTH["health"]), G.SCHEMES["4c_health"][0])


@unittest.skipUnless((G.GT_DIR).is_dir(), "no data/checkpoint_clips/gt (run tools/prepare_checkpoint_gt.py)")
class TestPreparedGt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((G.CLIPS / "manifest.json").read_text(encoding="utf-8"))
        cls.pins = list(G.pinned_entries(cls.manifest))

    def test_every_pinned_frame_has_gt(self):
        self.assertEqual(len(self.pins), 26)
        for c, p in self.pins:
            self.assertEqual(p.get("gt"), f"gt/{G.gt_png_name(c['name'], p['frame'])}", (c["name"], p))
            self.assertTrue((G.CLIPS / p["gt"]).is_file(), p["gt"])
        for c in self.manifest["clips"]:            # no GT for frames that are not the photo
            for p in c["pinned_photos"]:
                if p["status"] != "pinned":
                    self.assertNotIn("gt", p)

    def test_gt_png_format(self):
        for c, p in self.pins:
            im = Image.open(G.CLIPS / p["gt"])
            self.assertEqual(im.mode, "L")
            self.assertEqual(im.size, (c["w"], c["h"]), p["gt"])
            a = np.asarray(im)
            self.assertTrue(set(np.unique(a).tolist()) <= set(range(7)) | {255}, p["gt"])
            self.assertGreater(float((a != 255).mean()), 0.9, p["gt"])     # the photo covers the frame

    def test_clip_manifest_tool_keeps_gt(self):
        scores = PC.load_scores()
        for c, p in self.pins:
            again = {q["key"]: q for q in PC.pinned_photos(scores[c["name"]], c["name"])}
            self.assertEqual(again[p["key"]].get("gt"), p["gt"])

    def test_verify_reproduces_original_scores(self):
        f = G.GT_DIR / "verify.json"
        if not f.is_file():
            self.skipTest("no verify.json (tools/prepare_checkpoint_gt.py --verify)")
        v = json.loads(f.read_text(encoding="utf-8"))
        self.assertEqual(v["mismatches"], [])
        self.assertEqual(len(v["frames"]), len(self.pins))
        for r in v["frames"]:
            for s, x in r["schemes"].items():
                self.assertLessEqual(abs(x["orig_gen"] - x["repro_gen"]), 0.0015, (r["clip"], r["key"], s))


if __name__ == "__main__":
    unittest.main()
