"""Board navigation (docs/NAVIGATION.md): the planner's geometry and state machine in isolation,
and a whole mission end-to-end through the real App with --reply on localhost, driven by a client
that behaves like Unreal in board-driven mode (flies each command - here: arrives at once - and
acks it in NAV_DONE). numpy only."""
import os
import socket
import sys
import tempfile
import threading
import unittest

import numpy as np

BOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_ROOT = os.path.dirname(BOARD_DIR)
sys.path.insert(0, BOARD_DIR)
sys.path.insert(0, os.path.join(BOARD_DIR, "tests"))
sys.path.insert(0, os.path.join(SIM_ROOT, "runtime"))

from reefwatch_board.app import App, make_parser  # noqa: E402
from reefwatch_board.nav import (DESCEND, DONE, IDLE, SURVEY_PATCH, TRANSIT, NavConfig,  # noqa: E402
                                 NavPlanner, Plot, leg_positions)
from reefwatch_runtime import protocol as P  # noqa: E402
from test_board import TIMEOUT, read_response  # noqa: E402

DEM = os.path.join(SIM_ROOT, "data", "healthmap", "dem.npz")
DROP = (-700.0, 800.0, -200.0)          # a camera location inside the plot


def quiet(_msg):
    pass


class TestGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plot = Plot(DEM)
        cls.nav = NavPlanner(cls.plot, log=quiet)

    def test_plot_is_cut_into_3x3_patches_that_tile_the_inset_plot(self):
        nav = self.nav
        self.assertEqual(nav.grid, (3, 3))
        self.assertEqual(len(nav.patches) + len(nav.skipped), 9)
        x0, y0, x1, y1 = nav.bounds
        self.assertEqual((x0, y0, x1, y1), (-990.0, -490.0, 490.0, 990.0))   # = the built-in route
        area = sum((p.x1 - p.x0) * (p.y1 - p.y0) for p in nav.patches + nav.skipped)
        self.assertAlmostEqual(area, (x1 - x0) * (y1 - y0), places=3)
        for p in nav.patches + nav.skipped:
            self.assertEqual(p.index, p.iy * 3 + p.ix)

    def test_leg_positions_half_spacing_inside_and_never_wider(self):
        for lo, hi in [(0.0, 493.33), (0.0, 120.0), (0.0, 1480.0), (5.0, 245.0)]:
            ys = leg_positions(lo, hi, 120.0)
            if hi - lo <= 120.0:
                self.assertEqual(len(ys), 1)
                continue
            self.assertAlmostEqual(ys[0], lo + 60.0)
            self.assertAlmostEqual(ys[-1], hi - 60.0)
            self.assertTrue(np.all(np.diff(ys) <= 120.0 + 1e-6))
        # neighbouring patches join at <= spacing too
        a, b = leg_positions(0.0, 493.33, 120.0), leg_positions(493.33, 986.66, 120.0)
        self.assertLessEqual(b[0] - a[-1], 120.0 + 1e-6)

    def test_lawnmower_stays_in_the_patch_at_dem_plus_altitude_from_any_corner(self):
        p = self.nav.patches[4]
        for xl in (True, False):
            for yl in (True, False):
                wps = np.array(self.nav.lawnmower(p, xl, yl))
                self.assertTrue(np.all((wps[:, 0] >= p.x0 - 0.1) & (wps[:, 0] <= p.x1 + 0.1)))
                self.assertTrue(np.all((wps[:, 1] >= p.y0) & (wps[:, 1] <= p.y1)))
                for x, y, z in wps:
                    self.assertAlmostEqual(z, round(self.plot.height_at(x, y) + 120.0, 1), places=1)
                # starts on the requested corner; consecutive waypoints one step (or one leg) apart
                self.assertAlmostEqual(wps[0, 0], p.x0 if xl else p.x1, places=1)
                ys = leg_positions(p.y0, p.y1, 120.0)
                self.assertAlmostEqual(wps[0, 1], ys[0] if yl else ys[-1], places=1)
                steps = np.hypot(*np.diff(wps[:, :2], axis=0).T)
                self.assertTrue(np.all(steps <= 150.0 + 0.2))

    def test_transit_line_is_evenly_stepped_and_ends_on_target(self):
        line = self.nav.line((-700.0, 800.0), (300.0, -300.0))
        pts = np.array([(-700.0, 800.0)] + [w[:2] for w in line])
        steps = np.hypot(*np.diff(pts, axis=0).T)
        self.assertTrue(np.all(steps <= 150.0 + 0.2))
        self.assertEqual(line[-1][:2], [300.0, -300.0])


class TestStateMachine(unittest.TestCase):
    def setUp(self):
        self.nav = NavPlanner(Plot(DEM), log=quiet)

    def cmd(self):
        b = self.nav.command_bytes()
        return None if b is None else __import__("json").loads(b)

    def fly(self, max_cmds=200):
        """Ack every command at once (an AUV that arrives instantly). -> list of commands."""
        cmds, done = [], 0
        flags = P.FLAG_POSE_VALID
        while len(cmds) < max_cmds:
            self.nav.observe(flags | P.nav_flags(done), DROP, 0)
            c = self.cmd()
            if not cmds or c["seq"] != cmds[-1]["seq"]:
                cmds.append(c)
            if c["end"]:
                return cmds
            done = c["seq"]
        self.fail("mission did not end")

    def test_idle_until_a_posed_nav_drive_request(self):
        self.nav.observe(P.FLAG_POSE_VALID, DROP, 0)                       # no NAV_DRIVE
        self.assertIsNone(self.nav.command_bytes())
        self.nav.observe(P.nav_flags(0), None, 0)                         # NAV_DRIVE, no pose
        self.assertEqual(self.nav.state, IDLE)
        self.nav.observe(P.FLAG_POSE_VALID | P.nav_flags(0), DROP, 0)
        c = self.cmd()
        self.assertEqual((c["state"], c["mission"], c["seq"]), (DESCEND, 1, 1))
        x, y, z = c["waypoints"][0]
        self.assertEqual((x, y), DROP[:2])
        self.assertAlmostEqual(z, self.nav.plot.height_at(*DROP[:2]) + 120.0, places=1)

    def test_whole_mission_visits_every_patch_once_then_done(self):
        cmds = self.fly()
        states = [c["state"] for c in cmds]
        self.assertEqual(states[0], DESCEND)
        self.assertEqual(states[-1], DONE)
        self.assertEqual(cmds[-1]["waypoints"], [])
        surveyed = [c["patch"]["index"] for c in cmds if c["state"] == SURVEY_PATCH]
        self.assertEqual(sorted(surveyed), sorted(p.index for p in self.nav.patches))
        self.assertEqual(cmds[-1]["patches_done"], len(self.nav.patches))
        # each survey is preceded by a transit to the same patch unless it starts where we are
        for i, c in enumerate(cmds):
            if c["state"] == TRANSIT:
                self.assertEqual(cmds[i + 1]["state"], SURVEY_PATCH)
                self.assertEqual(cmds[i + 1]["patch"]["index"], c["patch"]["index"])
                self.assertEqual(c["waypoints"][-1], cmds[i + 1]["waypoints"][0])
        # first patch picked is the one nearest the drop point (top-left of the plot here)
        first = next(c for c in cmds if c["state"] in (TRANSIT, SURVEY_PATCH))
        self.assertEqual(first["patch"]["index"], 6)          # ix 0, iy 2: x -990..-497, y 497..990
        speeds = {c["state"]: c["speed_cms"] for c in cmds}
        self.assertEqual(speeds[SURVEY_PATCH], 50.0)
        self.assertEqual(speeds[DESCEND], 75.0)

    def test_stale_or_wrong_ack_does_not_advance(self):
        self.nav.observe(P.FLAG_POSE_VALID | P.nav_flags(0), DROP, 0)
        seq = self.cmd()["seq"]
        for ack in (0, seq + 1, seq + 7):
            self.nav.observe(P.FLAG_POSE_VALID | P.nav_flags(ack), DROP, 0)
            self.assertEqual(self.cmd()["seq"], seq)
        self.nav.observe(P.FLAG_POSE_VALID | P.nav_flags(seq), DROP, 0)
        self.assertGreater(self.cmd()["seq"], seq)
        # the same ack repeated (Unreal keeps sending it) advances only once
        seq2 = self.cmd()["seq"]
        self.nav.observe(P.FLAG_POSE_VALID | P.nav_flags(seq), DROP, 0)
        self.assertEqual(self.cmd()["seq"], seq2)

    def test_done_is_sticky_and_reset_map_starts_a_new_mission(self):
        cmds = self.fly()
        last = cmds[-1]["seq"]
        self.nav.observe(P.FLAG_POSE_VALID | P.nav_flags(last), DROP, 0)
        self.assertEqual(self.cmd()["state"], DONE)
        self.nav.observe(P.FLAG_POSE_VALID | P.nav_flags(last), (100.0, 100.0, -300.0), 1)  # RESET_MAP
        c = self.cmd()
        self.assertEqual((c["state"], c["mission"]), (DESCEND, 2))
        self.assertGreater(c["seq"], last)                    # seq never restarts
        self.assertEqual(c["waypoints"][0][:2], [100.0, 100.0])

    def test_seq_skips_multiples_of_256(self):
        self.nav.seq = 254
        self.assertEqual(self.nav._next_seq(), 255)
        self.assertEqual(self.nav._next_seq(), 257)


class TestNavEndToEnd(unittest.TestCase):
    """The real App with --reply (backend none); the client flies board commands like Unreal."""

    extra_args = []

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rw_board_nav_")
        args = make_parser().parse_args(["--backend", "none", "--host", "127.0.0.1", "--port", "0",
                                         "--status-port", "0", "--out", self.tmp, "--quiet",
                                         "--map-hz", "50", "--minimap-hz", "0", "--save-every", "0",
                                         "--reply"] + self.extra_args)
        self.app = App(args, log=quiet)
        self.app.setup()
        self.t = threading.Thread(target=self.app.run, daemon=True)
        self.t.start()
        self.s = socket.create_connection(("127.0.0.1", self.app.receiver.port), timeout=TIMEOUT)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.fid = 0

    def tearDown(self):
        self.s.close()
        self.app.stop_event.set()
        self.t.join(TIMEOUT)

    def exchange(self, flags, cam, w=64, h=36):
        self.fid += 1
        payload = bytes(w * h * 3)
        self.s.sendall(P.pack_request_v2(self.fid, w, h, len(payload), flags=flags, cam=cam,
                                         rot=(-60.0, 0.0, 0.0), fov_h_deg=78.0,
                                         world_time_s=self.fid * 0.1) + payload)
        return read_response(self.s)

    def test_board_drives_a_whole_mission(self):
        cam, done, flying, cmds = DROP, 0, None, []
        first = P.FLAG_POSE_VALID | P.FLAG_RESET_MAP | P.FLAG_WANT_INFO | P.nav_flags(0)
        r = self.exchange(first, cam)
        self.assertTrue(r["server_info"]["nav"])
        for _ in range(400):
            c = r["nav_command"]                               # on EVERY NAV_DRIVE response
            if c["seq"] != flying:                             # new command: "fly" it
                flying = c["seq"]
                cmds.append(c)
                if c["end"]:
                    break
                cam = tuple(c["waypoints"][-1])                # arrived
                done = c["seq"]                                # ack from now on
            r = self.exchange(P.FLAG_POSE_VALID | P.nav_flags(done), cam)
        else:
            self.fail("mission did not end")
        self.assertEqual(cmds[0]["state"], DESCEND)
        self.assertEqual(cmds[-1]["state"], DONE)
        surveyed = {c["patch"]["index"] for c in cmds if c["state"] == SURVEY_PATCH}
        self.assertEqual(surveyed, {p.index for p in self.app.nav.patches})
        st = self.app.nav.status()
        self.assertEqual((st["state"], st["patches_done"]), (DONE, st["patches_total"]))
        # a request without NAV_DRIVE gets no command (old clients: same bytes as before)
        self.assertNotIn("nav_command", self.exchange(P.FLAG_POSE_VALID, cam))


class TestNavOff(TestNavEndToEnd):
    extra_args = ["--no-nav"]

    def test_board_drives_a_whole_mission(self):
        r = self.exchange(P.FLAG_POSE_VALID | P.FLAG_WANT_INFO | P.nav_flags(0), DROP)
        self.assertFalse(r["server_info"]["nav"])
        self.assertNotIn("nav_command", r)
        self.assertIsNone(self.app.nav)


if __name__ == "__main__":
    unittest.main()
