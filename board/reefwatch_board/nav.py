"""Board navigation (board/docs/NAVIGATION.md): the board decides where the AUV goes, Unreal flies it.

Two parts:

* `SurveyGrid` - the geometry, no state: the reef plot (the health-map DEM, inset) cut into equal
  patches, the patch order (a snake from the grid corner nearest the drop point) and the waypoint
  paths (lawnmower in a patch, straight transit lines). Also used by reefwatch_control's MAVLink
  mission FSM (board/docs/CONTROL.md), where the board flies the waypoints itself.
* `NavPlanner` - the CSG2 state machine on top of it: the AUV descends where it was dropped, then
  takes the next patch of the snake not yet surveyed, transits to that patch's nearest corner and
  mows it (boustrophedon legs along X), until every patch is done:

    IDLE -> DESCEND -> PICK_PATCH -> TRANSIT -> SURVEY_PATCH -> EVALUATE -> PICK_PATCH ... -> DONE

PICK_PATCH and EVALUATE are instant (no command); EVALUATE only marks the patch done for now - it
is where decision logic (re-pass on low coverage, densify on bleaching) can go later.

Wire: the receiver calls `observe()` for every CSG2 request (reader thread, cheap, under a lock);
a request with FLAG_NAV_DRIVE starts / advances the mission, its NAV_DONE bits ack the command
Unreal finished. The reply writer attaches `command_bytes()` as block 10 NAV_COMMAND to every
response to a NAV_DRIVE request. Nothing here touches the socket or the map.

Every waypoint is `altitude_cm` above `height_filled` of the DEM cell under it, with the cell index
`round((world - origin) / cell)` - the rule of data/survey/tabuhan_p1_lawnmower.json - so the AUV
terrain-follows without the pawn's trace-based altitude hold.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, dataclass

import numpy as np

from reefwatch_runtime import protocol as P

IDLE, DESCEND, TRANSIT, SURVEY_PATCH, DONE = "IDLE", "DESCEND", "TRANSIT", "SURVEY_PATCH", "DONE"


@dataclass
class NavConfig:
    patch_cm: float = 500.0           # target patch side; the plot is cut into equal patches <= this
    inset_cm: float = 60.0            # plot inset from the DEM edge (same as the built-in route)
    spacing_cm: float = 120.0         # max distance between lawnmower legs
    step_cm: float = 150.0            # waypoint step along a leg / a transit line
    altitude_cm: float = 120.0        # above the DEM surface
    survey_speed_cms: float = 50.0
    transit_speed_cms: float = 75.0   # transit and descend
    min_reef_fraction: float = 0.25   # skip a patch with less observed reef than this


class Plot:
    """The DEM grid: heights for waypoints, extent and reef cells for the patches."""

    def __init__(self, dem_path):
        d = np.load(dem_path, allow_pickle=False)
        self.h = np.asarray(d["height_filled"], np.float64)
        self.reef = np.asarray(d["count"]) > 0 if "count" in d.files else np.isfinite(self.h)
        self.origin = np.asarray(d["origin_cm"], np.float64)
        self.cell = float(d["cell_cm"])
        self.nx, self.ny = int(d["nx"]), int(d["ny"])
        self.x_max = self.origin[0] + self.nx * self.cell
        self.y_max = self.origin[1] + self.ny * self.cell
        self._ox, self._oy = float(self.origin[0]), float(self.origin[1])

    def cell_index(self, x, y):
        # plain Python floats and min/max, not numpy scalars and np.clip: np.clip on a scalar costs
        # ~0.2 ms on the KV260's A53, and the control loop calls this ~1000 times when it plans
        # the next patch (it was a 50 ms tick stall). Same rounding (half to even) as before.
        ix = min(max(int(round((float(x) - self._ox) / self.cell)), 0), self.nx - 1)
        iy = min(max(int(round((float(y) - self._oy) / self.cell)), 0), self.ny - 1)
        return ix, iy

    def height_at(self, x, y):
        ix, iy = self.cell_index(x, y)
        return float(self.h[ix, iy])

    def reef_fraction(self, x0, y0, x1, y1):
        i0, j0 = self.cell_index(x0, y0)
        i1, j1 = self.cell_index(x1, y1)
        sub = self.reef[min(i0, i1):max(i0, i1) + 1, min(j0, j1):max(j0, j1) + 1]
        return float(sub.mean()) if sub.size else 0.0


def _axis(a0, a1, step):
    """a0..a1 at a fixed step, the far end appended (as make_survey_route.py)."""
    v = np.arange(a0, a1 + 1e-6, float(step))
    if v.size == 0 or abs(v[-1] - a1) > 1e-6:
        v = np.append(v, a1)
    return v


def leg_positions(lo, hi, spacing):
    """Leg coordinates across a patch: the first and last half a spacing inside the edges, evenly
    spaced no wider than `spacing`, so neighbouring patches join at <= `spacing` too."""
    span = hi - lo
    if span <= spacing:
        return np.array([(lo + hi) / 2.0])
    n = int(math.ceil((span - spacing) / spacing - 1e-9)) + 1
    return np.linspace(lo + spacing / 2.0, hi - spacing / 2.0, n)


class Patch:
    __slots__ = ("index", "ix", "iy", "x0", "y0", "x1", "y1", "reef_fraction")

    def __init__(self, index, ix, iy, x0, y0, x1, y1, reef_fraction):
        self.index, self.ix, self.iy = index, ix, iy
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.reef_fraction = reef_fraction

    def corners(self, spacing):
        """The 4 possible lawnmower starts: (x, y_leg) with x at either X edge and y on the first or
        last leg. -> [((x, y), x_from_low, legs_from_low)]"""
        ys = leg_positions(self.y0, self.y1, spacing)
        return [((self.x0 if xl else self.x1, ys[0] if yl else ys[-1]), xl, yl)
                for yl in (True, False) for xl in (True, False)]

    def as_json(self):
        return dict(index=self.index, ix=self.ix, iy=self.iy,
                    bounds_cm=[round(self.x0, 1), round(self.y0, 1),
                               round(self.x1, 1), round(self.y1, 1)])


class SurveyGrid:
    """The plot cut into equal patches, and the paths over it (waypoints, no state). Shared by the
    two navigation modes: `NavPlanner` below (CSG2, Unreal flies the waypoints) and
    `reefwatch_control.fsm.Mission` (MAVLink, the board flies them; board/docs/CONTROL.md)."""

    def __init__(self, plot, config=None):
        self.plot = plot
        self.cfg = config or NavConfig()
        c = self.cfg
        x0, x1 = plot.origin[0] + c.inset_cm, plot.x_max - c.inset_cm
        y0, y1 = plot.origin[1] + c.inset_cm, plot.y_max - c.inset_cm
        npx = max(1, int(math.ceil((x1 - x0) / c.patch_cm - 1e-9)))
        npy = max(1, int(math.ceil((y1 - y0) / c.patch_cm - 1e-9)))
        self.grid = (npx, npy)
        self.bounds = (x0, y0, x1, y1)
        wx, wy = (x1 - x0) / npx, (y1 - y0) / npy
        self.patches, self.skipped = [], []
        for iy in range(npy):
            for ix in range(npx):
                p = Patch(iy * npx + ix, ix, iy, x0 + ix * wx, y0 + iy * wy,
                          x0 + (ix + 1) * wx, y0 + (iy + 1) * wy, 0.0)
                p.reef_fraction = plot.reef_fraction(p.x0, p.y0, p.x1, p.y1)
                (self.patches if p.reef_fraction >= c.min_reef_fraction else self.skipped).append(p)

    def wp(self, x, y):
        """One waypoint [x, y, z]: altitude_cm above the DEM surface under (x, y)."""
        return [round(float(x), 1), round(float(y), 1),
                round(self.plot.height_at(x, y) + self.cfg.altitude_cm, 1)]

    def lawnmower(self, patch, x_from_low=True, legs_from_low=True):
        c = self.cfg
        ys = leg_positions(patch.y0, patch.y1, c.spacing_cm)
        if not legs_from_low:
            ys = ys[::-1]
        xs = _axis(patch.x0, patch.x1, c.step_cm)
        if not x_from_low:
            xs = xs[::-1]
        wps = []
        for i, y in enumerate(ys):
            for x in (xs if i % 2 == 0 else xs[::-1]):
                wps.append(self.wp(x, y))
        return wps

    def line(self, a, b):
        """Transit a -> b (xy), one waypoint per step_cm, b included, a excluded."""
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(math.ceil(d / self.cfg.step_cm - 1e-9)))
        return [self.wp(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
                for k in range(1, n + 1)]

    def nearest_start(self, patch, pos):
        """-> (distance, (corner xy, x_from_low, legs_from_low)) of the patch corner nearest pos."""
        best = None
        for (xy, xl, yl) in patch.corners(self.cfg.spacing_cm):
            d = math.hypot(xy[0] - pos[0], xy[1] - pos[1])
            if best is None or d < best[0] - 1e-9:
                best = (d, (xy, xl, yl))
        return best

    def best_start(self, patch, pos, nxt=None):
        """The lawnmower start for `patch` with one patch of look-ahead: the corner that minimises
        the transit from `pos` plus the hop from where that lawnmower ends to `nxt`'s nearest
        start (so in the snake each patch finishes next to the following one). Without `nxt`: the
        corner nearest `pos`. -> (transit distance, (corner xy, x_from_low, legs_from_low))"""
        if nxt is None:
            return self.nearest_start(patch, pos)
        best = None
        for (xy, xl, yl) in patch.corners(self.cfg.spacing_cm):
            d = math.hypot(xy[0] - pos[0], xy[1] - pos[1])
            end = self.lawnmower(patch, xl, yl)[-1]
            cost = d + self.nearest_start(nxt, end)[0]
            if best is None or cost < best[0] - 1e-9:
                best = (cost, d, (xy, xl, yl))
        return best[1], best[2]

    def snake_order(self, pos):
        """All surveyable patches in a snake: start at the grid corner nearest `pos`, go along that
        row (X, the lawnmower leg direction), step to the next row, come back, ... Consecutive
        patches are always neighbours, so a patch's lawnmower ends next to the next one's start."""
        npx, npy = self.grid
        x0, y0, x1, y1 = self.bounds
        wx, wy = (x1 - x0) / npx, (y1 - y0) / npy

        def dist(ix, iy):
            return math.hypot(x0 + (ix + 0.5) * wx - pos[0], y0 + (iy + 0.5) * wy - pos[1])

        sx, sy = min([(0, 0), (npx - 1, 0), (0, npy - 1), (npx - 1, npy - 1)],
                     key=lambda c: dist(*c))
        rows = list(range(npy)) if sy == 0 else list(range(npy - 1, -1, -1))
        cols = list(range(npx)) if sx == 0 else list(range(npx - 1, -1, -1))
        by_cell = {(p.ix, p.iy): p for p in self.patches}
        order = []
        for k, iy in enumerate(rows):
            for ix in (cols if k % 2 == 0 else cols[::-1]):
                if (ix, iy) in by_cell:                 # skipped (no reef) patches drop out
                    order.append(by_cell[(ix, iy)])
        return order

    def describe(self):
        x0, y0, x1, y1 = self.bounds
        return dict(grid=list(self.grid), patches=len(self.patches), skipped=len(self.skipped),
                    bounds_cm=[round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                    patch_size_cm=[round((x1 - x0) / self.grid[0], 1),
                                   round((y1 - y0) / self.grid[1], 1)],
                    config=asdict(self.cfg))


class NavPlanner(SurveyGrid):
    """The CSG2 mission state machine (Unreal flies the waypoints, acks with NAV_DONE).
    Thread-safe: `observe` (receiver reader thread), `command_bytes` (reply writer threads),
    `status` (app status thread)."""

    def __init__(self, plot, config=None, log=print):
        super().__init__(plot, config)
        self.log = log
        self.lock = threading.Lock()
        # mission state
        self.state = IDLE
        self.mission = 0
        self.seq = 0                  # last seq issued (board lifetime, never 0 mod 256)
        self.gen = 0                  # RESET_MAP generation the current mission belongs to
        self.done = set()             # patch indices surveyed in this mission
        self.target = None            # Patch being transited to / surveyed
        self.target_start = None      # (corner xy, x_from_low, legs_from_low) of the target
        self.pos = None               # (x, y) where the last issued command ends
        self.command = None           # dict of the current command
        self._bytes = None
        self.acked = 0                # commands acked in this mission

    # ------------------------------------------------------------------ state machine
    def _next_seq(self):
        self.seq += 1
        if self.seq % 256 == 0:       # NAV_DONE 0 must always mean "none"
            self.seq += 1
        return self.seq

    def _issue(self, state, waypoints, speed, end=False):
        self.state = state
        self.command = dict(
            seq=self._next_seq(), mission=self.mission, state=state, speed_cms=float(speed),
            waypoints=waypoints,
            patch=None if self.target is None or state == DONE else self.target.as_json(),
            patches_done=len(self.done), patches_total=len(self.patches), end=bool(end))
        self._bytes = json.dumps(self.command, separators=(",", ":")).encode("utf-8")
        if waypoints:
            self.pos = (waypoints[-1][0], waypoints[-1][1])
        where = "" if self.target is None or state == DONE else \
            f" patch {self.target.index} ({self.target.ix},{self.target.iy})"
        self.log(f"[nav] mission {self.mission} seq {self.seq}: {state}{where}, "
                 f"{len(waypoints)} waypoints, {len(self.done)}/{len(self.patches)} patches done")

    def _start(self, x, y):
        self.mission += 1
        self.done = set()
        self.target = self.target_start = None
        self.acked = 0
        self.order = self.snake_order((x, y))
        self._issue(DESCEND, [self.wp(x, y)], self.cfg.transit_speed_cms)

    def _pick(self):
        """PICK_PATCH (instant): the next patch of the snake not yet surveyed -> TRANSIT (or
        straight to SURVEY_PATCH when already at its start), or DONE."""
        left = [p for p in self.order if p.index not in self.done]
        if not left:
            self.target = None
            self._issue(DONE, [], 0.0, end=True)
            return
        self.target = left[0]
        d, self.target_start = self.best_start(left[0], self.pos, left[1] if len(left) > 1 else None)
        if d < self.cfg.step_cm / 2.0:
            self._survey()
        else:
            self._issue(TRANSIT, self.line(self.pos, self.target_start[0]),
                        self.cfg.transit_speed_cms)

    def _survey(self):
        _, xl, yl = self.target_start
        self._issue(SURVEY_PATCH, self.lawnmower(self.target, xl, yl), self.cfg.survey_speed_cms)

    def _advance(self):
        """The current command was finished by Unreal."""
        self.acked += 1
        if self.state == TRANSIT:
            self._survey()
        elif self.state == SURVEY_PATCH:
            self.done.add(self.target.index)          # EVALUATE: no decision logic yet
            self._pick()
        elif self.state == DESCEND:
            self._pick()

    def observe(self, flags, cam_location_cm, reset_gen):
        """One CSG2 request: `flags`, the camera location (None when POSE_VALID is clear) and the
        receiver's RESET_MAP generation."""
        with self.lock:
            if reset_gen > self.gen:
                self.gen = reset_gen
                if self.state != IDLE:
                    self.log(f"[nav] RESET_MAP: mission {self.mission} ended in {self.state}")
                self.state, self.command, self._bytes = IDLE, None, None
            if not int(flags) & P.FLAG_NAV_DRIVE:
                return
            if self.state == IDLE:
                if cam_location_cm is not None:
                    self._start(float(cam_location_cm[0]), float(cam_location_cm[1]))
                return
            if self.state != DONE and P.nav_done(flags) == (self.command["seq"] & 0xFF):
                self._advance()

    def command_bytes(self):
        """NAV_COMMAND block body for the current command, or None before a mission starts."""
        with self.lock:
            return self._bytes

    def status(self):
        with self.lock:
            return dict(state=self.state, mission=self.mission,
                        seq=self.command["seq"] if self.command else 0,
                        patches_done=len(self.done), patches_total=len(self.patches),
                        patch=None if self.target is None else self.target.index,
                        acked=self.acked)
