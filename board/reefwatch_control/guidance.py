"""Guidance: from "fly this list of waypoints" to "where to aim right now" (board/docs/CONTROL.md).

Line-of-sight (LOS) path following, the usual guidance for an underactuated vehicle (one vectored
thruster): on the current leg (previous waypoint -> current waypoint) take the point closest to the
AUV and aim at a point `lookahead_cm` further along the leg. A waypoint counts as reached inside
`accept_cm` (3D), or once the AUV has gone past the end of its leg within `pass_cm` of the
waypoint (a vehicle that cannot turn on the spot would otherwise circle a waypoint that lies inside
its turning circle); after the last one the path is done. Pure geometry: no timing, no I/O.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Setpoint:
    """What the controller should achieve this tick (Unreal world cm, degrees)."""
    heading_deg: float          # aim direction in the XY plane, yaw sense (+X toward +Y)
    z_cm: float                 # depth to hold (Unreal z, up is +)
    speed_cms: float            # cruise speed along the path
    target: tuple               # the LOS aim point (x, y, z)
    waypoint: tuple             # the waypoint being flown to (x, y, z)
    index: int                  # its index in the path
    count: int                  # path length
    cross_track_cm: float       # signed distance from the leg, + = right of the direction of travel
    #                             (Unreal is left-handed: +Y is to the right of +X)


class Guidance:
    def __init__(self, accept_cm=70.0, lookahead_cm=100.0, pass_cm=None):
        self.accept_cm = float(accept_cm)
        self.lookahead_cm = float(lookahead_cm)
        self.pass_cm = 2.0 * self.accept_cm if pass_cm is None else float(pass_cm)
        self.clear()

    def clear(self):
        self.path = []
        self.speed_cms = 0.0
        self.i = 0
        self.prev = None
        self.setpoint = None

    def set_path(self, waypoints, speed_cms):
        """Start flying `waypoints` ([[x, y, z], ...]); the first leg starts where the AUV is at
        the next update."""
        self.path = [tuple(float(v) for v in w) for w in waypoints]
        self.speed_cms = float(speed_cms)
        self.i = 0
        self.prev = None
        self.setpoint = None

    @property
    def done(self):
        return self.i >= len(self.path)

    def update(self, vs):
        """Advance past reached waypoints, then compute `setpoint` (None once the path is done)."""
        p = vs.xyz
        if self.prev is None:
            self.prev = p
        while self.i < len(self.path) and self._reached(p, self.prev, self.path[self.i]):
            self.prev = self.path[self.i]
            self.i += 1
        if self.done:
            self.setpoint = None
            return None
        a, b = self.prev, self.path[self.i]
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg = math.hypot(dx, dy)
        if seg < 1e-6:                           # vertical leg (e.g. DESCEND): aim straight at it
            t, cross = 1.0, 0.0
            tx, ty = b[0], b[1]
        else:
            ux, uy = dx / seg, dy / seg
            along = (p[0] - a[0]) * ux + (p[1] - a[1]) * uy
            cross = -(p[0] - a[0]) * uy + (p[1] - a[1]) * ux
            aim = min(seg, max(0.0, along) + self.lookahead_cm)
            tx, ty = a[0] + ux * aim, a[1] + uy * aim
            t = aim / seg
        tz = a[2] + (b[2] - a[2]) * t
        hx, hy = tx - p[0], ty - p[1]
        heading = math.degrees(math.atan2(hy, hx)) if math.hypot(hx, hy) > 1e-6 else vs.yaw
        self.setpoint = Setpoint(heading_deg=heading, z_cm=tz, speed_cms=self.speed_cms,
                                 target=(tx, ty, tz), waypoint=b, index=self.i,
                                 count=len(self.path), cross_track_cm=cross)
        return self.setpoint


    def _reached(self, p, a, b):
        d = _dist3(p, b)
        if d <= self.accept_cm:
            return True
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg = math.hypot(dx, dy)
        if seg < 1e-6 or d > self.pass_cm:      # vertical legs (DESCEND) must be hit
            return False
        return (p[0] - b[0]) * dx + (p[1] - b[1]) * dy >= 0.0    # past the end of the leg


def _dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
