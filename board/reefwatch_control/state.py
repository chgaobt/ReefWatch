"""The vehicle's state and the latest-value store the control loop reads (board/docs/CONTROL.md).

Unlike the frame slot of the vision side (`reefwatch_board.slot.NewestSlot`, where each frame is
taken once), the vehicle state is READ, never taken: the loop reads the newest one every tick,
whether or not a new one arrived, and its age is the watchdog's input.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleState:
    """Where the AUV is, in Unreal world units: cm, cm/s, degrees. Yaw turns +X toward +Y (the
    same sense as MAVLink's north -> east). The vehicle's own origin, not the camera's."""
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    t_boot_ms: int = 0              # the sender's clock (MAVLink time_boot_ms), for logs
    yaw_rate: float = 0.0           # deg/s, + = turning right (ATTITUDE yawspeed)
    pitch_rate: float = 0.0         # deg/s, + = nose going up (ATTITUDE pitchspeed)

    @property
    def xy(self):
        return (self.x, self.y)

    @property
    def xyz(self):
        return (self.x, self.y, self.z)

    def finite(self):
        """False if any number is NaN or infinite (a broken sensor / packet). Such a state must never
        reach the controller: min/max clamps turn NaN into full deflection and full throttle."""
        return all(math.isfinite(v) for v in (self.x, self.y, self.z, self.vx, self.vy, self.vz,
                                                self.roll, self.pitch, self.yaw, self.yaw_rate,
                                                self.pitch_rate))

    @property
    def speed(self):
        return math.sqrt(self.vx * self.vx + self.vy * self.vy + self.vz * self.vz)


class Latest:
    """One value, always the newest. `put` from the receiving thread, `get` from the control loop.
    The lock is held for two assignments only, so neither side ever waits noticeably."""

    def __init__(self, clock=time.monotonic):
        self._lock = threading.Lock()
        self._clock = clock
        self._val = None
        self._t = None
        self.count = 0

    def put(self, val):
        with self._lock:
            self._val, self._t = val, self._clock()
            self.count += 1

    def get(self):
        """-> (value, age in seconds); (None, inf) before the first put."""
        with self._lock:
            if self._t is None:
                return None, math.inf
            return self._val, self._clock() - self._t
