"""A stand-in for Unreal on the MAVLink movement link (board/docs/CONTROL.md): sends the vehicle state
at a fixed rate, arms, starts the survey, and reports what the board's control process sends back.

    python3 tools/fake_vehicle.py --board 127.0.0.1 --fly cheat --speedup 20 --seconds 120
    python3 tools/fake_vehicle.py --board 192.168.137.156 --fly hold --seconds 60   (timing only)
    python3 tools/fake_vehicle.py --board 127.0.0.1 --fly physics --seconds 900     (the controller)

--fly hold   stays where it was dropped (the board's timing check: run it while the vision
             program is busy and read the control process's "tick late" numbers)
--fly cheat  ignores the pulses and moves itself toward the board's aim point
             (POSITION_TARGET_LOCAL_NED) at the commanded speed x --speedup: the whole mission
             runs end to end without a real controller ("cheating" the sim, as Unreal may)
--fly physics  obeys the pulses through tools/auv_plant.py (Unreal's AUV physics in Python), in
             real time: the board's controller flies it as it would fly the Unreal vehicle
"""
from __future__ import annotations

import argparse
import math
import os
import socket
import statistics
import sys
import time

BOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BOARD_DIR)

from pymavlink.dialects.v20 import common as mavlink2  # noqa: E402

STATE_NAMES = ["DISARMED", "IDLE", "DESCEND", "PICK_PATCH", "TRANSIT", "SURVEY", "EVALUATE",
               "DONE", "FAILSAFE"]


class FakeVehicle:
    def __init__(self, board, port=14550, drop=(-700.0, 800.0, -200.0), log=print):
        self.addr = (board, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.tx = mavlink2.MAVLink(None, srcSystem=2, srcComponent=1)
        self.rx = mavlink2.MAVLink(None)
        self.rx.robust_parsing = True
        self.log = log
        self.pos = list(drop)                      # Unreal cm
        self.yaw = 0.0                             # degrees
        self.pitch = -60.0                         # degrees (cheat / hold: a fixed nose-down pose)
        self.yaw_rate = 0.0                        # deg/s
        self.pitch_rate = 0.0
        self.plant = None                          # --fly physics: auv_plant.Plant
        self.vel = [0.0, 0.0, 0.0]
        self.t0 = time.monotonic()
        self.target = None                         # (x, y, z cm, speed cm/s) from the board
        self.state = None                          # the board's FSM state (HEARTBEAT custom_mode)
        self.armed = False
        self.progress = {}
        self.servo_t = []                          # arrival times of SERVO_OUTPUT_RAW
        self.last_pulses = None
        self.texts = []
        self.acks = []

    def _ms(self):
        return int((time.monotonic() - self.t0) * 1000) & 0xFFFFFFFF

    def _send(self, msg):
        self.sock.sendto(msg.pack(self.tx), self.addr)

    def send_state(self):
        x, y, z = self.pos
        vx, vy, vz = self.vel
        self._send(self.tx.attitude_encode(self._ms(), 0.0, math.radians(self.pitch), math.radians(self.yaw),
                                           0.0, math.radians(self.pitch_rate), math.radians(self.yaw_rate)))
        self._send(self.tx.local_position_ned_encode(self._ms(), x / 100, y / 100, -z / 100,
                                                     vx / 100, vy / 100, -vz / 100))

    def command(self, name):
        if name == "start":
            cmd, p1 = mavlink2.MAV_CMD_MISSION_START, 0.0
        else:
            cmd, p1 = mavlink2.MAV_CMD_COMPONENT_ARM_DISARM, 1.0 if name == "arm" else 0.0
        self._send(self.tx.command_long_encode(1, 1, cmd, 0, p1, 0, 0, 0, 0, 0, 0))

    def poll(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
            except (BlockingIOError, ConnectionResetError, OSError):
                return
            for m in self.rx.parse_buffer(data) or []:
                t = m.get_type()
                if t == "SERVO_OUTPUT_RAW":
                    self.servo_t.append(time.perf_counter())
                    self.last_pulses = (m.servo1_raw, m.servo2_raw, m.servo3_raw)
                elif t == "POSITION_TARGET_LOCAL_NED":
                    self.target = (m.x * 100, m.y * 100, -m.z * 100, math.hypot(m.vx, m.vy) * 100)
                elif t == "HEARTBEAT":
                    self.state = STATE_NAMES[m.custom_mode] if m.custom_mode < len(STATE_NAMES) else m.custom_mode
                    self.armed = bool(m.base_mode & mavlink2.MAV_MODE_FLAG_SAFETY_ARMED)
                elif t == "NAMED_VALUE_INT":
                    self.progress[m.name.rstrip("\x00") if isinstance(m.name, str) else m.name] = m.value
                elif t == "STATUSTEXT":
                    txt = m.text.rstrip("\x00") if isinstance(m.text, str) else m.text
                    self.texts.append(txt)
                    if txt.startswith("FSM "):
                        self.state = txt.split()[1]
                elif t == "COMMAND_ACK":
                    self.acks.append((m.command, m.result))

    def fly_cheat(self, dt, speedup):
        """Move toward the board's aim point at its speed (x speedup); ignore the pulses."""
        if self.target is None:
            self.vel = [0.0, 0.0, 0.0]
            return
        tx, ty, tz, v = self.target
        d = [tx - self.pos[0], ty - self.pos[1], tz - self.pos[2]]
        n = math.sqrt(sum(c * c for c in d))
        step = max(v, 50.0) * speedup * dt
        if n < 1e-6:
            self.vel = [0.0, 0.0, 0.0]
            return
        k = min(1.0, step / n)
        self.vel = [c / n * max(v, 50.0) for c in d]
        self.pos = [p + c * k for p, c in zip(self.pos, d)]
        if math.hypot(d[0], d[1]) > 1e-3:
            self.yaw = math.degrees(math.atan2(d[1], d[0]))

    def fly_physics(self, dt):
        """Obey the newest pulses through the Unreal physics (no pulses for 0.5 s = motor off)."""
        from auv_plant import Plant
        if self.plant is None:
            self.plant = Plant(pos=list(self.pos), yaw=self.yaw)
        if self.servo_t and self.servo_t[-1] != getattr(self, "_fed", None):
            self._fed = self.servo_t[-1]
            self.plant.set_pulses(*self.last_pulses)
        self.plant.step(dt)
        st = self.plant.state()
        self.pos = [st["x"], st["y"], st["z"]]
        self.vel = [st["vx"], st["vy"], st["vz"]]
        self.yaw, self.pitch = st["yaw"], st["pitch"]
        self.yaw_rate, self.pitch_rate = st["yaw_rate"], st["pitch_rate"]

    def servo_stats(self):
        dt = [(b - a) * 1000 for a, b in zip(self.servo_t, self.servo_t[1:])]
        if len(dt) < 2:
            return None
        dt.sort()
        return dict(n=len(self.servo_t), mean_ms=statistics.mean(dt), p99_ms=dt[int(0.99 * (len(dt) - 1))],
                    max_ms=dt[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="127.0.0.1", help="the control process's address")
    ap.add_argument("--port", type=int, default=14550)
    ap.add_argument("--rate", type=float, default=50.0, help="state messages per second")
    ap.add_argument("--fly", choices=["hold", "cheat", "physics"], default="cheat")
    ap.add_argument("--speedup", type=float, default=1.0, help="cheat: speed multiplier")
    ap.add_argument("--drop", default="-700,800,-200", help="start x,y,z (Unreal cm)")
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args(argv)

    v = FakeVehicle(args.board, args.port, tuple(float(c) for c in args.drop.split(",")))
    period = 1.0 / args.rate
    t_next = time.monotonic()
    t_end = t_next + args.seconds
    t_print = t_next
    last_state = None
    print(f"[fake] vehicle -> {args.board}:{args.port}, {args.rate:g} Hz, fly {args.fly}")
    while time.monotonic() < t_end:
        now = time.monotonic()
        if not v.armed and v.state in (None, "DISARMED", "FAILSAFE") and now - v.t0 > 0.3:
            v.command("arm")
        if v.state == "IDLE":
            v.command("start")
        v.poll()
        if args.fly == "cheat":
            v.fly_cheat(period, args.speedup)
        elif args.fly == "physics":
            v.fly_physics(period)
        v.send_state()
        if v.state != last_state:
            print(f"[fake] board FSM: {v.state}  ({v.progress.get('done', 0)}/{v.progress.get('total', '?')} "
                  f"patches, at {v.pos[0]:.0f},{v.pos[1]:.0f},{v.pos[2]:.0f})")
            last_state = v.state
        if now >= t_print:
            t_print += 5.0
            s = v.servo_stats()
            if args.fly == "physics":
                print(f"[fake] at {v.pos[0]:.0f},{v.pos[1]:.0f},{v.pos[2]:.0f} yaw {v.yaw:.0f} pitch {v.pitch:.0f} "
                      f"speed {math.sqrt(sum(c * c for c in v.vel)):.0f} cm/s")
            if s:
                print(f"[fake] pulses {v.last_pulses}  servo msgs {s['n']}  interval mean {s['mean_ms']:.1f} "
                      f"p99 {s['p99_ms']:.1f} max {s['max_ms']:.1f} ms")
        if v.state == "DONE" and args.fly in ("cheat", "physics"):
            print("[fake] survey DONE")
            break
        t_next += period
        time.sleep(max(0.0, t_next - time.monotonic()))
    s = v.servo_stats()
    print(f"[fake] end: board state {v.state}, progress {v.progress}, servo interval {s}")
    return 0 if args.fly == "hold" or v.state == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
