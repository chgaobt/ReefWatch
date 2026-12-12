"""Stand-in for the board's control process that plays SCRIPTED pulse widths, to check the sim's
thruster physics (-mavdrive=physics) with hand-made pulses, no controller (docs/CONTROL.md).

It answers the sim's disarm / arm / start like reefwatch_control (so -mavnav starts), then sends
SERVO_OUTPUT_RAW at 50 Hz through the phases below, records the sim's LOCAL_POSITION_NED and
ATTITUDE, checks each phase moved the AUV the expected way, and finally reports DONE (the sim ends
its survey). Run it, then the sim:

    python tools/pulse_board.py --port 14560
    UnrealEditor.exe ... -game -mavnav -mavlink=127.0.0.1:14560 -mavdrive=physics -autosurveyquit

Sign conventions under test: pan above 1500 us turns RIGHT (+yaw), tilt above 1500 nose UP.
"""
from __future__ import annotations

import argparse
import math
import socket
import sys
import time

from pymavlink.dialects.v20 import common as mav

# FSM state numbers (reefwatch_control/fsm.py S)
DISARMED, IDLE, SURVEY, DONE = 0, 1, 5, 7

PHASES = [  # name, seconds, (motor, pan, tilt) us
    ("neutral", 3.0, (0, 1500, 1500)),
    ("straight", 6.0, (1500, 1500, 1500)),
    ("turn right", 6.0, (1500, 1800, 1500)),
    ("nose up", 4.0, (1500, 1500, 1800)),
    ("motor off", 6.0, (0, 1500, 1500)),
]


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class PulseBoard:
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)
        self.rx = mav.MAVLink(None)
        self.rx.robust_parsing = True
        self.tx = mav.MAVLink(None, srcSystem=1, srcComponent=1)
        self.peer = None
        self.state = DISARMED
        self.armed = False
        self.started = False
        self.att = (0.0, 0.0, 0.0)          # roll, pitch, yaw deg
        self.samples = []                    # (t, x, y, z cm, vx, vy, vz cm/s, pitch, yaw deg)

    def send(self, msg):
        if self.peer is not None:
            self.sock.sendto(msg.pack(self.tx), self.peer)

    def set_state(self, s):
        if s != self.state:
            self.state = s
            names = {DISARMED: "DISARMED", IDLE: "IDLE", SURVEY: "SURVEY", DONE: "DONE"}
            self.send(self.tx.statustext_encode(mav.MAV_SEVERITY_INFO, f"FSM {names[s]} 0/0".encode()))
            print(f"[pulse_board] state {names[s]}")

    def heartbeat(self):
        base = mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (mav.MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0)
        self.send(self.tx.heartbeat_encode(mav.MAV_TYPE_SUBMARINE, mav.MAV_AUTOPILOT_GENERIC, base,
                                           self.state, mav.MAV_STATE_ACTIVE))

    def poll(self):
        while True:
            try:
                data, addr = self.sock.recvfrom(4096)
            except (BlockingIOError, OSError):
                return
            if self.peer != addr:
                print(f"[pulse_board] vehicle at {addr}")
                self.peer = addr
            for m in self.rx.parse_buffer(data) or []:
                t = m.get_type()
                if t == "ATTITUDE":
                    self.att = (math.degrees(m.roll), math.degrees(m.pitch), math.degrees(m.yaw))
                elif t == "LOCAL_POSITION_NED":
                    self.samples.append((time.monotonic(), m.x * 100, m.y * 100, -m.z * 100,
                                         m.vx * 100, m.vy * 100, -m.vz * 100, self.att[1], self.att[2]))
                elif t == "COMMAND_LONG":
                    self.send(self.tx.command_ack_encode(m.command, 0))
                    if m.command == mav.MAV_CMD_COMPONENT_ARM_DISARM:
                        self.armed = m.param1 >= 0.5
                        if not self.armed:
                            self.started = False
                        self.set_state(IDLE if self.armed else DISARMED)
                    elif m.command == mav.MAV_CMD_MISSION_START and self.armed and self.state == IDLE:
                        self.started = True
                        self.set_state(SURVEY)

    def at(self, t):
        """The last sample at or before monotonic time t."""
        best = None
        for s in self.samples:
            if s[0] <= t:
                best = s
        return best


def check(name, a, b):
    """Expected response of each phase, from the samples at its start (a) and end (b)."""
    dt = b[0] - a[0]
    dist = math.dist(a[1:3], b[1:3])
    speed = math.hypot(b[4], b[5])
    dyaw = wrap(b[8] - a[8])
    dz = b[3] - a[3]
    pitch = b[7]
    line = f"{name:11s} {dt:4.1f} s: moved {dist:6.1f} cm, speed {speed:5.1f} cm/s, yaw {dyaw:+6.1f} deg, " \
           f"pitch {pitch:+5.1f} deg, z {dz:+6.1f} cm"
    ok = {
        "neutral": dist < 10 and abs(dyaw) < 2,
        "straight": speed > 30 and abs(dyaw) < 3,
        "turn right": dyaw > 15,
        "nose up": pitch > 2 and dz > 0,
        "motor off": speed < 0.5 * math.hypot(a[4], a[5]) + 1,
    }[name]
    return ok, line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=14560)
    ap.add_argument("--wait", type=float, default=300.0, help="seconds to wait for the sim to start")
    args = ap.parse_args(argv)

    b = PulseBoard(args.port)
    print(f"[pulse_board] listening on UDP {args.port}; start the sim with -mavnav -mavlink=127.0.0.1:{args.port} -mavdrive=physics")
    period, next_t, next_hb = 0.02, time.monotonic(), 0.0
    t_wait_end = time.monotonic() + args.wait
    phase, phase_t0, marks = -1, 0.0, []
    while True:
        b.poll()
        now = time.monotonic()
        if now >= next_hb:
            b.heartbeat()
            next_hb = now + 1.0
        if b.state == SURVEY:
            if phase < 0 or now - phase_t0 >= PHASES[phase][1]:
                phase += 1
                phase_t0 = now
                marks.append(now)
                if phase >= len(PHASES):
                    break
                print(f"[pulse_board] phase {PHASES[phase][0]}: pulses {PHASES[phase][2]}")
            m, p, t = PHASES[phase][2]
            b.send(b.tx.servo_output_raw_encode(int(now * 1e6) & 0xFFFFFFFF, 0, m, p, t, 0, 0, 0, 0, 0))
        elif b.state == DISARMED and phase >= 0:
            print("[pulse_board] the sim disarmed mid-test")
            return 1
        elif now > t_wait_end and phase < 0:
            print("[pulse_board] the sim never started")
            return 1
        next_t += period
        time.sleep(max(0.0, next_t - time.monotonic()))

    b.send(b.tx.servo_output_raw_encode(0, 0, 0, 1500, 1500, 0, 0, 0, 0, 0))
    b.set_state(DONE)
    for _ in range(3):
        b.heartbeat()
        time.sleep(0.2)
    failed = 0
    for i, (name, _s, _p) in enumerate(PHASES):
        a, z = b.at(marks[i]), b.at(marks[i + 1])
        if a is None or z is None:
            print(f"FAIL {name}: no vehicle state")
            failed += 1
            continue
        ok, line = check(name, a, z)
        print(("PASS " if ok else "FAIL ") + line)
        failed += 0 if ok else 1
    print(f"[pulse_board] {len(b.samples)} vehicle states, {'ALL PASS' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
