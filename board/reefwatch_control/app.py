"""`python3 -m reefwatch_control`: the board's movement process (board/docs/CONTROL.md).

    vehicle --MAVLink/UDP 14550: state--> MavLink reader thread --> Latest (newest VehicleState)
                                                                         |
    control loop thread, fixed --rate (50 Hz):                           v
        commands (arm / disarm / start) -> Mission.tick(state, age) -> Guidance setpoint
        -> controller (heading/depth/speed) -> per-channel clamp -> PWM output (log | FPGA registers)
                                               -> SERVO_OUTPUT_RAW back to the vehicle

A separate process from the vision program (reefwatch_board, CSG2 on TCP 5556), so the image work
cannot delay a control tick (each process gets its own core and Python interpreter), and a crash
in one does not take down the other. Whatever ends this process writes the neutral pulses first.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time

from reefwatch_board import BOARD_DIR, SIM_ROOT
from reefwatch_board.nav import NavConfig, Plot, SurveyGrid

from . import fsm as F
from .controller import ControlConfig, Controller
from .guidance import Guidance
from .link import DEFAULT_PORT, MavLink
from .pwm import DEFAULT_BASES, PulseLimits, clamp, make_pwm, scale_motor
from .state import Latest

DEFAULT_DEM = os.path.join(SIM_ROOT, "data", "healthmap", "dem.npz")


def make_parser():
    ap = argparse.ArgumentParser(
        prog="reefwatch_control",
        description="ReefWatch movement process: MAVLink state in, mission FSM + guidance + "
                    "controller, PWM out (FPGA registers and back to the vehicle).")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="MAVLink UDP port")
    ap.add_argument("--rate", type=float, default=50.0, help="control loop rate, Hz")
    ap.add_argument("--watchdog-s", type=float, default=0.2,
                    help="no vehicle state for this long while armed -> FAILSAFE (neutral, disarmed)")
    ap.add_argument("--print-fsm", action="store_true", help="print the FSM as a Mermaid diagram and exit")
    gg = ap.add_argument_group("survey (same meaning as reefwatch_board's --nav-*)")
    gg.add_argument("--dem", default=DEFAULT_DEM)
    gg.add_argument("--nav-patch-cm", type=float, default=500.0)
    gg.add_argument("--nav-inset-cm", type=float, default=60.0)
    gg.add_argument("--nav-spacing-cm", type=float, default=120.0)
    gg.add_argument("--nav-step-cm", type=float, default=150.0)
    gg.add_argument("--nav-altitude-cm", type=float, default=120.0)
    gg.add_argument("--nav-survey-speed", type=float, default=50.0)
    gg.add_argument("--nav-transit-speed", type=float, default=75.0)
    gg.add_argument("--accept-cm", type=float, default=70.0, help="waypoint reached within this, cm")
    gg.add_argument("--lookahead-cm", type=float, default=100.0, help="line-of-sight look-ahead, cm")
    pg = ap.add_argument_group("PWM output")
    pg.add_argument("--pwm", choices=["log", "fpga"], default="log",
                    help="log = print changes (PC, or before the bitstream); fpga = /dev/mem registers")
    pg.add_argument("--pwm-bases", default=None,
                    help="fpga: AXI Timer base addresses for motor,pan,tilt (default "
                         f"{DEFAULT_BASES} = PMOD J2 pins 1, 3, 5 in the reefwatch_dpu app); "
                         "an empty entry = that channel has no timer, e.g. 0x80010000,, for the motor only")
    pg.add_argument("--pwm-clock-hz", type=float, default=199998000.0,
                    help="fpga: AXI Timer clock (device tree clock-frequency)")
    pg.add_argument("--pwm-hz", type=float, default=50.0, help="fpga: PWM frequency (servos / ESC: 50)")
    pg.add_argument("--motor-neutral-us", type=int, default=1000,
                    help="the ESC's stop pulse, sent whenever the vehicle must not move: 1000 for the "
                         "one-way ReadyToSky 30A (a valid stop pulse also lets it arm); 0 = no pulse, "
                         "which an ESC never arms on")
    pg.add_argument("--motor-start-us", type=float, default=1008.0,
                    help="the ESC's deadband edge: the motor turns above this (bench 2026-12-06: 1008)")
    pg.add_argument("--pan-neutral-us", type=int, default=1500)
    pg.add_argument("--tilt-neutral-us", type=int, default=1500)
    lim = PulseLimits()
    pg.add_argument("--motor-min-us", type=int, default=lim.motor[0], help="ESC: lowest pulse (stop)")
    pg.add_argument("--motor-max-us", type=int, default=lim.motor[1],
                    help="ESC: throttle cap (bench safety; full throttle is 2000)")
    pg.add_argument("--motor-hw-max-us", type=int, default=None,
                    help="run the REAL motor slower than the sim: the controller and Unreal keep "
                         "--motor-max-us, the FPGA's motor pulse is scaled so that cap becomes this "
                         "(e.g. 1300: 1600 -> 1300, the 1008 us start unchanged). Default: no scaling")
    pg.add_argument("--pan-min-us", type=int, default=lim.pan[0], help="pan servo (HS-422: 900..2100 = +/-60 deg)")
    pg.add_argument("--pan-max-us", type=int, default=lim.pan[1])
    pg.add_argument("--tilt-min-us", type=int, default=lim.tilt[0], help="tilt servo (HS-422: 900..2100)")
    pg.add_argument("--tilt-max-us", type=int, default=lim.tilt[1])
    og = ap.add_argument_group("output")
    og.add_argument("--out", default=None, help="log dir (default board/out/control_<date>_<time>)")
    og.add_argument("--quiet", action="store_true", help="no per-second status line")
    og.add_argument("--exit-after", type=float, default=0.0, help="stop after this many seconds")
    og.add_argument("--no-guard", action="store_true",
                    help="fpga: do not start the guard process that writes neutral if this one dies "
                         "or hangs (reefwatch_control/guard.py)")
    og.add_argument("--guard-timeout-s", type=float, default=1.0,
                    help="fpga: the guard takes over after this long without a control tick")
    return ap


class TickTimer:
    """How late each tick started, collected per status period (the Kria timing check)."""

    def __init__(self):
        self.late_ms = []
        self.ticks = 0
        self.worst_ms = 0.0

    def add(self, late_s):
        ms = late_s * 1000.0
        self.late_ms.append(ms)
        self.ticks += 1
        self.worst_ms = max(self.worst_ms, ms)

    def take(self):
        v, self.late_ms = sorted(self.late_ms), []
        if not v:
            return dict(n=0, avg_ms=0.0, p99_ms=0.0, max_ms=0.0)
        return dict(n=len(v), avg_ms=round(sum(v) / len(v), 3),
                    p99_ms=round(v[min(len(v) - 1, int(math.ceil(0.99 * len(v))) - 1)], 3),
                    max_ms=round(v[-1], 3))


class Guard:
    """The control side of the guard process (guard.py): start it, one heartbeat byte per tick,
    "q" on a clean exit."""

    def __init__(self, args, neutral, out_dir, log=print):
        cmd = [sys.executable, "-m", "reefwatch_control.guard",
               "--bases", args.pwm_bases or DEFAULT_BASES, "--clock-hz", repr(args.pwm_clock_hz),
               "--pwm-hz", repr(args.pwm_hz), "--neutral", ",".join(str(v) for v in neutral.as_tuple()),
               "--pid", str(os.getpid()), "--timeout-s", repr(args.guard_timeout_s),
               "--log", os.path.join(out_dir, "guard.log")]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, bufsize=0,
                                     cwd=BOARD_DIR, start_new_session=True)   # Ctrl-C / SIGHUP do not reach it
        self.fd = self.proc.stdin.fileno()
        os.set_blocking(self.fd, False)
        self.log = log
        log(f"[ctl] guard pid {self.proc.pid}: neutral if this process dies or stalls "
            f"{args.guard_timeout_s:g} s (log {os.path.join(out_dir, 'guard.log')})")

    def beat(self):
        """-> False if the guard is gone (the run must stop: nothing would cover a crash)."""
        try:
            os.write(self.fd, b".")
        except BlockingIOError:
            pass                                       # pipe full: the guard is behind, not gone
        except OSError:
            return False
        return True

    def quit(self):
        try:
            os.write(self.fd, b"q")
            self.proc.stdin.close()
            self.proc.wait(2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


class ControlLoop:
    def __init__(self, mission, link, latest, pwm, ctl_cfg, rate_hz=50.0, pulse_limits=None,
                 log=print, status_fh=None, quiet=False, motor_hw_max_us=None):
        self.mission = mission
        self.link = link
        self.latest = latest
        self.pwm = pwm
        self.ctl = ctl_cfg
        self.controller = Controller(ctl_cfg)
        self.period = 1.0 / float(rate_hz)
        self.limits = pulse_limits or PulseLimits()
        self.limits.check(ctl_cfg.neutral())
        self.log = log
        self.status_fh = status_fh
        self.quiet = quiet
        self.commands = queue.Queue()
        self.stop_event = threading.Event()
        self.timer = TickTimer()
        self.pulses = ctl_cfg.neutral()                # what the controller asked (and the sim gets)
        self.hw_max = motor_hw_max_us                  # --motor-hw-max-us, None = the same pulses
        self.hw_pulses = self.pulses                   # what the FPGA pins get
        self.ticks = 0
        self.guard = None                              # Guard (--pwm fpga), beaten every tick

    def step(self):
        """One control tick (also called directly by tests)."""
        m = self.mission
        while True:                                   # commands are applied on this thread only
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                break
            {"arm": m.arm, "disarm": m.disarm, "start": m.start}[cmd]()
        vs, age = self.latest.get()
        m.tick(vs, age)
        sp = m.guidance.setpoint if m.state in F.MOVING else None
        if sp is not None and m.armed:
            p = self.controller.update(vs, sp, self.period)
        else:
            self.controller.reset()                   # integrators start from zero on every leg out
            p = self.ctl.neutral()
        self.pulses = clamp(p, self.limits)
        self._write_hw()
        if self.guard is not None and not self.guard.beat():
            self.log("[ctl] the guard process is gone: stopping (a crash would leave the outputs on)")
            self.stop_event.set()
        if self.link is not None:
            self.link.send_outputs(self.pulses, sp)
        self.ticks += 1
        return self.pulses

    def _write_hw(self):
        self.hw_pulses = scale_motor(self.pulses, self.ctl.motor_start_us, self.limits.motor[1], self.hw_max)
        self.pwm.write(self.hw_pulses)

    def neutral(self):
        self.pulses = clamp(self.ctl.neutral(), self.limits)
        self._write_hw()
        if self.link is not None:
            self.link.send_outputs(self.pulses)

    def status(self):
        vs, age = self.latest.get()
        s = dict(t=round(time.time(), 3), fsm=self.mission.status(),
                 state_age_ms=None if math.isinf(age) else round(age * 1000.0, 1),
                 pulses=dict(motor=self.pulses.motor_us, pan=self.pulses.pan_us, tilt=self.pulses.tilt_us,
                             motor_hw=self.hw_pulses.motor_us),
                 tick=self.timer.take(), ticks=self.ticks)
        if vs is not None:
            s["vehicle"] = dict(x=round(vs.x, 1), y=round(vs.y, 1), z=round(vs.z, 1), yaw=round(vs.yaw, 1),
                                pitch=round(vs.pitch, 1))
        if self.controller.debug:
            s["ctl"] = {k: round(v, 1) for k, v in self.controller.debug.items()}
        if self.link is not None:
            s["link"] = dict(rx=self.link.rx_packets, states=self.link.rx_states, bad=self.link.rx_bad,
                             nonfinite=self.link.rx_nonfinite, tx=self.link.tx_packets)
        return s

    def _publish_status(self):
        s = self.status()
        f = s["fsm"]
        if self.link is not None:
            self.link.send_heartbeat(F.S[f["state"]].value, f["armed"])
            self.link.send_progress(f["patch"], f["patches_done"], f["patches_total"])
        if self.status_fh is not None:
            self.status_fh.write(json.dumps(s) + "\n")
            self.status_fh.flush()
        if not self.quiet:
            age = "-" if s["state_age_ms"] is None else f"{s['state_age_ms']:.0f} ms"
            tk, p = s["tick"], s["pulses"]
            wp = "" if f["waypoint"] is None else f" wp {f['waypoint'] + 1}/{f['waypoints']}"
            self.log(f"[ctl] {f['state']}{' armed' if f['armed'] else ''} {f['patches_done']}/"
                     f"{f['patches_total']}{wp} | state age {age} | tick late avg {tk['avg_ms']:.2f} "
                     f"p99 {tk['p99_ms']:.2f} max {tk['max_ms']:.2f} ms | pwm {p['motor']}/{p['pan']}/{p['tilt']}"
                     + ("" if p["motor_hw"] == p["motor"] else f" (motor pin {p['motor_hw']})")
                     + ("" if "e_yaw" not in s.get("ctl", {}) else
                        f" | err heading {s['ctl']['e_yaw']:+.0f} deg depth {s['ctl']['e_z']:+.0f} cm "
                        f"speed {s['ctl']['v_fwd']:.0f}/{s['ctl']['v_dem']:.0f} cm/s"))

    def run(self, exit_after=0.0):
        """Fixed-rate loop until stop_event (or exit_after s). Always ends on neutral pulses."""
        t_end = None if exit_after <= 0 else time.monotonic() + exit_after
        next_t = time.monotonic()
        next_status = next_t + 1.0
        try:
            while not self.stop_event.is_set():
                next_t += self.period
                delay = next_t - time.monotonic()
                if delay > 0 and self.stop_event.wait(delay):
                    break
                now = time.monotonic()
                self.timer.add(max(0.0, now - next_t))
                if now - next_t > self.period:          # fell behind: skip, do not burst
                    next_t = now
                self.step()
                if now >= next_status:
                    next_status += 1.0
                    self._publish_status()
                if t_end is not None and now >= t_end:
                    break
        finally:
            self.neutral()
            if self.guard is not None:
                self.guard.quit()                      # neutral is written: the guard can go
            self.log(f"[ctl] stopped after {self.ticks} ticks (worst tick {self.timer.worst_ms:.2f} ms "
                     f"late); outputs neutral")


def build(args, log):
    """-> (ControlLoop, MavLink or None); the link is created but not started."""
    grid = SurveyGrid(Plot(args.dem), NavConfig(
        patch_cm=args.nav_patch_cm, inset_cm=args.nav_inset_cm, spacing_cm=args.nav_spacing_cm,
        step_cm=args.nav_step_cm, altitude_cm=args.nav_altitude_cm,
        survey_speed_cms=args.nav_survey_speed, transit_speed_cms=args.nav_transit_speed))
    guidance = Guidance(args.accept_cm, args.lookahead_cm)
    latest = Latest()
    link_holder = {}

    def on_transition(old, event, new, mission):
        link = link_holder.get("link")
        if link is not None:
            link.send_text(f"FSM {new.name} {len(mission.done)}/{len(mission.geo.patches)}")

    mission = F.Mission(grid, guidance, args.watchdog_s, log=log, on_transition=on_transition)
    ctl = ControlConfig(args.motor_neutral_us, args.pan_neutral_us, args.tilt_neutral_us,
                        motor_start_us=args.motor_start_us, motor_max_us=args.motor_max_us)
    limits = PulseLimits((args.motor_min_us, args.motor_max_us), (args.pan_min_us, args.pan_max_us),
                         (args.tilt_min_us, args.tilt_max_us))
    limits.check(ctl.neutral())                       # before any hardware is touched
    hw = args.motor_hw_max_us
    if hw is not None and not (args.motor_start_us < hw <= args.motor_max_us):
        raise SystemExit(f"--motor-hw-max-us {hw} must be above --motor-start-us {args.motor_start_us:g} "
                         f"and at most --motor-max-us {args.motor_max_us}")
    pwm = make_pwm(args.pwm, args.pwm_bases, args.pwm_clock_hz, args.pwm_hz, log=log)
    out_dir = args.out or os.path.join(BOARD_DIR, "out", "control_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    fh = open(os.path.join(out_dir, "control.jsonl"), "a", encoding="utf-8")
    loop = ControlLoop(mission, None, latest, pwm, ctl, args.rate, limits, log=log, status_fh=fh,
                       quiet=args.quiet, motor_hw_max_us=hw)
    link = MavLink(args.host, args.port, on_state=latest.put, on_command=loop.commands.put, log=log)
    loop.link = link_holder["link"] = link
    d = grid.describe()
    log(f"[ctl] {d['grid'][0]}x{d['grid'][1]} patches ({d['skipped']} skipped), loop {args.rate:g} Hz, "
        f"watchdog {args.watchdog_s:g} s, PWM {pwm.name}, limits motor {limits.motor[0]}-{limits.motor[1]} "
        f"pan {limits.pan[0]}-{limits.pan[1]} tilt {limits.tilt[0]}-{limits.tilt[1]} us, log -> {out_dir}")
    if hw is not None:
        log(f"[ctl] REAL motor scaled: {args.motor_start_us:g}-{args.motor_max_us} us (controller, sim) -> "
            f"{args.motor_start_us:g}-{hw} us on the FPGA pin; servos unchanged")
    return loop, link


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.print_fsm:
        print(F.mermaid())
        return 0

    def log(m):
        try:
            print(m, flush=True)
        except (OSError, ValueError):
            pass                                       # the terminal is gone: keep flying to neutral

    loop, link = build(args, log)
    if args.pwm == "fpga" and not args.no_guard:
        loop.guard = Guard(args, loop.ctl.neutral(), os.path.dirname(loop.status_fh.name), log)
    link.start()
    log(f"READY: MAVLink on udp {args.host}:{link.port}; waiting for the vehicle's state, ARM and MISSION_START")

    def _signal(signum, _frame):
        log(f"\n[ctl] signal {signum} - stopping")
        loop.stop_event.set()

    # SIGHUP = the terminal / SSH session closed: stop on neutral too (the default would end the
    # process without its cleanup, leaving the last pulse on). Under nohup SIGHUP is ignored on
    # purpose (keep running): leave it so. tmux keeps the session, so no SIGHUP there either.
    for name in ("SIGINT", "SIGTERM", "SIGBREAK", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                if name == "SIGHUP" and signal.getsignal(sig) == signal.SIG_IGN:
                    continue
                signal.signal(sig, _signal)
            except (ValueError, OSError):
                pass
    try:
        loop.run(args.exit_after)
    finally:
        link.close()
        loop.pwm.close()
        if loop.status_fh is not None:
            loop.status_fh.close()
    return 0
