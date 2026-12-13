"""The MAVLink control process (docs/CONTROL.md): the mission FSM and guidance in isolation, the
control loop's outputs, and a whole survey end to end over UDP with tools/fake_vehicle.py flying
the board's aim point. numpy + pymavlink (the network tests are skipped without pymavlink)."""
import math
import os
import sys
import tempfile
import threading
import time
import unittest

BOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_ROOT = os.path.dirname(BOARD_DIR)
sys.path.insert(0, BOARD_DIR)
sys.path.insert(0, os.path.join(BOARD_DIR, "tools"))
sys.path.insert(0, os.path.join(SIM_ROOT, "runtime"))

from reefwatch_board.nav import NavConfig, Plot, SurveyGrid  # noqa: E402
from reefwatch_control import fsm as F  # noqa: E402
from reefwatch_control.app import ControlLoop, build, make_parser  # noqa: E402
from reefwatch_control.controller import ControlConfig, Controller, Pulses  # noqa: E402
from reefwatch_control.guidance import Guidance  # noqa: E402
from reefwatch_control.pwm import LogPwm, PulseLimits, clamp  # noqa: E402
from reefwatch_control.state import Latest, VehicleState  # noqa: E402

try:
    import pymavlink  # noqa: F401
    HAVE_MAV = True
except ImportError:
    HAVE_MAV = False

DEM = os.path.join(SIM_ROOT, "data", "healthmap", "dem.npz")
DROP = (-700.0, 800.0, -200.0)
S = F.S


def quiet(_msg):
    pass


class Sim:
    """Mission + Guidance with a vehicle that jumps onto the next waypoint every tick."""

    def __init__(self, drop=DROP, grid=None):
        self.grid = grid or SurveyGrid(Plot(DEM))
        self.g = Guidance()
        self.log = []
        self.m = F.Mission(self.grid, self.g, log=quiet,
                           on_transition=lambda o, e, n, m: self.log.append((o, e, n, m.target)))
        self.vs = VehicleState(*drop)

    def tick(self, age=0.0, move=True):
        self.m.tick(self.vs, age)
        if move and self.m.state in F.MOVING and not self.g.done:
            x, y, z = self.g.path[self.g.i]
            self.vs = VehicleState(x, y, z)

    def run_until(self, state, max_ticks=5000):
        for _ in range(max_ticks):
            if self.m.state is state:
                return
            self.tick()
        raise AssertionError(f"never reached {state}, stuck in {self.m.state}")


class TestSurveyGrid(unittest.TestCase):
    def test_snake_order_visits_neighbours_from_every_corner(self):
        grid = SurveyGrid(Plot(DEM))
        x0, y0, x1, y1 = grid.bounds
        for pos in [(x0, y0), (x1, y0), (x0, y1), (x1, y1), (0.0, 0.0)]:
            order = grid.snake_order(pos)
            self.assertEqual(sorted(p.index for p in order), sorted(p.index for p in grid.patches))
            for a, b in zip(order, order[1:]):
                self.assertEqual(abs(a.ix - b.ix) + abs(a.iy - b.iy), 1)   # always a neighbour
        self.assertEqual([p.index for p in grid.snake_order(DROP[:2])], [6, 7, 8, 5, 4, 3, 0, 1, 2])


class TestMissionFsm(unittest.TestCase):
    def test_every_state_is_reachable_and_every_target_exists(self):
        seen, todo = {S.DISARMED}, [S.DISARMED]
        while todo:
            s = todo.pop()
            for (a, _e), b in F.TRANSITIONS.items():
                if a is s and b not in seen:
                    seen.add(b)
                    todo.append(b)
        self.assertEqual(seen, set(S))
        self.assertIn("stateDiagram-v2", F.mermaid())

    def test_needs_arm_and_fresh_state_and_start_counts_only_when_armed(self):
        sim = Sim()
        sim.m.start()
        sim.tick()
        self.assertIs(sim.m.state, S.DISARMED)
        sim.m.arm()
        sim.m.tick(None, math.inf)                    # armed but no vehicle state yet
        self.assertIs(sim.m.state, S.DISARMED)
        sim.tick()
        self.assertIs(sim.m.state, S.IDLE)            # the start before arming was dropped
        sim.m.start()
        sim.tick()
        self.assertIs(sim.m.state, S.DESCEND)
        self.assertEqual(sim.m.mission, 1)

    def test_whole_survey_in_snake_order_then_done(self):
        sim = Sim()
        sim.m.arm(); sim.tick(); sim.m.start()
        sim.run_until(S.DONE)
        surveyed = [t.index for (_o, _e, n, t) in sim.log if n is S.SURVEY]
        self.assertEqual(surveyed, [6, 7, 8, 5, 4, 3, 0, 1, 2])
        self.assertEqual(sim.m.done, {p.index for p in sim.grid.patches})
        # along a row the next patch starts where the last ended: no transit between them
        events = [(o, e) for (o, e, n, t) in sim.log if o is S.PICK_PATCH]
        self.assertEqual(sum(1 for _o, e in events if e == "at_patch"), 6)
        self.assertFalse(sim.m.active)

    def test_repeated_start_does_not_restart_a_finished_survey(self):
        sim = Sim()
        sim.m.arm(); sim.tick()
        for _ in range(5000):
            sim.m.start()                              # the vehicle keeps sending MISSION_START
            sim.tick()
            if sim.m.state is S.DONE:
                break
        sim.tick(); sim.tick()
        self.assertIs(sim.m.state, S.DONE)
        self.assertEqual(sim.m.mission, 1)

    def test_watchdog_failsafe_then_rearm_resumes_the_unfinished_survey(self):
        sim = Sim()
        sim.m.arm(); sim.tick(); sim.m.start()
        sim.run_until(S.SURVEY)
        for _ in range(60):                            # finish the first patch, into the second
            sim.tick()
        done_before = set(sim.m.done)
        sim.m.tick(sim.vs, 0.5)                        # state 0.5 s old
        self.assertIs(sim.m.state, S.FAILSAFE)
        self.assertFalse(sim.m.armed)
        sim.m.start(); sim.tick()                      # no restart without re-arming
        self.assertIs(sim.m.state, S.FAILSAFE)
        sim.m.arm(); sim.tick()
        self.assertIs(sim.m.state, S.IDLE)
        sim.m.start(); sim.tick()
        self.assertEqual(sim.m.mission, 1)             # resumed, not a new mission
        self.assertEqual(sim.m.done, done_before)
        sim.run_until(S.DONE)
        self.assertEqual(sim.m.done, {p.index for p in sim.grid.patches})

    def test_start_after_done_is_a_new_mission_and_disarm_stops_anywhere(self):
        sim = Sim()
        sim.m.arm(); sim.tick(); sim.m.start()
        sim.run_until(S.DONE)
        sim.m.start(); sim.tick()
        self.assertEqual((sim.m.state, sim.m.mission, sim.m.done), (S.DESCEND, 2, set()))
        sim.run_until(S.SURVEY)
        sim.m.disarm()                                 # the operator's stop ends the mission ...
        self.assertIs(sim.m.state, S.DISARMED)
        sim.m.arm(); sim.tick(); sim.m.start(); sim.tick()
        self.assertEqual((sim.m.mission, sim.m.done), (3, set()))   # ... so this is a new one


class TestGuidance(unittest.TestCase):
    def test_line_of_sight_aims_ahead_on_the_leg_and_finishes(self):
        g = Guidance(accept_cm=70.0, lookahead_cm=100.0)
        g.set_path([[1000.0, 0.0, 0.0], [1000.0, 1000.0, 0.0]], 50.0)
        sp = g.update(VehicleState(0.0, 0.0, 0.0))      # the first leg starts where the AUV is
        self.assertAlmostEqual(sp.cross_track_cm, 0.0)
        sp = g.update(VehicleState(300.0, 50.0, 0.0))   # 50 cm to the +Y (right) side of it
        self.assertAlmostEqual(sp.cross_track_cm, 50.0)
        self.assertAlmostEqual(sp.target[0], 400.0)     # projection 300 + look-ahead 100
        self.assertLess(sp.heading_deg, 0.0)            # steering back toward -Y
        g.update(VehicleState(990.0, 0.0, 0.0))
        self.assertEqual(g.i, 1)
        self.assertFalse(g.done)
        self.assertIsNone(g.update(VehicleState(1000.0, 980.0, 0.0)))
        self.assertTrue(g.done)

    def test_a_waypoint_counts_once_passed_close_by_but_a_vertical_leg_must_be_hit(self):
        g = Guidance(accept_cm=70.0, lookahead_cm=100.0)          # pass_cm = 140
        g.set_path([[500.0, 0.0, 0.0], [500.0, 500.0, 0.0]], 50.0)
        g.update(VehicleState(0.0, 0.0, 0.0))
        g.update(VehicleState(480.0, 100.0, 0.0))                 # 102 cm away, not past the end
        self.assertEqual(g.i, 0)
        g.update(VehicleState(520.0, 300.0, 0.0))                 # past it, but 300 cm off
        self.assertEqual(g.i, 0)
        g.update(VehicleState(520.0, 100.0, 0.0))                 # past it within 140 cm
        self.assertEqual(g.i, 1)
        g.set_path([[0.0, 0.0, -300.0]], 50.0)                    # DESCEND: straight down
        g.update(VehicleState(0.0, 0.0, 0.0))
        g.update(VehicleState(0.0, 100.0, -300.0))                # 100 cm off: not accepted
        self.assertEqual(g.i, 0)


def _sp(heading=0.0, z=0.0, speed=50.0):
    from reefwatch_control.guidance import Setpoint
    return Setpoint(heading_deg=heading, z_cm=z, speed_cms=speed, target=(0, 0, z), waypoint=(0, 0, z),
                    index=0, count=1, cross_track_cm=0.0)


class TestController(unittest.TestCase):
    def test_esc_curve_matches_the_bench_and_round_trips(self):
        c = ControlConfig()
        self.assertEqual(c.us_to_thrust(1008), 0.0)              # the measured deadband edge
        self.assertEqual(c.thrust_to_us(0.0), 1000)              # no thrust = the stop pulse
        for us in (1100, 1300, 1600, 2000):
            self.assertAlmostEqual(c.thrust_to_us(c.us_to_thrust(us)), us, places=6)

    def test_signs_turn_right_climb_and_push(self):
        c = ControlConfig()
        still = VehicleState(0.0, 0.0, 0.0)
        p = Controller(c).update(still, _sp(heading=40.0), 0.02)
        self.assertGreater(p.pan_us, 1500)                        # target to the right: pan up
        self.assertGreater(p.motor_us, c.motor_start_us)
        self.assertLess(Controller(c).update(still, _sp(heading=-40.0), 0.02).pan_us, 1500)
        self.assertGreater(Controller(c).update(still, _sp(z=100.0), 0.02).tilt_us, 1500)   # nose up
        self.assertLess(Controller(c).update(still, _sp(z=-100.0), 0.02).tilt_us, 1500)
        c.pan_sign = c.tilt_sign = -1                             # a servo mounted the other way
        p = Controller(c).update(still, _sp(heading=40.0, z=100.0), 0.02)
        self.assertLess(p.pan_us, 1500)
        self.assertLess(p.tilt_us, 1500)

    def test_motor_stays_between_the_steering_floor_and_the_cap(self):
        c = ControlConfig()
        ctl = Controller(c)
        for _ in range(500):                                      # way too slow: winds up to the cap
            p = ctl.update(VehicleState(0.0, 0.0, 0.0), _sp(speed=500.0), 0.02)
        self.assertLessEqual(p.motor_us, c.motor_max_us)
        self.assertGreaterEqual(p.motor_us, c.motor_max_us - 1)
        self.assertLess(ctl.speed_i, 20.0)                        # anti-windup held it
        fast = VehicleState(0.0, 0.0, 0.0, vx=200.0)
        for _ in range(500):                                      # way too fast: steering floor only
            p = ctl.update(fast, _sp(speed=10.0), 0.02)
        self.assertEqual(p.motor_us, round(c.thrust_to_us(c.min_thrust_n)))

    def test_closed_loop_on_the_sim_physics_flies_the_whole_survey(self):
        """Mission + guidance + controller + tools/auv_plant.py (the Unreal physics) at 50 Hz."""
        from auv_plant import Plant
        grid = SurveyGrid(Plot(DEM))
        g = Guidance()
        m = F.Mission(grid, g, log=quiet)
        ctl = Controller(ControlConfig())
        lim = PulseLimits()
        plant = Plant(pos=list(DROP))
        m.arm()
        dt, depth_err, wp, since = 0.02, [], None, 0.0
        for k in range(int(1200 / dt)):
            vs = VehicleState(**plant.state())
            if k == 2:
                m.start()
            m.tick(vs, 0.0)
            sp = g.setpoint if m.state in F.MOVING else None
            if sp is None:
                ctl.reset()
                p = ctl.cfg.neutral()
            else:
                p = ctl.update(vs, sp, dt)
                self.assertEqual(clamp(p, lim), p)                # never asks past a limit
                since = 0.0 if (m.state, sp.index) != wp else since + dt
                wp = (m.state, sp.index)
                if m.state is S.SURVEY and since > 5.0:
                    depth_err.append(abs(sp.z_cm - vs.z))
            plant.set_pulses(*p.as_tuple())
            plant.step(dt)
            if m.state is S.DONE:
                break
        self.assertIs(m.state, S.DONE)
        self.assertEqual(len(m.done), len(grid.patches))
        self.assertLess(k * dt, 900.0)                            # ~600 s at the tuned gains
        self.assertLess(max(depth_err), 25.0)                     # settled depth hold, cm


class TestBadNumbersAndTheGuard(unittest.TestCase):
    """Safety: a NaN in the vehicle state must not become full throttle; a control process that
    dies or hangs must not leave the last pulse on."""

    def test_nan_state_gives_neutral_not_full_throttle(self):
        nan = float("nan")
        c = ControlConfig()
        for bad in (dict(yaw=nan), dict(vx=nan), dict(pitch_rate=float("inf"))):
            vs = VehicleState(0.0, 0.0, 0.0, **bad)
            self.assertFalse(vs.finite())
            self.assertEqual(Controller(c).update(vs, _sp(), 0.02), c.neutral())
        self.assertEqual(Controller(c).update(VehicleState(0.0, 0.0, 0.0), _sp(z=nan), 0.02), c.neutral())
        self.assertTrue(VehicleState(0.0, 0.0, 0.0).finite())

    @unittest.skipUnless(HAVE_MAV, "pymavlink not installed")
    def test_the_link_drops_nan_states_so_the_watchdog_sees_them_as_missing(self):
        import socket
        from reefwatch_control.link import MavLink
        from pymavlink.dialects.v20 import common as mav
        got = []
        link = MavLink("127.0.0.1", 0, on_state=got.append, log=quiet).start()
        tx = mav.MAVLink(None, srcSystem=2, srcComponent=1)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            nan = float("nan")
            for x, yaw in ((1.0, 0.0), (nan, 0.0), (2.0, nan), (3.0, 0.0)):
                s.sendto(tx.attitude_encode(0, 0, 0, yaw, 0, 0, 0).pack(tx), ("127.0.0.1", link.port))
                s.sendto(tx.local_position_ned_encode(0, x, 0, 0, 0, 0, 0).pack(tx), ("127.0.0.1", link.port))
                time.sleep(0.1)
            time.sleep(0.2)
            self.assertEqual([round(v.x) for v in got], [100, 300])
            self.assertEqual(link.rx_nonfinite, 2)
        finally:
            s.close()
            link.close()

    def _timers(self):
        from reefwatch_control.pwm import _AxiTimerPwm, TCSR0, TLR1
        regs = [bytearray(0x20) for _ in range(3)]
        for r in regs:
            r[TCSR0] = 0x16                                       # "running": the guard must not reset it
        timers = [_AxiTimerPwm(0, 199998000.0, 50.0, mm=r, reset=False) for r in regs]
        self.assertEqual(regs[0][TCSR0], 0x16)

        def state():
            import struct
            return [(struct.unpack_from("<I", r, TCSR0)[0], struct.unpack_from("<I", r, TLR1)[0]) for r in regs]
        return timers, state

    def _guard(self, script, timeout_s=0.3):
        from reefwatch_control.guard import watch
        timers, state = self._timers()
        r, w = os.pipe()
        killed = []
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("why", watch(
            r, timers, (1000, 1500, 1500), timeout_s, kill=lambda: killed.append(1), log=quiet)))
        th.start()
        script(w)
        th.join(5.0)
        self.assertFalse(th.is_alive())
        return out["why"], killed, state()

    def test_guard_writes_neutral_when_the_control_process_dies(self):
        def died(w):
            for _ in range(5):
                os.write(w, b"."); time.sleep(0.02)
            os.close(w)                                           # kill -9: the pipe just closes
        why, killed, regs = self._guard(died)
        self.assertEqual(why, "died")
        self.assertEqual(killed, [])
        self.assertEqual(regs[0], (0x616, 199998 - 2))            # motor 1000 us, timer started
        self.assertEqual(regs[1], (0x616, 299997 - 2))            # 1500 us

    def test_guard_kills_a_hung_control_process_and_writes_neutral(self):
        def hung(w):
            os.write(w, b"."); time.sleep(0.6)                    # beats stop, pipe stays open
        why, killed, regs = self._guard(hung)
        self.assertEqual(why, "hung")
        self.assertEqual(killed, [1])
        self.assertEqual(regs[0], (0x616, 199998 - 2))

    def test_guard_leaves_the_outputs_alone_after_a_clean_exit(self):
        def clean(w):
            os.write(w, b"...q"); os.close(w)
        why, killed, regs = self._guard(clean)
        self.assertEqual(why, "quit")
        self.assertEqual(regs[0], (0x16, 0))                      # untouched

    def test_no_heartbeat_timeout_before_the_first_tick(self):
        def slow_start(w):
            time.sleep(0.5); os.write(w, b"q")                    # startup longer than the timeout
        why, killed, _ = self._guard(slow_start)
        self.assertEqual((why, killed), ("quit", []))


class TestSlowerRealMotor(unittest.TestCase):
    """--motor-hw-max-us: the real propeller runs slower than the sim, which keeps its pulses."""

    def test_mapping_keeps_stop_and_start_and_scales_the_cap(self):
        from reefwatch_control.pwm import scale_motor
        f = lambda us: scale_motor(Pulses(us, 1700, 1300), 1008.0, 1600, 1300).as_tuple()
        self.assertEqual(f(1600), (1300, 1700, 1300))            # the cap -> 1300, servos untouched
        self.assertEqual(f(1304), (1154, 1700, 1300))            # halfway -> halfway
        self.assertEqual(f(1000), (1000, 1700, 1300))            # stop stays stop
        self.assertEqual(f(0), (0, 1700, 1300))                  # no pulse stays no pulse
        self.assertEqual(f(1008), (1008, 1700, 1300))            # the start point stays
        self.assertEqual(scale_motor(Pulses(1600, 1500, 1500), 1008.0, 1600, None), Pulses(1600, 1500, 1500))

    def test_the_fpga_gets_the_scaled_motor_and_the_sim_the_controller_pulses(self):
        class RecPwm(LogPwm):
            def write(self, p):
                self.got = p

        class RecLink:
            def send_outputs(self, p, sp=None):
                self.got = p

        sim = Sim()
        latest = Latest()
        pwm, link = RecPwm(log=quiet), RecLink()
        loop = ControlLoop(sim.m, link, latest, pwm, ControlConfig(), motor_hw_max_us=1300)
        latest.put(sim.vs)
        loop.commands.put("arm"); loop.step()
        loop.commands.put("start"); loop.step()
        for _ in range(30):
            loop.step()
        self.assertGreater(link.got.motor_us, 1300)              # the sim: up to the 1600 cap
        self.assertLessEqual(pwm.got.motor_us, 1300)             # the pin: never over 1300
        self.assertEqual(pwm.got.motor_us, round(1008 + (link.got.motor_us - 1008) * 292 / 592))
        self.assertEqual(pwm.got.as_tuple()[1:], link.got.as_tuple()[1:])
        loop.neutral()
        self.assertEqual((pwm.got.motor_us, link.got.motor_us), (1000, 1000))

    def test_a_bad_value_is_refused_before_any_hardware(self):
        for bad in ("1000", "1700"):
            args = make_parser().parse_args(["--motor-hw-max-us", bad, "--out", tempfile.mkdtemp(prefix="rw_ctl_")])
            with self.assertRaises(SystemExit):
                build(args, quiet)


class TestControlLoop(unittest.TestCase):
    def test_neutral_unless_armed_and_moving_and_pulses_are_clamped(self):
        sim = Sim()
        latest = Latest()
        ctl = ControlConfig(motor_neutral_us=0, pan_neutral_us=1500, tilt_neutral_us=1500)
        loop = ControlLoop(sim.m, None, latest, LogPwm(log=quiet), ctl)
        self.assertEqual(loop.step(), Pulses(0, 1500, 1500))      # no state yet
        latest.put(sim.vs)
        loop.commands.put("arm"); loop.step()
        loop.commands.put("start"); loop.step()
        self.assertIs(sim.m.state, S.DESCEND)
        self.assertEqual(loop.pulses, Pulses(0, 1500, 1500))      # the setpoint comes next tick
        p = loop.step()
        self.assertGreater(p.motor_us, ctl.motor_start_us)        # the controller drives
        self.assertLessEqual(p.motor_us, PulseLimits().motor[1])
        loop.commands.put("disarm"); p = loop.step()
        self.assertEqual(p, Pulses(0, 1500, 1500))
        self.assertEqual(loop.controller.speed_i, 0.0)            # reset when not moving
        self.assertEqual(clamp(Pulses(0, 2600, 400)), Pulses(0, 2100, 900))

    def test_each_channel_is_clamped_to_its_own_range(self):
        lim = PulseLimits(motor=(1000, 1600), pan=(900, 2100), tilt=(1100, 1900))
        self.assertEqual(clamp(Pulses(2000, 2600, 400), lim), Pulses(1600, 2100, 1100))  # motor capped
        self.assertEqual(clamp(Pulses(500, 800, 2500), lim), Pulses(1000, 900, 1900))
        self.assertEqual(clamp(Pulses(1300, 1500, 1500), lim), Pulses(1300, 1500, 1500))
        self.assertEqual(clamp(Pulses(0, 0, 0), lim), Pulses(0, 0, 0))                   # no pulse stays

    @unittest.skipUnless(HAVE_MAV, "pymavlink not installed (build() opens the MAVLink link)")
    def test_motor_cap_and_neutral_checks_from_the_command_line(self):
        args = make_parser().parse_args(["--out", tempfile.mkdtemp(prefix="rw_ctl_"), "--quiet"])
        self.assertEqual((args.motor_neutral_us, args.motor_min_us, args.motor_max_us), (1000, 1000, 1600))
        self.assertEqual((args.pan_min_us, args.pan_max_us, args.tilt_min_us, args.tilt_max_us),
                         (900, 2100, 900, 2100))
        loop, link = build(args, quiet)
        try:
            self.assertEqual(loop.pulses, Pulses(1000, 1500, 1500))        # ESC stop pulse from the start
            self.assertEqual(clamp(Pulses(1900, 1500, 1500), loop.limits).motor_us, 1600)
        finally:
            link.close()
            loop.status_fh.close()
        bad = make_parser().parse_args(["--out", tempfile.mkdtemp(prefix="rw_ctl_"), "--motor-neutral-us", "900"])
        with self.assertRaises(ValueError):                                # neutral outside its range
            build(bad, quiet)

    def test_axi_timer_register_sequence_matches_pwmctl(self):
        """pwm_bench/pwmctl.py's writes, checked on a scope: 20 ms period, 1.5 ms high."""
        import struct
        from reefwatch_control.pwm import (_AxiTimerPwm, parse_bases, TCSR0, TCSR1, TLR0, TLR1)
        writes = []

        class Rec(_AxiTimerPwm):
            def _w(self, off, val):
                writes.append((off, val))
                super()._w(off, val)
        regs = bytearray(0x20)

        def r(off):
            return struct.unpack_from("<I", regs, off)[0]
        t = Rec(0x80010000, 199998000, 50.0, mm=regs)
        self.assertEqual(writes, [(TCSR0, 0), (TCSR1, 0)])                 # starts stopped
        writes.clear()
        t.set(1500)
        self.assertEqual(writes, [(TLR0, 3999958), (TLR1, 299995), (TCSR0, 0x12), (TCSR1, 0x12),
                                  (TCSR0, 0x216), (TCSR1, 0x216), (TCSR0, 0x616)])
        writes.clear()
        t.set(1600)                                                        # running: load registers only
        self.assertEqual(writes, [(TLR0, 3999958), (TLR1, 319995)])
        writes.clear()
        t.set(0)                                                           # no pulse: stopped
        self.assertEqual(writes, [(TCSR0, 0), (TCSR1, 0)])
        self.assertEqual((r(TCSR0), r(TCSR1)), (0, 0))
        writes.clear()
        t.set(1500)                                                        # restarts with the full sequence
        self.assertEqual(writes[-1], (TCSR0, 0x616))
        self.assertEqual(parse_bases("0x80010000,,"), [0x80010000, None, None])

    def test_fpga_pwm_refuses_without_the_pl_app_and_never_opens_dev_mem(self):
        from unittest import mock
        from reefwatch_control import pwm as P
        empty = tempfile.mkdtemp(prefix="rw_dt_")
        with mock.patch.object(P.os, "open", side_effect=AssertionError("/dev/mem opened")) as op:
            with self.assertRaises(SystemExit) as cm:
                P.FpgaPwm(P.parse_bases(P.DEFAULT_BASES), log=quiet, dt_dir=empty)
            self.assertIn("xmutil loadapp reefwatch_dpu", str(cm.exception))
            op.assert_not_called()
            partial = tempfile.mkdtemp(prefix="rw_dt_")                    # only two of the three timers
            for n in ("timer@80010000", "timer@80020000", "interrupt-controller@80000000"):
                os.mkdir(os.path.join(partial, n))
            with self.assertRaises(SystemExit) as cm:
                P.FpgaPwm(P.parse_bases(P.DEFAULT_BASES), log=quiet, dt_dir=partial)
            self.assertIn("tilt 0x80030000", str(cm.exception))
            op.assert_not_called()

    def test_fpga_pwm_drives_all_three_timers_when_the_app_is_loaded(self):
        import struct
        from reefwatch_control import pwm as P
        dt = tempfile.mkdtemp(prefix="rw_dt_")
        for n in ("timer@80010000", "timer@80020000", "timer@80030000"):
            os.mkdir(os.path.join(dt, n))
        regs = {}
        out = P.FpgaPwm(P.parse_bases(P.DEFAULT_BASES), log=quiet, dt_dir=dt,
                        mm_for=lambda b: regs.setdefault(b, bytearray(0x20)))
        out.write(Pulses(1000, 1200, 1800))
        tlr1 = {b: struct.unpack_from("<I", m, P.TLR1)[0] for b, m in regs.items()}
        self.assertEqual(tlr1, {0x80010000: 199996, 0x80020000: 239996, 0x80030000: 359994})


@unittest.skipUnless(HAVE_MAV, "pymavlink not installed")
class TestLinkSurvivesVehicleRestart(unittest.TestCase):
    def test_a_new_vehicle_is_heard_after_the_old_one_closed(self):
        """Regression: the old vehicle's closed port made recvfrom raise (ICMP port unreachable,
        Windows) and the reader thread exited, so a restarted sim was never heard again."""
        import socket
        from reefwatch_control.link import MavLink
        from pymavlink.dialects.v20 import common as mav
        got = []
        link = MavLink("127.0.0.1", 0, on_state=lambda vs: got.append(vs), log=quiet).start()
        tx = mav.MAVLink(None, srcSystem=2, srcComponent=1)
        try:
            for x in (1.0, 2.0):
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.sendto(tx.local_position_ned_encode(0, x, 0, 0, 0, 0, 0).pack(tx), ("127.0.0.1", link.port))
                time.sleep(0.3)
                s.close()                                       # the vehicle goes away ...
                link.send_text("anyone there?")                 # ... and the board still talks to it
                time.sleep(0.3)
            self.assertEqual([round(v.x) for v in got], [100, 200])
        finally:
            link.close()


@unittest.skipUnless(HAVE_MAV, "pymavlink not installed")
class TestEndToEndMavlink(unittest.TestCase):
    """The real control process (loop + MAVLink link) on localhost, flown by the fake vehicle."""

    def test_fake_vehicle_flies_a_whole_survey_then_link_loss_failsafes(self):
        from fake_vehicle import FakeVehicle
        args = make_parser().parse_args([
            "--host", "127.0.0.1", "--port", "0", "--rate", "100", "--quiet",
            "--out", tempfile.mkdtemp(prefix="rw_ctl_"),
            "--nav-patch-cm", "800", "--nav-spacing-cm", "300", "--lookahead-cm", "400"])
        loop, link = build(args, quiet)
        link.start()
        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        try:
            v = FakeVehicle("127.0.0.1", link.port, DROP, log=quiet)
            t_end = time.monotonic() + 60.0
            while time.monotonic() < t_end and loop.mission.state is not S.DONE:
                if not loop.mission.armed and loop.mission.state is not S.IDLE:
                    v.command("arm")
                if loop.mission.state is S.IDLE:
                    v.command("start")
                v.poll()
                v.fly_cheat(0.01, 50.0)
                v.send_state()
                time.sleep(0.005)
            self.assertIs(loop.mission.state, S.DONE)
            self.assertEqual(loop.mission.done, {p.index for p in loop.mission.geo.patches})
            v.poll()
            self.assertGreater(len(v.servo_t), 50)                 # SERVO_OUTPUT_RAW every tick
            self.assertEqual(v.last_pulses, (1000, 1500, 1500))
            self.assertIn("FSM DONE 4/4", v.texts)
            time.sleep(0.5)                                         # vehicle goes silent
            self.assertIs(loop.mission.state, S.FAILSAFE)
        finally:
            loop.stop_event.set()
            t.join(5.0)
            link.close()


@unittest.skipUnless(HAVE_MAV, "pymavlink not installed")
class TestPhysicsVehicleOverMavlink(unittest.TestCase):
    def test_the_controller_drives_the_physics_vehicle_and_gets_its_rates(self):
        from fake_vehicle import FakeVehicle
        args = make_parser().parse_args(["--host", "127.0.0.1", "--port", "0", "--quiet",
                                         "--out", tempfile.mkdtemp(prefix="rw_ctl_")])
        loop, link = build(args, quiet)
        link.start()
        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        try:
            v = FakeVehicle("127.0.0.1", link.port, (0.0, 0.0, 300.0), log=quiet)
            start = list(v.pos)
            motor_max, t_end = 0, time.monotonic() + 3.0
            while time.monotonic() < t_end:
                if not loop.mission.armed:
                    v.command("arm")
                if loop.mission.state is S.IDLE:
                    v.command("start")
                v.poll()
                if v.last_pulses:
                    motor_max = max(motor_max, v.last_pulses[0])
                v.fly_physics(0.02)
                v.send_state()
                time.sleep(0.02)
            self.assertIs(loop.mission.state, S.DESCEND)
            self.assertGreater(motor_max, 1008)
            moved = math.dist(start, v.pos)
            self.assertGreater(moved, 10.0)
            vs, _ = loop.latest.get()
            self.assertNotEqual((vs.pitch_rate, vs.yaw_rate), (0.0, 0.0))   # ATTITUDE rates arrive
        finally:
            loop.stop_event.set()
            t.join(5.0)
            link.close()
            loop.status_fh.close()
            if "v" in locals():
                v.sock.close()

if __name__ == "__main__":
    unittest.main()
