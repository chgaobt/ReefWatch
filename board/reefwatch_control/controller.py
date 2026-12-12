"""The controller: setpoint + vehicle state -> pulse widths for the motor and the two servos that aim
it (board/docs/CONTROL.md). No I/O, no clock, no globals: its whole memory is the few numbers in
`Controller` (two integrators and a thrust estimate), so it can be rewritten in C later (e.g. on the
KV260's Cortex-R5F cores) without touching the rest.

One vectored thruster at the tail: the motor sets the speed, the pan servo turns the thrust sideways
(yaw), the tilt servo turns it up or down (pitch). A turned thruster makes a torque
arm x thrust x sin(angle), so each axis is a cascade that ends in a torque, and the torque is
divided by the thrust to get the servo angle. That keeps the steering the same at any speed:

    heading  error -> yaw rate demand -> yaw torque   -> pan angle  = asin(torque / (arm x thrust))
    depth    error -> climb rate demand -> pitch demand -> pitch rate demand -> pitch torque
             (+ the hull's righting moment) -> tilt angle
    speed    feed-forward (thrust = hull drag at the commanded speed) + PI on the speed error,
             divided by the share of the thrust that still points forward,
             -> thrust -> pulse through the ESC curve (thrust ~ throttle^2, 1008 us start)

Steering only works while the motor pushes, so the motor never drops under `min_thrust_n` while
the vehicle is under way. The speed demand does NOT drop in turns by default (`turn_slow_floor` 1):
with this hull's rotational damping a slower vehicle turns WIDER (about 2 m radius at a crawl,
0.6 m at full thrust), and the survey's lawnmower turns are 1.2 m wide.

Sign conventions (the sim's, MavlinkDriveComponent.h): pan above neutral turns the AUV RIGHT
(+yaw), tilt above neutral pitches the nose UP. If the chassis servos are mounted the other way,
flip `pan_sign` / `tilt_sign` here (and bInvertPan / bInvertTilt in Unreal to match the chassis).

The vehicle model (thrust curve, drag, arm, inertia, damping) is the sim's hull. The air motor has
no in-water data yet; the gains were tuned on tools/auv_plant.py (the sim physics in Python).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pulses:
    """Pulse widths in microseconds; 0 = no pulse on that channel (output off)."""
    motor_us: int
    pan_us: int
    tilt_us: int

    def as_tuple(self):
        return (self.motor_us, self.pan_us, self.tilt_us)


@dataclass
class ControlConfig:
    # Neutral = what every channel gets whenever the vehicle must not move (DISARMED, IDLE, DONE,
    # FAILSAFE, the watchdog, program exit). Motor: 1000 us, the stop pulse of the one-way
    # ReadyToSky 30A ESC; sending it continuously is also what lets the ESC arm. (0 = no pulse:
    # the ESC stops but never arms. A reversible ESC would use about 1500.)
    motor_neutral_us: int = 1000
    pan_neutral_us: int = 1500
    tilt_neutral_us: int = 1500

    # --- actuators (bench 2026-12-06, pwm_bench/results/*_calibration_20261206.json)
    motor_start_us: float = 1008.0      # ESC: the motor turns above this (stops 1005..1010 us)
    motor_full_us: float = 2000.0       # ESC: full throttle
    motor_max_us: int = 1600            # the throttle cap (= --motor-max-us), for anti-windup
    us_per_deg: float = 10.0            # HS-422: 10 us per degree (900..2100 us = +/-60 deg)
    pan_max_deg: float = 50.0           # deflection the controller asks for: the sim's limit (servo: 60;
    tilt_max_deg: float = 50.0          # the gimbal's is not known yet; 35 still flies the survey)
    pan_sign: int = 1                   # +1: pan above neutral turns the AUV right
    tilt_sign: int = 1                  # +1: tilt above neutral pitches the nose up

    # --- vehicle model (the sim's hull, MavlinkDriveComponent.h; replace with in-water numbers)
    max_thrust_n: float = 20.0          # thrust = max_thrust_n * throttle^2
    motor_tau_s: float = 0.15           # motor spin-up time constant (for the thrust estimate)
    drag_lin: float = 2.0               # forward drag, N / (m/s)
    drag_quad: float = 10.0             # forward drag, N / (m/s)^2
    arm_m: float = 0.70                 # thruster behind the centre of mass, m
    inertia: float = 1.8                # yaw / pitch moment of inertia, kg m^2
    rot_damp_lin: float = 3.0           # N m / (rad/s)
    rot_damp_quad: float = 2.0          # N m / (rad/s)^2
    pitch_restore_nm: float = 3.0       # righting moment at 90 deg pitch, N m

    # --- heading -> pan
    heading_kp: float = 2.0             # yaw rate demand per degree of heading error, 1/s
    yaw_rate_max: float = 45.0          # deg/s
    yaw_rate_kp: float = 5.0            # yaw acceleration per deg/s of rate error, 1/s

    # --- depth -> tilt
    depth_kp: float = 0.6               # climb rate demand per cm of depth error, 1/s
    climb_max: float = 30.0             # cm/s
    climb_kp: float = 0.4               # extra pitch, deg per cm/s of climb rate error
    climb_ki: float = 0.3               # deg per cm of accumulated climb error
    pitch_max: float = 35.0             # deg
    pitch_kp: float = 2.5               # pitch rate demand per degree of pitch error, 1/s
    pitch_rate_max: float = 40.0        # deg/s
    pitch_rate_kp: float = 6.0          # pitch acceleration per deg/s of rate error, 1/s

    # --- speed -> motor
    speed_kp: float = 0.06              # N per cm/s of speed error
    speed_ki: float = 0.03              # N per cm of accumulated speed error
    min_thrust_n: float = 0.6           # steering authority: never less while under way
    turn_slow_floor: float = 1.0        # speed demand x max(this, cos(heading error)); 1 = never slow
    speed_floor_cms: float = 15.0       # pitch feed-forward assumes at least this forward speed

    def neutral(self):
        return Pulses(self.motor_neutral_us, self.pan_neutral_us, self.tilt_neutral_us)

    # ESC curve, both ways
    def thrust_to_us(self, thrust_n):
        if thrust_n <= 0.0:
            return float(self.motor_neutral_us)
        throttle = math.sqrt(min(1.0, thrust_n / self.max_thrust_n))
        return self.motor_start_us + throttle * (self.motor_full_us - self.motor_start_us)

    def us_to_thrust(self, us):
        if us <= self.motor_start_us:
            return 0.0
        throttle = min(1.0, (us - self.motor_start_us) / (self.motor_full_us - self.motor_start_us))
        return self.max_thrust_n * throttle * throttle


class Controller:
    """One instance per control process. `update` once per tick while the vehicle is armed and
    moving; `reset` whenever it is not (the integrators and the thrust estimate start from zero)."""

    def __init__(self, cfg=None):
        self.cfg = cfg or ControlConfig()
        self.reset()

    def reset(self):
        self.speed_i = 0.0          # N
        self.climb_i = 0.0          # deg
        self.thrust_est = 0.0       # N, what the motor is making now (lags the command)
        self.pan_deg = 0.0          # last commanded deflections (for the thrust direction)
        self.tilt_deg = 0.0
        self.debug = {}

    def update(self, vs, sp, dt):
        """`vs` VehicleState, `sp` guidance Setpoint, `dt` s since the last tick -> Pulses."""
        c = self.cfg
        if not (vs.finite() and all(math.isfinite(v) for v in (sp.heading_deg, sp.z_cm, sp.speed_cms, dt))):
            # The link drops such states; this is the backstop. A NaN must never reach the clamps
            # below (min/max turn it into full deflection and full throttle).
            self.reset()
            self.debug = dict(nonfinite=1.0)
            return c.neutral()
        dt = max(1e-3, min(0.1, float(dt)))
        fwd = _forward(vs.yaw, vs.pitch)
        v_fwd = vs.vx * fwd[0] + vs.vy * fwd[1] + vs.vz * fwd[2]           # cm/s along the hull

        # ---- heading -> yaw torque
        e_yaw = _wrap(sp.heading_deg - vs.yaw)
        r_dem = _clamp(c.heading_kp * e_yaw, c.yaw_rate_max)
        tau_yaw = self._torque(c.yaw_rate_kp * (r_dem - vs.yaw_rate), vs.yaw_rate)

        # ---- depth -> pitch demand -> pitch torque (+ the righting moment to hold that pitch)
        e_z = sp.z_cm - vs.z
        w_dem = _clamp(c.depth_kp * e_z, c.climb_max)
        e_w = w_dem - vs.vz
        sin_ff = _clamp(w_dem / max(abs(v_fwd), c.speed_floor_cms), math.sin(math.radians(c.pitch_max)))
        th_unsat = math.degrees(math.asin(sin_ff)) + c.climb_kp * e_w + self.climb_i
        th_dem = _clamp(th_unsat, c.pitch_max)
        if th_dem == th_unsat or (th_unsat > c.pitch_max) != (e_w > 0):        # anti-windup
            self.climb_i = _clamp(self.climb_i + c.climb_ki * e_w * dt, c.pitch_max)
        q_dem = _clamp(c.pitch_kp * (th_dem - vs.pitch), c.pitch_rate_max)
        tau_pitch = (self._torque(c.pitch_rate_kp * (q_dem - vs.pitch_rate), vs.pitch_rate)
                     + c.pitch_restore_nm * math.sin(math.radians(vs.pitch)))

        # ---- speed -> thrust
        v_dem = sp.speed_cms * max(c.turn_slow_floor, math.cos(math.radians(min(abs(e_yaw), 90.0))))
        e_v = v_dem - v_fwd
        vm = v_dem / 100.0
        t_ff = c.drag_lin * vm + c.drag_quad * vm * vm
        share = max(0.5, math.cos(math.radians(self.pan_deg)) * math.cos(math.radians(self.tilt_deg)))
        t_cap = c.us_to_thrust(c.motor_max_us)
        t_unsat = (t_ff + c.speed_kp * e_v + self.speed_i) / share
        thrust = max(c.min_thrust_n, min(t_cap, t_unsat))
        if thrust == t_unsat or (t_unsat > t_cap) != (e_v > 0):                # anti-windup
            self.speed_i = _clamp(self.speed_i + c.speed_ki * e_v * dt, t_cap)
        motor_us = c.thrust_to_us(thrust)

        # ---- torques -> servo angles, with the thrust the motor is making now
        a = 1.0 - math.exp(-dt / max(c.motor_tau_s, 1e-3))
        self.thrust_est += (thrust - self.thrust_est) * a
        authority = c.arm_m * max(self.thrust_est, 0.05)
        tilt = math.degrees(math.asin(_clamp(tau_pitch / authority, math.sin(math.radians(c.tilt_max_deg)))))
        cos_t = max(0.2, math.cos(math.radians(tilt)))
        pan = math.degrees(math.asin(_clamp(tau_yaw / (authority * cos_t), math.sin(math.radians(c.pan_max_deg)))))
        self.pan_deg, self.tilt_deg = pan, tilt

        self.debug = dict(e_yaw=e_yaw, r_dem=r_dem, e_z=e_z, w_dem=w_dem, th_dem=th_dem, v_dem=v_dem,
                          v_fwd=v_fwd, thrust=thrust, thrust_est=self.thrust_est, pan=pan, tilt=tilt)
        return Pulses(int(round(motor_us)),
                      int(round(c.pan_neutral_us + c.pan_sign * pan * c.us_per_deg)),
                      int(round(c.tilt_neutral_us + c.tilt_sign * tilt * c.us_per_deg)))

    def _torque(self, accel_degs2, rate_degs):
        """Torque for an angular acceleration, plus what the hull's rotational damping takes."""
        c = self.cfg
        w = math.radians(rate_degs)
        return c.inertia * math.radians(accel_degs2) + c.rot_damp_lin * w + c.rot_damp_quad * w * abs(w)


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _clamp(v, lim):
    return max(-lim, min(lim, v))


def _forward(yaw_deg, pitch_deg):
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    return (cp * cy, cp * sy, sp)
