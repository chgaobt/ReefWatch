"""The Unreal AUV physics (UMavlinkDriveComponent::UpdateActuators + StepPhysics) in Python, so the
board's controller can be tuned and tested in closed loop without Unreal: pulses in, vehicle state
out. Same equations, same default parameters (MavlinkDriveComponent.h); if one side changes, change
the other.

    ESC     no pulse / under MotorDeadbandUs -> 0, else throttle = (us - deadband) / (full - deadband),
            first-order lag MotorTimeConstantS, thrust = MaxThrustN * throttle^2
    servos  angle = (us - trim) / 500 * MaxDeg (clamped), slewed at ServoSlewDegS
    hull    one thruster ThrusterArmM behind the centre of mass, body force
            T (cos p cos t, -sin p cos t, -sin t); quadratic + linear drag per body axis; yaw and
            pitch with damping, a pitch righting moment and a pitch limit; roll held at 0;
            neutrally buoyant
    frame   Unreal world: cm, X forward / Y right / Z up, yaw turns +X toward +Y, pitch + = nose up

No seabed: the plant flies through the terrain (the controller's depth hold is what is tested).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class PlantParams:
    motor_deadband_us: float = 1008.0
    motor_full_us: float = 2000.0
    max_thrust_n: float = 20.0
    motor_tau_s: float = 0.15
    pan_trim_us: float = 1500.0
    tilt_trim_us: float = 1500.0
    pan_max_deg: float = 50.0
    tilt_max_deg: float = 50.0
    servo_slew_degs: float = 300.0
    invert_pan: bool = False
    invert_tilt: bool = False
    mass_kg: float = 15.0
    arm_m: float = 0.70
    inertia: float = 1.8
    drag_quad: tuple = (10.0, 120.0, 120.0)
    drag_lin: tuple = (2.0, 20.0, 20.0)
    rot_damp_lin: float = 3.0
    rot_damp_quad: float = 2.0
    pitch_restore_nm: float = 3.0
    max_pitch_deg: float = 60.0
    step_s: float = 0.005
    pulse_timeout_s: float = 0.5


@dataclass
class Plant:
    p: PlantParams = field(default_factory=PlantParams)
    pos: list = field(default_factory=lambda: [0.0, 0.0, 0.0])     # cm
    vel: list = field(default_factory=lambda: [0.0, 0.0, 0.0])     # cm/s
    yaw: float = 0.0                                               # deg
    pitch: float = 0.0
    yaw_rate: float = 0.0                                          # deg/s
    pitch_rate: float = 0.0
    throttle: float = 0.0
    pan_deg: float = 0.0
    tilt_deg: float = 0.0
    pulses: tuple = (0, 0, 0)                                      # motor, pan, tilt us
    since_pulses: float = math.inf
    t: float = 0.0
    _acc: float = 0.0

    def set_pulses(self, motor_us, pan_us, tilt_us):
        self.pulses = (int(motor_us), int(pan_us), int(tilt_us))
        self.since_pulses = 0.0

    @property
    def thrust_n(self):
        return self.p.max_thrust_n * self.throttle * self.throttle

    def _angle(self, us, trim, max_deg, invert):
        if us <= 0:
            return None                                            # no pulse: the servo holds
        a = max(-1.0, min(1.0, (us - trim) / 500.0)) * max_deg
        return -a if invert else a

    def _actuators(self, h):
        p = self.p
        fresh = self.since_pulses < p.pulse_timeout_s
        m_us, pan_us, tilt_us = self.pulses
        cmd = 0.0
        if fresh and m_us > 0 and m_us > p.motor_deadband_us:
            cmd = min(1.0, max(0.0, (m_us - p.motor_deadband_us) / max(p.motor_full_us - p.motor_deadband_us, 1.0)))
        self.throttle += (cmd - self.throttle) * (1.0 - math.exp(-h / max(p.motor_tau_s, 1e-3)))
        step = p.servo_slew_degs * h
        if fresh:
            a = self._angle(pan_us, p.pan_trim_us, p.pan_max_deg, p.invert_pan)
            if a is not None:
                self.pan_deg += max(-step, min(step, a - self.pan_deg))
            a = self._angle(tilt_us, p.tilt_trim_us, p.tilt_max_deg, p.invert_tilt)
            if a is not None:
                self.tilt_deg += max(-step, min(step, a - self.tilt_deg))

    def step(self, dt):
        """Advance `dt` seconds in fixed sub-steps (as Unreal does whatever its frame rate)."""
        p = self.p
        self._acc += dt
        h = min(0.02, max(0.001, p.step_s))
        v = [c * 0.01 for c in self.vel]                           # m/s
        wy, wp = math.radians(self.yaw_rate), math.radians(self.pitch_rate)
        while self._acc >= h:
            self._acc -= h
            self.since_pulses += h
            self.t += h
            self._actuators(h)
            T = self.thrust_n
            pa, ti = math.radians(self.pan_deg), math.radians(self.tilt_deg)
            f = (T * math.cos(pa) * math.cos(ti), -T * math.sin(pa) * math.cos(ti), -T * math.sin(ti))
            tau_yaw = p.arm_m * T * math.sin(pa) * math.cos(ti)
            tau_pitch = p.arm_m * T * math.sin(ti)
            fx, rt, up = _axes(self.yaw, self.pitch)
            vb = (_dot(v, fx), _dot(v, rt), _dot(v, up))
            drag = tuple(-(p.drag_lin[i] * vb[i] + p.drag_quad[i] * vb[i] * abs(vb[i])) for i in range(3))
            fb = [f[i] + drag[i] for i in range(3)]
            fw = [fb[0] * fx[i] + fb[1] * rt[i] + fb[2] * up[i] for i in range(3)]
            m = max(p.mass_kg, 0.1)
            v = [v[i] + fw[i] * h / m for i in range(3)]
            inertia = max(p.inertia, 0.01)
            wy += (tau_yaw - p.rot_damp_lin * wy - p.rot_damp_quad * wy * abs(wy)) / inertia * h
            wp += (tau_pitch - p.rot_damp_lin * wp - p.rot_damp_quad * wp * abs(wp)
                   - p.pitch_restore_nm * math.sin(math.radians(self.pitch))) / inertia * h
            self.yaw += math.degrees(wy) * h
            self.pitch += math.degrees(wp) * h
            if abs(self.pitch) > p.max_pitch_deg:
                self.pitch = max(-p.max_pitch_deg, min(p.max_pitch_deg, self.pitch))
                wp = 0.0
            self.pos = [self.pos[i] + v[i] * 100.0 * h for i in range(3)]
        self.vel = [c * 100.0 for c in v]
        self.yaw = (self.yaw + 180.0) % 360.0 - 180.0
        self.yaw_rate, self.pitch_rate = math.degrees(wy), math.degrees(wp)

    def state(self):
        """-> the fields of reefwatch_control.state.VehicleState (x, y, z, vx, vy, vz, roll, pitch,
        yaw, t_boot_ms, yaw_rate, pitch_rate)."""
        return dict(x=self.pos[0], y=self.pos[1], z=self.pos[2], vx=self.vel[0], vy=self.vel[1],
                    vz=self.vel[2], roll=0.0, pitch=self.pitch, yaw=self.yaw,
                    t_boot_ms=int(self.t * 1000), yaw_rate=self.yaw_rate, pitch_rate=self.pitch_rate)


def _axes(yaw_deg, pitch_deg):
    """Body X (forward), Y (right), Z (up) in world, as FRotationMatrix(FRotator(pitch, yaw, 0))."""
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    return (cp * cy, cp * sy, sp), (-sy, cy, 0.0), (-sp * cy, -sp * sy, cp)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
