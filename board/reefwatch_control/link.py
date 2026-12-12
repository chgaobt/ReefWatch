"""The movement link: MAVLink 2 over UDP between the vehicle (Unreal, or tools/fake_vehicle.py) and
the board's control process (board/docs/CONTROL.md). It runs beside CSG2 (TCP 5556, the vision
link) on the same Ethernet port; UDP because a lost state or command is simply replaced 20 ms later.

vehicle -> board                           board -> vehicle
  LOCAL_POSITION_NED  position, velocity     SERVO_OUTPUT_RAW         pulse us: 1 motor, 2 pan, 3 tilt
  ATTITUDE            roll, pitch, yaw       POSITION_TARGET_LOCAL_NED the guidance aim point + heading
  HEARTBEAT           (informational)        HEARTBEAT                armed flag, custom_mode = FSM state
  COMMAND_LONG        ARM_DISARM,            NAMED_VALUE_INT          "patch", "done", "total" (1 Hz)
                      MISSION_START          STATUSTEXT               every FSM transition
                                             COMMAND_ACK              to every COMMAND_LONG

Frames: MAVLink local NED is metres, x north, y east, z down. It maps onto Unreal's world (cm, +X,
+Y right, +Z up) as north = X, east = Y, down = -Z: ned = (X / 100, Y / 100, -Z / 100). Yaw has the
same sense in both (X toward Y); MAVLink carries it in radians. The board answers whichever
address sent it the last packet (one vehicle at a time).
"""
from __future__ import annotations

import math
import socket
import threading
import time

from .state import VehicleState

try:
    from pymavlink.dialects.v20 import common as mavlink2
except ImportError as exc:          # pragma: no cover - reported when the link is created
    mavlink2 = None
    _IMPORT_ERROR = exc

DEFAULT_PORT = 14550
MOTOR, PAN, TILT = 1, 2, 3          # SERVO_OUTPUT_RAW channels

# POSITION_TARGET_LOCAL_NED type_mask: use position, velocity and yaw; ignore accel and yaw rate
_TARGET_MASK = (1 << 6) | (1 << 7) | (1 << 8) | (1 << 11)


def need_pymavlink():
    if mavlink2 is None:
        raise SystemExit(f"pymavlink is not installed ({_IMPORT_ERROR}): pip install pymavlink")


def to_ned(x_cm, y_cm, z_cm):
    return (x_cm / 100.0, y_cm / 100.0, -z_cm / 100.0)


def from_ned(n_m, e_m, d_m):
    return (n_m * 100.0, e_m * 100.0, -d_m * 100.0)


class MavLink:
    """`on_state(VehicleState)` and `on_command(name)` ("arm", "disarm", "start") are called from
    this link's reader thread; everything `send_*` is called from the control loop's thread."""

    def __init__(self, host="0.0.0.0", port=DEFAULT_PORT, on_state=None, on_command=None,
                 log=print, sysid=1, compid=1):
        need_pymavlink()
        self.log = log
        self.on_state = on_state
        self.on_command = on_command
        # host "::" = IPv6 + IPv4 (dual stack): the board can be reached on its IPv6 link-local
        # address when eth0 has no IPv4 (Unreal: -mavlink=[fe80::...%IF]:14550)
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self.sock = socket.socket(family, socket.SOCK_DGRAM)
        if family == socket.AF_INET6:
            self.sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        if hasattr(socket, "SIO_UDP_CONNRESET"):      # Windows: no ICMP errors on recvfrom at all
            self.sock.ioctl(socket.SIO_UDP_CONNRESET, False)
        self.sock.bind((host, int(port)))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self._rx = mavlink2.MAVLink(None)
        self._rx.robust_parsing = True
        self._tx = mavlink2.MAVLink(None, srcSystem=sysid, srcComponent=compid)
        self.peer = None
        self._att = (0.0, 0.0, 0.0, 0.0, 0.0)  # last ATTITUDE: roll, pitch, yaw (deg), yaw, pitch rate (deg/s)
        self._t0 = time.monotonic()
        self._stop = threading.Event()
        self._thread = None
        self.rx_packets = self.rx_states = self.rx_bad = self.rx_nonfinite = self.tx_packets = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self._thread = threading.Thread(target=self._reader, daemon=True, name="mav-rx")
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)
        self.sock.close()

    # ------------------------------------------------------------------ receive
    def _reader(self):
        while not self._stop.is_set():
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except (ConnectionResetError, ConnectionRefusedError):
                # an ICMP "port unreachable" for a packet we sent to a vehicle that has gone (the
                # sim closed). Windows reports it on the next recvfrom; it must not end the link,
                # or the next vehicle is never heard (found when the sim was restarted).
                continue
            except OSError:
                if self._stop.is_set():
                    return                        # close() shut the socket
                time.sleep(0.05)
                continue
            if self.peer != addr:
                self.log(f"[mav] vehicle at {addr[0]}:{addr[1]}")
                self.peer = addr
            self.rx_packets += 1
            try:
                msgs = self._rx.parse_buffer(data) or []
            except Exception:                     # malformed packet: count it, keep going
                self.rx_bad += 1
                continue
            for m in msgs:
                self._handle(m, addr)

    def _handle(self, m, addr):
        t = m.get_type()
        if t == "ATTITUDE":
            self._att = (math.degrees(m.roll), math.degrees(m.pitch), math.degrees(m.yaw),
                         math.degrees(m.yawspeed), math.degrees(m.pitchspeed))
        elif t == "LOCAL_POSITION_NED":
            x, y, z = from_ned(m.x, m.y, m.z)
            vx, vy, vz = from_ned(m.vx, m.vy, m.vz)
            roll, pitch, yaw, yaw_rate, pitch_rate = self._att
            vs = VehicleState(x, y, z, vx, vy, vz, roll, pitch, yaw, int(m.time_boot_ms), yaw_rate, pitch_rate)
            if not vs.finite():                  # dropped: to the watchdog it is a missing state
                self.rx_nonfinite += 1
                if self.rx_nonfinite in (1, 10, 100) or self.rx_nonfinite % 1000 == 0:
                    self.log(f"[mav] dropped a vehicle state with NaN / inf ({self.rx_nonfinite} so far)")
                return
            self.rx_states += 1
            if self.on_state is not None:
                self.on_state(vs)
        elif t == "COMMAND_LONG":
            name = None
            if m.command == mavlink2.MAV_CMD_COMPONENT_ARM_DISARM:
                name = "arm" if m.param1 >= 0.5 else "disarm"
            elif m.command == mavlink2.MAV_CMD_MISSION_START:
                name = "start"
            result = mavlink2.MAV_RESULT_ACCEPTED if name else mavlink2.MAV_RESULT_UNSUPPORTED
            self._send(self._tx.command_ack_encode(m.command, result), addr)
            if name and self.on_command is not None:
                self.on_command(name)

    # ------------------------------------------------------------------ send (control loop thread)
    def _ms(self):
        return int((time.monotonic() - self._t0) * 1000) & 0xFFFFFFFF

    def _send(self, msg, addr=None):
        addr = addr or self.peer
        if addr is None:
            return
        try:
            self.sock.sendto(msg.pack(self._tx), addr)
            self.tx_packets += 1
        except OSError:
            pass

    def send_outputs(self, pulses, setpoint=None):
        """Every tick: the pulse widths (the same numbers the FPGA gets) and the aim point."""
        self._send(self._tx.servo_output_raw_encode(
            int(self._ms() * 1000) & 0xFFFFFFFF, 0,
            pulses.motor_us, pulses.pan_us, pulses.tilt_us, 0, 0, 0, 0, 0))
        if setpoint is not None:
            n, e, d = to_ned(*setpoint.target)
            h = math.radians(setpoint.heading_deg)
            v = setpoint.speed_cms / 100.0
            self._send(self._tx.position_target_local_ned_encode(
                self._ms(), mavlink2.MAV_FRAME_LOCAL_NED, _TARGET_MASK, n, e, d,
                v * math.cos(h), v * math.sin(h), 0.0, 0.0, 0.0, 0.0, h, 0.0))

    def send_heartbeat(self, state_value, armed):
        base = mavlink2.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        if armed:
            base |= mavlink2.MAV_MODE_FLAG_SAFETY_ARMED
        status = mavlink2.MAV_STATE_ACTIVE if armed else mavlink2.MAV_STATE_STANDBY
        self._send(self._tx.heartbeat_encode(mavlink2.MAV_TYPE_SUBMARINE,
                                             mavlink2.MAV_AUTOPILOT_GENERIC, base,
                                             int(state_value), status))

    def send_progress(self, patch, done, total):
        for name, value in (("patch", -1 if patch is None else patch), ("done", done),
                            ("total", total)):
            self._send(self._tx.named_value_int_encode(self._ms(), name.encode(), int(value)))

    def send_text(self, text, severity=None):
        sev = mavlink2.MAV_SEVERITY_INFO if severity is None else severity
        self._send(self._tx.statustext_encode(sev, text.encode("utf-8")[:50]))
