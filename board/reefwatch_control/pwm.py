"""PWM output: where the pulse widths go on the board (board/docs/CONTROL.md).

* `LogPwm` (default): keeps the last pulses and logs every change. For the PC, and for the board
  while the PWM bitstream is not loaded.
* `FpgaPwm`: one Xilinx AXI Timer per channel in PWM mode, written through /dev/mem (needs root).
  PL app `reefwatch_dpu`: motor/ESC timer 0x80010000 -> PMOD J2 pin 1 (H12), pan 0x80020000 ->
  pin 3 (E10), tilt 0x80030000 -> pin 5 (D10), clock 199.998 MHz. J2 is numbered vertically
  (1 = top right, 2 = below it), so these are the top row's 1st, 2nd and 3rd pins from the right;
  the bottom row carries no signal. (Checked on a scope 2026-12-02 and with servos 2026-12-06;
  the build README's "tilt = pin 7" is wrong.) The register sequence
  is the scope-verified one of pwm_bench/pwmctl.py: timer 0 = period, timer 1 = high time, both
  loaded with (counts - 2), down-counting with auto-reload. A channel given no base address is
  skipped.
  Before touching /dev/mem it checks that the PL app is loaded (the timers are in the device
  tree): reading or writing a PL address with no design behind it stalls the AXI bus and
  freezes the whole board until a power cycle.
  TODO (FPGA): the AXI Timer keeps generating its last pulse if this program dies. A timeout
  in the logic (no register write for ~300 ms -> no pulse) is the only cover for a crash or kill.

The same pulses also go to Unreal over MAVLink (`link.py`), so the sim and the chassis move alike.
"""
from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass

from .controller import Pulses

CHANNELS = ("motor", "pan", "tilt")
#: reefwatch_dpu's three AXI Timers, motor,pan,tilt (PMOD J2 pins 1, 3, 5: top row, 1st-3rd from the right)
DEFAULT_BASES = "0x80010000,0x80020000,0x80030000"
#: where the loaded PL overlay's AXI devices appear (one entry per device, "<name>@<hex address>")
DT_AXI = "/sys/firmware/devicetree/base/axi"

# Xilinx AXI Timer (PG079) registers and TCSR bits
TCSR0, TLR0, TCSR1, TLR1 = 0x00, 0x04, 0x10, 0x14
UDT, GENT, ARHT, PWMA, ENALL = 1 << 1, 1 << 2, 1 << 4, 1 << 9, 1 << 10
_CFG = UDT | ARHT                                      # 0x12: down count, auto reload
_PWM = UDT | GENT | ARHT | PWMA                        # 0x216: + generate, PWM mode
_START = _PWM | ENALL                                  # 0x616: starts both timers together
_OFF = 0                                               # stopped (output low)


@dataclass(frozen=True)
class PulseLimits:
    """Allowed pulse range per channel, us. Defaults: the ESC between 1000 (stop) and a bench-safety
    throttle cap of 1600; the Hitec HS-422 servos over their rated 900-2100 us (+/-60 deg)."""
    motor: tuple = (1000, 1600)
    pan: tuple = (900, 2100)
    tilt: tuple = (900, 2100)

    def as_tuple(self):
        return (self.motor, self.pan, self.tilt)

    def check(self, neutral):
        """Raise ValueError unless each range is sane and holds that channel's neutral pulse."""
        for name, (lo, hi), n in zip(CHANNELS, self.as_tuple(), neutral.as_tuple()):
            if not 0 < lo <= hi:
                raise ValueError(f"{name}: pulse range {lo}..{hi} us is not valid")
            if n != 0 and not lo <= n <= hi:
                raise ValueError(f"{name}: neutral {n} us is outside its range {lo}..{hi} us")


def clamp(p, limits=None):
    """Each channel into its own range (PulseLimits, default PulseLimits()); 0 (no pulse) stays 0."""
    limits = limits or PulseLimits()

    def c(v, lo, hi):
        v = int(round(v))
        return 0 if v == 0 else max(lo, min(hi, v))
    return Pulses(*(c(v, lo, hi) for v, (lo, hi) in zip(p.as_tuple(), limits.as_tuple())))


def scale_motor(p, start_us, max_us, hw_max_us):
    """The motor pulse for the REAL ESC when it should run slower than the sim (--motor-hw-max-us):
    start_us..max_us maps linearly onto start_us..hw_max_us, so the motor still starts where the
    ESC starts and the controller's cap becomes `hw_max_us`. At or under start_us (stop, neutral,
    no pulse) nothing changes; the servos never change. The sim still gets the unscaled pulses."""
    if hw_max_us is None or p.motor_us <= start_us:
        return p
    k = (hw_max_us - start_us) / float(max_us - start_us)
    us = int(round(start_us + (min(p.motor_us, max_us) - start_us) * k))
    return Pulses(us, p.pan_us, p.tilt_us)


def pl_loaded(base, dt_dir=DT_AXI):
    """True if the loaded device tree has a node at this address (the PL app is loaded)."""
    suffix = "@%x" % int(base)
    try:
        return any(e.endswith(suffix) for e in os.listdir(dt_dir))
    except OSError:
        return False


class LogPwm:
    name = "log"

    def __init__(self, log=print):
        self.log = log
        self.last = None
        self.writes = 0

    def write(self, p):
        self.writes += 1
        if p != self.last:
            self.log(f"[pwm] motor {p.motor_us} us, pan {p.pan_us} us, tilt {p.tilt_us} us")
            self.last = p

    def close(self):
        pass


class _AxiTimerPwm:
    """One AXI Timer in PWM mode: a fixed period, a settable high time, or off (no pulse).
    Same register writes, in the same order, as pwm_bench/pwmctl.py (checked on a scope)."""

    def __init__(self, base, clock_hz, period_hz, mm=None, reset=True):
        """`mm`: a writable buffer standing in for the registers (tests); default /dev/mem. The
        caller must have checked pl_loaded(base) before asking for /dev/mem. `reset=False` maps a
        timer without stopping it (the guard process, which only writes when it takes over)."""
        self.clock_hz = float(clock_hz)
        self.period_counts = int(round(self.clock_hz / float(period_hz)))
        self._fd = None
        if mm is None:
            self._fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
            mm = mmap.mmap(self._fd, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                           offset=int(base))
        self._mm = mm
        self.high_us = None
        self.running = False
        if reset:
            self._stop()                               # known state: whatever ran before is off

    def force(self, us):
        """Set `us` whatever this object believes the timer is doing (another process may have
        written it): full start sequence, or stop for 0."""
        self.high_us = None
        self.running = False
        self.set(us)

    def _w(self, off, val):
        struct.pack_into("<I", self._mm, off, int(val))

    def _stop(self):
        self._w(TCSR0, _OFF)
        self._w(TCSR1, _OFF)
        self.running = False

    def set(self, us):
        if us == self.high_us:
            return
        self.high_us = us
        if us <= 0:                                    # no pulse: stop the timer pair
            self._stop()
            return
        high = min(max(2, int(round(us * 1e-6 * self.clock_hz))), self.period_counts - 1)
        self._w(TLR0, self.period_counts - 2)
        self._w(TLR1, high - 2)
        if self.running:                               # reloaded at the next period: no glitch
            return
        self._w(TCSR0, _CFG)
        self._w(TCSR1, _CFG)
        self._w(TCSR0, _PWM)
        self._w(TCSR1, _PWM)
        self._w(TCSR0, _START)
        self.running = True

    def close(self):
        if self._fd is not None:
            self._mm.close()
            os.close(self._fd)


class FpgaPwm:
    name = "fpga"

    def __init__(self, bases, clock_hz=199998000.0, period_hz=50.0, log=print, dt_dir=DT_AXI,
                 mm_for=None):
        """`bases`: one AXI Timer base address per channel (motor, pan, tilt), None = no timer.
        `mm_for(base)`: register buffer per timer (tests); default /dev/mem."""
        self.log = log
        if len(bases) != len(CHANNELS):
            raise ValueError(f"need {len(CHANNELS)} base addresses ({', '.join(CHANNELS)}); "
                             "leave one empty to skip that channel")
        if not any(b is not None for b in bases):
            raise ValueError("no PWM channel has a base address")
        missing = [f"{n} 0x{b:08x}" for n, b in zip(CHANNELS, bases) if b is not None and not pl_loaded(b, dt_dir)]
        if missing:                                    # checked for every channel before any mmap
            raise SystemExit("PWM timer(s) not in the device tree: " + ", ".join(missing) +
                             f" (no '@<address>' entry in {dt_dir}). Load the PL app first: "
                             "sudo xmutil loadapp reefwatch_dpu. Not touching /dev/mem (a PL "
                             "access with no design loaded freezes the board).")
        self.timers = [None if b is None else
                       _AxiTimerPwm(b, clock_hz, period_hz, mm=None if mm_for is None else mm_for(b))
                       for b in bases]
        self.last = None
        self.writes = 0
        log("[pwm] AXI Timer PWM, %g Hz: " % period_hz + ", ".join(
            f"{n} {'0x%08x' % b if b is not None else 'none'}" for n, b in zip(CHANNELS, bases)))

    def write(self, p):
        for t, us in zip(self.timers, p.as_tuple()):
            if t is not None:
                t.set(us)
        self.writes += 1
        if p != self.last:
            self.log(f"[pwm] motor {p.motor_us} us, pan {p.pan_us} us, tilt {p.tilt_us} us")
            self.last = p

    def close(self):
        for t in self.timers:
            if t is not None:
                t.close()


def parse_bases(spec):
    """"0x80010000,0x80020000,0x80030000" (motor,pan,tilt); an empty entry = no timer."""
    parts = [s.strip() for s in spec.split(",")]
    parts += [""] * (len(CHANNELS) - len(parts))
    return [int(s, 0) if s else None for s in parts[:len(CHANNELS)]]


def make_pwm(kind, bases=None, clock_hz=199998000.0, period_hz=50.0, log=print):
    if kind == "log":
        return LogPwm(log=log)
    if kind == "fpga":
        return FpgaPwm(parse_bases(bases or DEFAULT_BASES), clock_hz, period_hz, log=log)
    raise ValueError(f"unknown PWM output {kind!r}")
