"""The PWM guard: a second, tiny process that puts the FPGA outputs back to neutral if the control
process dies or hangs without doing it itself (board/docs/CONTROL.md, "PWM output and safety").

Why: the AXI Timers keep sending the last pulse forever once written. The control process writes
neutral on every exit it can see (Ctrl-C, kill, closing the terminal, a Python exception), but not
when it is killed hard (kill -9, the OOM killer), crashes the interpreter, or hangs. Then a motor
left at 1600 us would keep running. The real cover is a timeout in the FPGA (no register write for
~300 ms = no pulse); until the bitstream has one, this guard is the cover.

How: `reefwatch_control --pwm fpga` starts it with a pipe on its stdin, in its own session (so
closing the SSH terminal or Ctrl-C does not reach it). The control loop writes one byte per tick.

    b"q"                    clean exit, the control process wrote neutral itself -> guard exits
    end of file             the control process died without "q"              -> neutral
    no byte for timeout_s   the control process hangs -> kill -9 it            -> neutral

It does not cover the guard being killed too (e.g. `pkill -9 python3`), a kernel hang, or the
board losing power with the ESC powered: that is the FPGA timeout's job.
"""
from __future__ import annotations

import argparse
import os
import queue
import signal
import sys
import threading
import time

from .pwm import _AxiTimerPwm, parse_bases, pl_loaded

BEAT, QUIT = b".", b"q"


def watch(fd, timers, neutral, timeout_s=1.0, kill=None, log=print, clock=time.monotonic):
    """Read heartbeats from `fd` until the control process quits, dies or hangs.
    `timers`: _AxiTimerPwm or None per channel; `neutral`: pulse per channel; `kill()`: stop the
    control process. -> "quit" | "died" | "hung" (in the last two, neutral has been written)."""
    q = queue.Queue()

    def reader():                       # a thread, not select(): pipes are not selectable on Windows
        while True:
            try:
                data = os.read(fd, 4096)
            except OSError:
                data = b""
            q.put(data)
            if not data:
                return

    threading.Thread(target=reader, daemon=True, name="guard-rx").start()
    seen_beat = False
    last = clock()
    while True:
        wait = timeout_s - (clock() - last) if seen_beat else None
        try:
            data = q.get(timeout=max(0.0, wait)) if wait is not None else q.get()
        except queue.Empty:
            why = "hung"                # no heartbeat: the loop is stuck
            log(f"[guard] no heartbeat for {timeout_s:g} s: killing the control process")
            if kill is not None:
                kill()
            break
        if not data:
            why = "died"
            log("[guard] the control process ended without a clean exit")
            break
        if QUIT in data:
            return "quit"
        seen_beat = True
        last = clock()
    for t, us in zip(timers, neutral):
        if t is not None:
            t.force(us)
    log(f"[guard] outputs set to neutral: {', '.join(str(u) for u in neutral)} us")
    return why


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reefwatch_control.guard",
                                 description="Started by reefwatch_control --pwm fpga; not run by hand.")
    ap.add_argument("--bases", required=True)
    ap.add_argument("--clock-hz", type=float, required=True)
    ap.add_argument("--pwm-hz", type=float, required=True)
    ap.add_argument("--neutral", required=True, help="motor,pan,tilt us")
    ap.add_argument("--pid", type=int, required=True, help="the control process")
    ap.add_argument("--timeout-s", type=float, default=1.0)
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    for name in ("SIGINT", "SIGHUP", "SIGTERM"):   # only the pipe ends the guard
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, signal.SIG_IGN)
    fh = open(args.log, "a", encoding="utf-8") if args.log else None

    def log(m):
        line = time.strftime("%H:%M:%S ") + m
        for out in (fh, sys.stderr):
            try:
                if out is not None:
                    out.write(line + "\n")
                    out.flush()
            except (OSError, ValueError):
                pass                                # the terminal may be gone: keep guarding

    bases = parse_bases(args.bases)
    if any(b is not None and not pl_loaded(b) for b in bases):
        log("[guard] PWM timers not in the device tree: not guarding")
        return 2
    timers = [None if b is None else _AxiTimerPwm(b, args.clock_hz, args.pwm_hz, reset=False) for b in bases]
    neutral = [int(v) for v in args.neutral.split(",")]

    def kill():
        try:
            os.kill(args.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, AttributeError, OSError):
            pass

    log(f"[guard] watching pid {args.pid}, timeout {args.timeout_s:g} s, neutral {args.neutral} us")
    why = watch(sys.stdin.fileno(), timers, neutral, args.timeout_s, kill, log)
    if why == "quit":
        log("[guard] clean exit")
    for t in timers:
        if t is not None:
            t.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
