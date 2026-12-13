"""Turns the board's `pwmctl.py read all` JSON lines into one readable line per second:
    17:14:50  esc   1300.0 us  pan   2000.0 us  tilt  1298.0 us
Used by run_demo.sh for log 3 (the PWM registers read straight off the FPGA)."""
import json
import sys
import time

for line in sys.stdin:
    line = line.strip()
    if not line.startswith("{"):
        if line:
            print(line, flush=True)
        continue
    try:
        d = json.loads(line)
        print(time.strftime("%H:%M:%S") + "  " + "  ".join(
            f"{r['ch']:4s} {r['pulse_us']:7.1f} us" + ("" if r["running"] else " (off)")
            for r in d["regs"]), flush=True)
    except Exception:
        print("unparsed:", line, flush=True)
