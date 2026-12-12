"""ReefWatch board side, movement: the MAVLink control process (board/docs/CONTROL.md).

Runs beside the vision program (`reefwatch_board`, CSG2 on TCP 5556) as its own process:
MAVLink state in on UDP 14550 -> mission FSM -> guidance -> controller -> PWM out (the FPGA's
registers, and the same pulses back to the vehicle). Needs numpy and pymavlink.
"""
import reefwatch_board  # noqa: F401  (puts reefwatch_runtime on sys.path, as for the vision side)

__version__ = "0.1.0"
