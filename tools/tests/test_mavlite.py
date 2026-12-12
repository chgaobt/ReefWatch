"""The sim's hand-written MAVLink 2 codec (unreal/.../MavlinkLite.h) against pymavlink, byte for
byte, without Unreal: mavlite_selftest.cpp is compiled with MSVC (found through vswhere) and
  * what it ENCODES (the vehicle's state + commands) must parse in pymavlink with the same values;
  * what pymavlink encodes the way the board does (board/reefwatch_control/link.py) must DECODE in it.
Skipped when there is no MSVC or no pymavlink. Run: python -m unittest tools.tests.test_mavlite
"""
import math
import os
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "mavlite_selftest.cpp")

try:
    from pymavlink.dialects.v20 import common as mav
except ImportError:      # pragma: no cover
    mav = None


def _vcvars():
    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if not os.path.exists(vswhere):
        return None
    out = subprocess.run([vswhere, "-latest", "-products", "*", "-property", "installationPath"],
                         capture_output=True, text=True).stdout.strip()
    bat = os.path.join(out, "VC", "Auxiliary", "Build", "vcvars64.bat") if out else ""
    return bat if os.path.exists(bat) else None


def _build():
    bat = _vcvars()
    if bat is None:
        return None
    out_dir = tempfile.mkdtemp(prefix="mavlite_")
    exe = os.path.join(out_dir, "mavlite_selftest.exe")
    cmd = f'call "{bat}" >nul && cl /nologo /EHsc /W4 /WX /O2 "{SRC}" /Fe"{exe}" /Fo"{out_dir}\\\\"'
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=out_dir)
    if r.returncode != 0:
        raise AssertionError("MavlinkLite.h does not compile:\n" + r.stdout + r.stderr)
    return exe


@unittest.skipIf(mav is None or os.name != "nt", "needs pymavlink and Windows MSVC")
class TestMavlinkLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = _build()
        if cls.exe is None:
            raise unittest.SkipTest("MSVC not found")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(os.path.dirname(cls.exe), ignore_errors=True)

    def test_what_the_sim_sends_parses_in_pymavlink(self):
        out = subprocess.run([self.exe, "encode"], capture_output=True, text=True, check=True).stdout
        rx = mav.MAVLink(None)
        got = []
        for line in out.splitlines():
            name, hexs = line.split()
            msgs = rx.parse_buffer(bytes.fromhex(hexs)) or []
            self.assertEqual(len(msgs), 1, f"{name}: pymavlink rejected {hexs}")
            self.assertEqual(msgs[0].get_type(), name)
            got.append(msgs[0])
        hb, att, pos, arm, start = got
        self.assertEqual((hb.type, hb.system_status, hb.get_srcSystem()), (mav.MAV_TYPE_SUBMARINE, 4, 2))
        self.assertAlmostEqual(att.pitch, -0.25)
        self.assertAlmostEqual(att.yaw, 1.5)
        self.assertAlmostEqual(att.yawspeed, -0.2)
        self.assertEqual(att.time_boot_ms, 123456)
        self.assertEqual((pos.x, pos.y, pos.z, pos.vx, pos.vy), (-7.0, 8.0, 2.0, 0.5, -0.25))
        self.assertEqual((arm.command, arm.param1), (mav.MAV_CMD_COMPONENT_ARM_DISARM, 1.0))
        self.assertEqual(start.command, mav.MAV_CMD_MISSION_START)
        self.assertEqual(rx.total_receive_errors, 0)

    def test_what_the_board_sends_decodes_in_the_sim(self):
        tx = mav.MAVLink(None, srcSystem=1, srcComponent=1)
        h = math.radians(-30.0)
        pkts = [
            tx.servo_output_raw_encode(4000000, 0, 1180, 1600, 1350, 0, 0, 0, 0, 0),
            tx.position_target_local_ned_encode(1234, mav.MAV_FRAME_LOCAL_NED, 0x9C0, -6.5, 7.25, 2.5,
                                                0.5 * math.cos(h), 0.5 * math.sin(h), 0, 0, 0, 0, h, 0),
            tx.heartbeat_encode(mav.MAV_TYPE_SUBMARINE, mav.MAV_AUTOPILOT_GENERIC,
                                mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | mav.MAV_MODE_FLAG_SAFETY_ARMED, 5,
                                mav.MAV_STATE_ACTIVE),
            tx.named_value_int_encode(99, b"total", 9),
            tx.statustext_encode(mav.MAV_SEVERITY_INFO, b"FSM SURVEY 3/9"),
            tx.command_ack_encode(400, 0),
            tx.servo_output_raw_encode(1, 0, 0, 1500, 1500, 0, 0, 0, 0, 0),   # motor "no pulse"
        ]
        lines = "\n".join(p.pack(tx).hex() for p in pkts) + "\n"
        lines += "fd09000000010100000000000000000000000003ffff\n"                # bad CRC
        out = subprocess.run([self.exe, "decode"], input=lines, capture_output=True, text=True,
                             check=True).stdout.splitlines()
        self.assertEqual(out[0], "SERVO_OUTPUT_RAW 4000000 1180 1600 1350")
        t = out[1].split()
        self.assertEqual(t[0], "POSITION_TARGET_LOCAL_NED")
        self.assertEqual([float(v) for v in t[2:5]], [-6.5, 7.25, 2.5])
        self.assertAlmostEqual(float(t[8]), h, places=4)
        self.assertEqual(t[9:], ["2496", str(mav.MAV_FRAME_LOCAL_NED)])
        self.assertEqual(out[2], "HEARTBEAT sys=1 custom_mode=5 type=12 base_mode=129 status=4")
        self.assertEqual(out[3], "NAMED_VALUE_INT total 9")
        self.assertEqual(out[4], "STATUSTEXT 6 FSM SURVEY 3/9")
        self.assertEqual(out[5], "COMMAND_ACK 400 0")
        self.assertEqual(out[6], "SERVO_OUTPUT_RAW 1 0 1500 1500")
        self.assertTrue(out[7].startswith("NONE bad=1"))


if __name__ == "__main__":
    unittest.main()
