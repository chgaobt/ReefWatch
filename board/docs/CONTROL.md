# Board control: the KV260 flies the AUV over MAVLink (2026-12)

The board runs two programs side by side, on two links over the same Ethernet cable:

| program | link | job |
|---|---|---|
| `reefwatch_board` (vision) | CSG2, TCP 5556, ~10 Hz | frames + camera pose in, DPU masks + health map out (`PROTOCOL.md`) |
| `reefwatch_control` (movement) | MAVLink 2, UDP 14550, 50 Hz | vehicle state in, pulse widths out: to the FPGA's PWM block **and** back to Unreal, so the chassis and the sim move alike |

They are separate **processes**, not threads: Python runs one thread at a time per process, so
the image work in the vision program could otherwise delay a control tick. As processes, Linux
puts them on different cores of the KV260's four Cortex-A53s, and a crash in one does not take
the other down. Movement does not need anything from vision today (see "EVALUATE" below).

The older mode stays: `reefwatch_board --reply` still sends `NAV_COMMAND` waypoints on CSG2 and
Unreal flies them itself (`NAVIGATION.md`). Both modes share the survey geometry
(`reefwatch_board/nav.py`, `SurveyGrid`).

## Running it

```sh
pip install pymavlink                         # once, on the board (and the PC). The board has no
                                              # internet: on the PC, `pip download pymavlink fastcrc lxml
                                              # --platform manylinux2014_aarch64 --python-version 3.10
                                              # --only-binary=:all: -d wheels`, copy, then
                                              # `pip install --user --no-index --find-links wheels pymavlink`
cd board
python3 -m reefwatch_control                  # PWM output: log only
sudo xmutil loadapp reefwatch_dpu             # once per boot: the PL app with the PWM timers
sudo python3 -m reefwatch_control --pwm fpga   # AXI Timer PWM: ESC pin 1, pan pin 3, tilt pin 5
                                              # (pymavlink must be installed system-wide for root: on the
                                              #  KV260 since 2026-12-07, from the aarch64 wheels, no internet)
python3 -m reefwatch_control --print-fsm      # the state machine as a Mermaid diagram
python3 -m unittest tests.test_control -v
```

Without Unreal, `tools/fake_vehicle.py` plays the vehicle: it sends the state at 50 Hz, arms and
starts. `--fly physics` obeys the pulses through `tools/auv_plant.py` (Unreal's AUV physics in
Python), in real time, so this is the controller flying the survey exactly as it would fly the
Unreal vehicle (about 10 minutes for the 3x3 plot). `--fly cheat` ignores the pulses and moves
itself toward the board's aim point (a fast check of the FSM and the link):

```sh
python3 -m reefwatch_control --port 14550 &
python3 tools/fake_vehicle.py --board 127.0.0.1 --fly physics --seconds 900
python3 tools/fake_vehicle.py --board 127.0.0.1 --fly cheat --speedup 25
```

Every second the control process prints and appends to `<out>/control.jsonl` (default
`board/out/control_<date>_<time>/`): FSM state, progress, state age, pulses and the loop timing.

## Inside the control process

```
MAVLink reader thread                      control loop thread (fixed 50 Hz, --rate)
  LOCAL_POSITION_NED + ATTITUDE              1. apply queued commands: arm / disarm / start
     -> Latest.put(VehicleState) ----------> 2. Latest.get() -> (newest state, its age)
  COMMAND_LONG -> command queue -----------> 3. Mission.tick(state, age)      fsm.py
                                             4. Guidance setpoint             guidance.py
                                             5. Controller.update(...)        controller.py
                                             6. clamp -> PWM output           pwm.py
                                             7. SERVO_OUTPUT_RAW + aim point back to the vehicle
```

* `Latest` (`state.py`) holds one value, always the newest. Unlike the vision side's frame slot,
  the loop **reads** it every tick (it is never taken), and its age is the watchdog's input. A
  lock guards the two assignments.
* The FSM, guidance and controller only ever run on the loop thread: no locks between them.
* The loop runs on its own clock, not the vehicle's. That is how the real vehicle will run (sensors
  arrive when they arrive), so timing problems show up in the sim instead of being hidden.

## The link (MAVLink 2 over UDP)

| direction | message | content |
|---|---|---|
| vehicle -> board | `LOCAL_POSITION_NED` | position, velocity (vehicle origin, not the camera) |
| vehicle -> board | `ATTITUDE` | roll, pitch, yaw + rates |
| vehicle -> board | `COMMAND_LONG` | `MAV_CMD_COMPONENT_ARM_DISARM` (param1 1 / 0), `MAV_CMD_MISSION_START` |
| board -> vehicle | `SERVO_OUTPUT_RAW` | every tick: servo1 = motor, servo2 = pan, servo3 = tilt, pulse width in us (0 = no pulse) |
| board -> vehicle | `POSITION_TARGET_LOCAL_NED` | in moving states: the guidance aim point, heading, commanded velocity |
| board -> vehicle | `HEARTBEAT` | 1 Hz: `MAV_TYPE_SUBMARINE`, armed flag, `custom_mode` = FSM state number |
| board -> vehicle | `NAMED_VALUE_INT` | 1 Hz: `patch`, `done`, `total` (for the HUD) |
| board -> vehicle | `STATUSTEXT` | every FSM transition: `FSM <STATE> <done>/<total>` |
| board -> vehicle | `COMMAND_ACK` | to every `COMMAND_LONG` |

FSM state numbers: 0 DISARMED, 1 IDLE, 2 DESCEND, 3 PICK_PATCH, 4 TRANSIT, 5 SURVEY, 6 EVALUATE,
7 DONE, 8 FAILSAFE.

**Frames.** MAVLink local NED is metres, x north, y east, z down. Unreal is cm, +X, +Y right, +Z up.
They map as north = X, east = Y, down = -Z: `ned = (X / 100, Y / 100, -Z / 100)`. Yaw turns the
same way in both (X toward Y); MAVLink carries radians. The board answers whichever address sent
the last packet. UDP on purpose: a lost state or command is replaced 20 ms later, and nothing
waits behind it.

## The mission FSM (`reefwatch_control/fsm.py`)

Every state is a member of `S`; every allowed change is one row of `TRANSITIONS`; `Mission.tick()`
is the only place that fires them. `--print-fsm` prints:

```mermaid
stateDiagram-v2
    [*] --> DISARMED
    DISARMED --> IDLE: armed
    FAILSAFE --> IDLE: armed
    IDLE --> DESCEND: start
    DONE --> DESCEND: start
    DESCEND --> PICK_PATCH: path_done
    PICK_PATCH --> TRANSIT: patch
    PICK_PATCH --> SURVEY: at_patch
    PICK_PATCH --> DONE: no_patch
    TRANSIT --> SURVEY: path_done
    SURVEY --> EVALUATE: path_done
    EVALUATE --> PICK_PATCH: evaluated
    note right of FAILSAFE: link_lost from DESCEND, DONE, EVALUATE, IDLE, PICK_PATCH, SURVEY, TRANSIT
    note left of DISARMED: disarm from every state
```

| state | on entry | leaves on |
|---|---|---|
| `DISARMED` | nothing to fly; pulses neutral. A disarm also **ends** the mission (FAILSAFE only pauses it) | `armed`: ARM received and a fresh vehicle state |
| `IDLE` | nothing to fly; pulses neutral | `start`: MISSION_START (a new mission, or resumes one cut short by FAILSAFE) |
| `DESCEND` | one waypoint: here, at survey altitude | `path_done` |
| `PICK_PATCH` (instant) | the next patch of the snake not yet done; its start corner chosen with one patch of look-ahead | `patch` (transit needed), `at_patch` (already there), `no_patch` |
| `TRANSIT` | a straight line to the patch's start corner | `path_done` |
| `SURVEY` | the patch's lawnmower | `path_done` |
| `EVALUATE` (instant) | marks the patch done | `evaluated` |
| `DONE` | nothing to fly; pulses neutral | `start`: a new mission |
| `FAILSAFE` | disarms; pulses neutral | `armed` (re-arm with a fresh state) -> `IDLE` |

* **Patch order**: a snake. Start at the grid corner nearest the AUV, run along that row (X, the
  lawnmower legs' direction), step to the next row, come back. Consecutive patches are always
  neighbours; on the demo DEM from the default drop, 6 of the 8 patch changes need no transit.
* **The controller only drives** in `DESCEND`, `TRANSIT` and `SURVEY` with the vehicle armed;
  every other state sends the neutral pulses.
* **A `start` counts on the tick it arrives only**, so a vehicle repeating MISSION_START cannot
  restart a running or finished survey.
* **`EVALUATE` is where vision decisions go later** (re-fly a patch the map shows as poorly
  covered, fly tighter legs where bleaching was found). That needs the vision program to answer
  "coverage of patch N"; not built.
* **`DESCEND` straight down** does not suit one vectored thruster (it cannot steer without forward
  thrust). Kept simple for now; a glide or spiral descent replaces it once the vehicle model exists.

## Guidance (`guidance.py`)

Line-of-sight path following, the usual choice for an underactuated vehicle: on the current leg
(previous waypoint -> current waypoint), aim at the point `--lookahead-cm` (100) ahead of the
AUV's projection onto the leg; depth is interpolated along the leg. A waypoint is reached within
`--accept-cm` (70, 3D), or once the AUV has gone past the end of its leg within twice that
(a vehicle that cannot turn on the spot would otherwise circle a waypoint inside its turning
circle; vertical legs, i.e. DESCEND, must still be hit). After the last one the path is done.
Output per tick: heading, depth, speed, the aim point, the cross-track error.

## Controller (`controller.py`)

`Controller.update(state, setpoint, dt) -> Pulses`, once per tick while armed and moving;
`reset()` on every other tick. No I/O, no clock: its whole memory is two integrators and a thrust
estimate, so it can be rewritten in C later (e.g. on the KV260's Cortex-R5F cores).

One thruster at the tail, aimed by two servos. A turned thruster makes a torque
arm x thrust x sin(angle), so each axis is a cascade that ends in a torque, and the torque is
**divided by the thrust** to get the servo angle, which keeps the steering the same at any speed:

| output | cascade |
|---|---|
| pan | heading error -> yaw rate demand (2 /s, max 45 deg/s) -> yaw torque (+ the hull's damping) -> `asin(torque / (arm x thrust))` |
| tilt | depth error -> climb rate demand (0.6 /s, max 30 cm/s) -> pitch demand (max 35 deg; feed-forward from the forward speed + PI on the climb rate) -> pitch rate -> pitch torque (+ the righting moment) -> angle |
| motor | thrust = hull drag at the commanded speed + PI on the speed error, divided by the share still pointing forward, >= 0.6 N (no thrust, no steering), capped at `--motor-max-us`; -> pulse through the ESC curve: thrust ~ throttle^2, motor starts at `--motor-start-us` 1008 |

Signs as in the sim: pan above 1500 turns the AUV **right**, tilt above 1500 pitches the nose
**up**; `pan_sign` / `tilt_sign` flip them for the chassis. Servos: 10 us per degree (bench),
deflection limited to 50 deg (the sim's limit; the gimbal's is not known yet).

The vehicle model (thrust curve, drag, arm, inertia, damping) is the sim's hull; the gains were
tuned on `tools/auv_plant.py`. On the sim physics it flies the whole 3x3 survey in about 600 s:
depth within ~10 cm RMS once a leg settles, cross-track ~20 cm RMS on 120 cm legs. It still
finishes the survey with thrust x0.6 / x1.5, drag x0.6 / x1.5, inertia x1.5, a 0.5 m arm, a slow
motor, slow servos or a 35 deg gimbal limit. Speed is NOT reduced in turns: with this hull's
rotational damping a slower vehicle turns wider. The real chassis has no in-water data: retune
there (thrust curve, drag) before trusting the numbers.

## PWM output and safety (`pwm.py`)

* `--pwm log` (default): logs every change. `--pwm fpga`: one **Xilinx AXI Timer in PWM mode per
  channel**, written through `/dev/mem` (root), in the PL app `reefwatch_dpu` (199.998 MHz):

  | channel | AXI Timer base | PMOD J2 pin | position on the socket | FPGA pin |
  |---|---|---|---|---|
  | motor (ESC) | `0x80010000` | **1** | top row, 1st from the right | H12 |
  | pan servo | `0x80020000` | **3** | top row, 2nd from the right | E10 |
  | tilt servo | `0x80030000` | **5** | top row, 3rd from the right | D10 |
  | ground | | 9, 10 | top / bottom row, 5th from the right | |

  J2's pins are numbered **vertically**: looking at the side-facing socket, pin 1 is top right,
  pin 2 the one below it, pin 3 top row 2nd from the right, and so on. All three outputs are on
  the top row, and **the bottom row carries no signal** in this build (only ground and 3.3 V).
  Positions were checked on a scope on 2026-12-02 and with the servos on 2026-12-06 (`pwm_bench/` next
  to this repo). Older notes (and the build README, which says tilt = "pin 7 / B10") counted the top
  row 1-2-3 and are wrong for wiring. `--pwm-bases` defaults to all three; give one base
  per channel in motor,pan,tilt order, an empty entry skips that channel (`0x80010000,,` = motor
  only). Timer 0 holds the period, timer 1 the high time, each as counts - 2, down-counting with
  auto-reload; the write sequence is `pwm_bench/pwmctl.py`'s (`0x12` -> `0x216` -> `0x616` to
  start, period/high reloaded in place while running, `TCSR = 0` = stopped, pin low).
  `tests/test_control.py` checks it (period 3999958, 1.5 ms -> 299995).
* **The PL app must be loaded first.** Reading or writing a PL address with no design behind it
  stalls the AXI bus and freezes the whole board (power cycle needed). `--pwm fpga` therefore
  checks `/sys/firmware/devicetree/base/axi/` for a `...@80010000` (etc.) entry for every channel
  and refuses to start, without opening `/dev/mem`, if one is missing.
* Every pulse is clamped **per channel** before any output; 0 stays 0 (no pulse):

  | channel | flags | default | why |
  |---|---|---|---|
  | motor | `--motor-min-us` / `--motor-max-us` | 1000 / **1600** | 1000 = ESC stop; 1600 = the controller's throttle cap, a software choice, not measured (full throttle is 2000; the motor has only been run to ~1050 us on its own) |
  | pan | `--pan-min-us` / `--pan-max-us` | 900 / 2100 | Hitec HS-422: 900..2100 us = +/-60 deg |
  | tilt | `--tilt-min-us` / `--tilt-max-us` | 900 / 2100 | same servo; narrow both to the gimbal's mechanical limits once measured |

* **Slower real motor** (`--motor-hw-max-us`, off by default): the controller and Unreal keep the
  1600 cap; only the FPGA's motor pulse is scaled, 1008..1600 -> 1008..hw_max (stop and start
  unchanged, servos untouched), so the sim flies as fast as before while the bench propeller turns
  slower. **Bench setting chosen 2026-12-07: 1300** (1600 was too fast for the hand-held,
  unclamped motor), tested in a full run (sim to 1600, the pin never above 1300):

  ```sh
  sudo python3 -m reefwatch_control --pwm fpga --host :: --motor-hw-max-us 1300
  ```

* **Neutral**: servos 1500 us (`--pan-neutral-us`, `--tilt-neutral-us`); motor **1000 us**
  (`--motor-neutral-us`), the stop pulse of the one-way ReadyToSky 30A. Sending a valid stop pulse
  whenever the vehicle must not move is also what lets the ESC arm (it never arms on "no pulse").
  Each neutral must lie inside its channel's range, or the program refuses to start.

Safety layers. Run long sessions in `tmux` (a dropped SSH then does not stop the run); in a plain
SSH window, closing it stops the run on neutral. Under `nohup` SIGHUP stays ignored (keeps running).


| layer | catches | status |
|---|---|---|
| FSM watchdog: no vehicle state for `--watchdog-s` (0.2 s) while armed -> `FAILSAFE`, disarmed | Unreal stalls, cable out, UDP lost | done |
| non-finite numbers (NaN / inf) in a vehicle state: dropped by the link (counted as `nonfinite`), so the watchdog sees a missing state; the controller returns neutral if one gets through | a broken sensor or packet (unchecked, min/max clamps turned NaN into full deflection and the 1600 us cap) | done 2026-12-07 |
| neutral pulses on any exit of the loop (exception, Ctrl+C, SIGTERM, **SIGHUP** = the SSH window closed) | the program stopping | done (SIGHUP 2026-12-07) |
| guard process (`guard.py`, `--pwm fpga` only, `--no-guard` to skip): its own session, one heartbeat byte per tick; pipe closed without a clean "quit" -> neutral; no tick for `--guard-timeout-s` (1 s) -> kill -9 the control process, neutral. If the guard dies, the control process stops | kill -9, OOM killer, interpreter crash, a hung loop | done; **tested on the board 2026-12-07** (below) |
| **PWM block timeout (FPGA)**: no register write for ~300 ms -> no pulse | everything above, incl. the guard killed too, a hung Linux | **TODO in Vivado**: a counter reset by each register write. **Required before a prop-on or wet run** |
| physical kill switch on the motor / ESC power | everything | for the bench demo |

Board test 2026-12-07 (`reefwatch_dpu` loaded, nothing on the pins, timers read back with
`pwm_bench/pwmctl.py read all`; the physics fake vehicle flying on the board):

| test | result |
|---|---|
| flight, `--pwm fpga` | DESCEND -> TRANSIT -> SURVEY; registers = the commanded pulses (e.g. 1600/1000/1838 commanded, 1600/1000/1840 read a tick later); vehicle silent -> FAILSAFE after 0.22 s, 1000/1500/1500; tick late avg 0.17 ms, worst 0.63 ms over 3750 ticks |
| clean exit (`--exit-after`) | neutral written, guard "clean exit" |
| `kill -9` mid-flight (at 1554/1208/1682) | guard: neutral within 1 s |
| `kill -STOP` (hang) | 0.5 s: still the last pulses; 2 s: guard killed it, neutral |
| `kill -HUP` (SSH window closed) | stopped itself within 0.5 s on neutral, guard "clean exit" |

## Timing check on the KV260

Run the vision program busy (Unreal streaming, or `tools/replay_stream.py`), then:

```sh
python3 -m reefwatch_control &                      # on the board
python3 tools/fake_vehicle.py --board <board ip> --fly hold --seconds 60    # on the PC
```

The control process's status line shows how late each tick started (`tick late avg / p99 / max`);
the fake vehicle shows the interval between the `SERVO_OUTPUT_RAW` it receives. Target: p99 within
a few ms of 20 ms. If the board misses it: `taskset -c 3 chrt -f 50 python3 -m reefwatch_control`
gives the loop its own core at real-time priority. (On Windows the loop's "late" numbers are the
15.6 ms system timer, not the loop.)

**Measured on the KV260 (2026-12-01)**, control process + fake vehicle (`--fly cheat`) on the board
over localhost, 30 s each; "loaded" = 3 CPU-bound Python processes + a numpy matmul loop, all four
cores busy:

| | ticks/s | tick start late, avg | worst tick | SERVO_OUTPUT_RAW interval p99 |
|---|---|---|---|---|
| idle | 50.0 | 0.12 ms | 0.28 ms | 20.19 ms |
| all cores loaded | 50.0 | 0.20 ms | 3.38 ms | 20.08 ms |

The first run showed a 25-75 ms stall at every patch change: `Plot.cell_index` used `np.clip` on
scalars (~0.2 ms a call on the A53, ~1000 calls to plan a patch). Plain Python min/max fixed it;
the slowest FSM tick (planning the next patch) is now 6.8 ms on the board.

## Unreal side (`ReefWatchSim`, built 2026-12-02)

The sim is the vehicle. `UMavlinkDriveComponent` (`unreal/.../MavlinkDriveComponent.*`) on the
AUV pawn holds the UDP link; `MavlinkLite.h` packs / parses the nine messages above by hand
(checked byte for byte against pymavlink: `python -m unittest tools.tests.test_mavlite` in
ReefWatchSim, compiles it with MSVC, no Unreal needed).

```bat
rem 1. the board's control process (on the board, or on the PC for a test without the board)
python3 -m reefwatch_control --host ::            rem "::" = IPv6 + IPv4
rem 2. the sim, flying for it
UnrealEditor.exe <ReefWatchSim.uproject> /Game/Maps/LVL_ReefWatch_AUV -game -mavnav ^
    -mavlink=127.0.0.1:14550 -mavdrive=cheat -drop=random:7 [-autosurveyquit] [-autosurveylimit=SEC]
```

* `-mavlink=HOST[:PORT]`: the board. IPv6 in brackets, with the PC's interface zone:
  `-mavlink=[fe80::9095:ace1:8d54:d22f%21]:14550` reaches the board on its link-local address,
  so **no IPv4 / sudo is needed on the board** (the sim switches Unreal's `net.DisableIPv6` off for
  it). The zone (`%21`) is the PC's USB-Ethernet interface index (`Get-NetAdapter`); it can change
  when the adapter is replugged.
* `-mavnav` (console: `MavNav`): waits for the splats and the board's heartbeat (the vision server
  is not needed), drops the AUV (`-drop=`), resets the health map, then **disarm** (= a new
  mission, the board forgets an unfinished one), **arm**, **start**, and flies until the board
  reports `DONE` (then it disarms the board again). After a `FAILSAFE` it re-arms and the board
  resumes the same mission. The HUD shows the board's state, progress and the pulses.
* `-mavdrive=cheat` (default): the AUV flies at the board's line-of-sight aim point
  (`POSITION_TARGET_LOCAL_NED`) at its speed; the pulses only animate the thruster. Runs the
  mission FSM + guidance end to end before a controller exists.
* `-mavdrive=physics`: the pulses **are** the input. ESC: no pulse or under the deadband (1008
  us, bench 2026-12-06) = off, thrust = 20 N x throttle^2 with a 0.15 s spin-up; servos: +/-50 deg
  at 1000/2000 us (10 us per degree, bench), 300 deg/s. One thruster 0.70 m behind the centre of mass, 15 kg hull, quadratic + linear drag
  (high sideways), a pitch-righting moment, roll held at 0, integrated at 200 Hz whatever the
  frame rate. **Sign convention for the controller: pan above 1500 us turns RIGHT (+yaw), tilt
  above 1500 us pitches the nose UP.** All of these are sim choices on the component (Details
  panel), to be replaced by the bench calibration; the A2212 is an air motor, so the in-water
  thrust (20 N) is invented to give ~1.4 m/s top speed.
* The vehicle flies level; the perception camera looks down from a fixed mount at the survey pitch
  (-60 deg). The vision link (CSG2) keeps running beside it.
* The vehicle state goes out from its own thread at 50 Hz with the newest pose of the game thread,
  so a rendering hitch (the reef streams 28 M splats) does not trip the board's 0.2 s watchdog;
  it goes quiet if the game thread publishes nothing for 2 s (a real hang -> the board fails safe).

**Tested 2026-12-02 on the PC (control process on the PC, no board)**, survey with
`--nav-patch-cm 800 --nav-spacing-cm 300 --nav-survey-speed 150 --nav-transit-speed 200`:

| run | result |
|---|---|
| cheat, IPv4 loopback | 4/4 patches, `DONE` after 84 s, 0 failsafes, 0 bad packets |
| cheat, IPv6 link-local with zone | 4/4, `DONE` after 82 s, 0 failsafes |
| physics, `tools/pulse_board.py` (scripted pulses, checks the response) | all 5 phases pass: neutral holds; 1500 us straight 56 cm/s; pan 1800 turns right 84 deg in 6 s; tilt 1800 pitches up 19 deg and climbs; no pulse coasts to a stop |

Those physics numbers are from the sim's values at the time (motor deadband 1060 us, servos
+/-30 deg at +/-500 us). With the bench values since 2026-12-06 (1008 us, +/-50 deg) the same
phases should give, from `tools/auv_plant.py` (which reproduces the 2026-12-02 numbers above with
the old values): straight **60 cm/s** after 6 s (61 steady), turn right **~141 deg** in 6 s, nose
up **~36 deg** and +45 cm. Not re-run in Unreal yet; `pulse_board.py`'s pass checks still hold.

Found and fixed on the way: the random drop landed above the water (a static mesh at z = 0
blocks the drop trace; drops now stay under `DropMaxZ` -60 cm); the sim sending from the game
thread tripped the watchdog ~3 times a minute (now its own thread: 0); the board's MAVLink reader
died when a previous sim's port closed (Windows ICMP "port unreachable" on `recvfrom`), so a
restarted sim was never heard (now ignored; `TestLinkSurvivesVehicleRestart`).

`tools/pulse_board.py` replaces the control process for that physics check:
`python tools/pulse_board.py --port 14560`, then the sim with `-mavlink=127.0.0.1:14560
-mavdrive=physics -mavnav -autosurveyquit`.
