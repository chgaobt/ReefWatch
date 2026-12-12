# Board navigation: the KV260 drives the survey (2026-11)

> Newer mode: `CONTROL.md` - the board flies the AUV itself over MAVLink (state in, PWM out, a
> separate `reefwatch_control` process). This CSG2 waypoint mode stays as the fallback. The patch
> order is now a snake (both modes), not "nearest patch next".

The board decides where the AUV goes; Unreal flies it. This is a hardcoded **state machine**, not a
learned policy: a downward-looking camera covers an area best with a lawnmower (boustrophedon), so
the board splits the reef into patches and mows them one at a time.

It needs reply mode (`--reply`): the commands ride back to Unreal in the responses on the frame
socket, as a new TLV block. A client that does not ask for navigation gets the same bytes as before.

## States

```
IDLE ──(first posed request with NAV_DRIVE)──► DESCEND
DESCEND ──► PICK_PATCH ──► TRANSIT ──► SURVEY_PATCH ──► EVALUATE ──► PICK_PATCH ...
PICK_PATCH ──(no patch left)──► DONE
```

| state | command sent | ends when |
|---|---|---|
| `IDLE` | none | a posed request carries `NAV_DRIVE` |
| `DESCEND` | one waypoint: the drop point's x, y at survey altitude | Unreal acks it |
| `PICK_PATCH` | none (instant): the nearest patch not yet surveyed, measured from where the last command ended to that patch's nearest start corner | - |
| `TRANSIT` | a straight line to the chosen patch's start corner, one waypoint per `step_cm`, each at survey altitude over the reef below it | Unreal acks it |
| `SURVEY_PATCH` | the patch's lawnmower, starting at that corner | Unreal acks it |
| `EVALUATE` | none (instant): marks the patch done. **No decision logic yet** - the place a decision tree (coverage / bleaching re-pass) can go later | - |
| `DONE` | `end: true`, no waypoints | stays until a new mission |

The video checkpoints stay on the Unreal side: while one plays the pawn holds and the autopilot
pauses, so the board's command simply takes longer to finish.

## Geometry (board defaults, `--nav-*` flags)

* **Plot**: the health-map DEM grid (`data/healthmap/dem.npz`, 16 x 16 m, X -1050..550, Y -550..1050
  world cm), inset `--nav-inset-cm` 60 on every side -> 14.8 x 14.8 m.
* **Patches**: `--nav-patch-cm` 500 -> the plot is cut into ceil(14.8 / 5) = 3 x 3 equal patches of
  4.93 m. A patch whose DEM cells are less than 25 % observed reef (`count > 0`) is skipped.
* **Lawnmower in a patch**: legs along X, `--nav-spacing-cm` 120 apart, the first and last leg
  half a spacing inside the patch edge (so neighbouring patches join at the global 120 cm
  spacing), a waypoint every `--nav-step-cm` 150 along a leg. Started from the patch corner
  nearest the AUV, so any of the 4 corners can be the start.
* **Height**: every waypoint is `--nav-altitude-cm` 120 above `height_filled` of the DEM cell under
  it (the same rule as `data/survey/tabuhan_p1_lawnmower.json`), so the AUV terrain-follows with
  no trace-based altitude hold.
* **Speeds** sent with each command: survey 50 cm/s (`--nav-survey-speed`), transit and descend
  75 cm/s (`--nav-transit-speed`).
* Waypoints are **pawn** targets (what `AAUVPawn::SetAutopilotPath` takes). The board only knows
  the camera pose, which sits 72 cm ahead of the pawn; it uses it only for the drop point, where
  that offset does not matter. Arrival is never judged from the pose: Unreal acks it.

## Wire format

### Request (Unreal -> board): two additions to the CSG2 `flags` word

| bits | name | meaning |
|---|---|---|
| 6 | `NAV_DRIVE` (`1 << 6`) | Unreal is in board-driven mode: it flies the waypoints of `NAV_COMMAND` and wants one on every response |
| 16-23 | `NAV_DONE` (`(flags >> 16) & 0xFF`) | low 8 bits of the `seq` of the last command Unreal **finished** (reached its last waypoint). 0 = none yet |

Old servers ignore both. Unreal sets them only in board-driven mode.

### Response (board -> Unreal): block 10 `NAV_COMMAND`

UTF-8 JSON, one line, on **every** v2 response to a request with `NAV_DRIVE` once the mission has
started (from the first posed `NAV_DRIVE` request on). Sending the current command every time means
a lost or skipped response never loses a command. Unknown-block rule: older clients skip it.

```json
{"seq":7,"mission":1,"state":"SURVEY_PATCH","speed_cms":50.0,
 "waypoints":[[-990.0,-490.0,-372.4],[-840.0,-490.0,-368.1]],
 "patch":{"index":4,"ix":1,"iy":1,"bounds_cm":[-497.0,3.0,-4.0,497.0]},
 "patches_done":3,"patches_total":9,"end":false}
```

| key | type | meaning |
|---|---|---|
| `seq` | int | command number, increasing over the board's lifetime (never reused, never 0 mod 256, so `NAV_DONE` = 0 always means "none") |
| `mission` | int | mission number; a new one starts after each `RESET_MAP` |
| `state` | string | `DESCEND`, `TRANSIT`, `SURVEY_PATCH` or `DONE` |
| `speed_cms` | float | cruise speed for this command |
| `waypoints` | [[x, y, z], ...] | Unreal world cm, pawn targets, flown in order; empty for `DONE` |
| `patch` | object or null | the patch being transited to / surveyed: index (row-major, `iy * nx + ix`), grid cell, bounds `[x0, y0, x1, y1]` cm |
| `patches_done` / `patches_total` | int | progress, for the HUD |
| `end` | bool | true only for `DONE`: stop the autopilot, the survey is over |

### The handshake

1. Unreal starts a board-driven survey: requests carry `NAV_DRIVE | POSE_VALID`, plus the usual
   sticky `RESET_MAP` (fresh map).
2. The board's first posed `NAV_DRIVE` request of a mission starts it: `DESCEND`, `seq` = next.
3. Unreal sees a `seq` it is not flying -> `SetAutopilotPath(waypoints, {}, speed_cms)` and flies it
   (survey pitch on, altitude hold off: the z values already follow the reef).
4. On the last waypoint Unreal puts `seq & 0xFF` in `NAV_DONE` on every request from then on.
5. The board sees `NAV_DONE` equal to its current command -> next state, new `seq` -> step 3.
6. `DONE`: Unreal stops the autopilot and ends the survey as an `-autosurvey` run ends.

A `RESET_MAP` rising edge (`reset_gen` up) ends the current mission: the board goes back to `IDLE`
and the next posed `NAV_DRIVE` request starts mission + 1 from the AUV's new position. The mission
lives in the board program, not the connection, so a reconnect continues it.

`SERVER_INFO` gains `"nav": true` when the board can drive (reply mode with a DEM). Unreal should
not enter board-driven mode against a server that does not say so.

## Unreal side (to build)

* `-boardnav` (and a start-screen entry): connect normally (not `-sendonly`), wait for
  `SERVER_INFO.nav`, drop the AUV at a random point of the plot (`-drop=random[:seed]`), send
  `RESET_MAP`, then fly what the board says. HUD: `BOARD NAV  SURVEY_PATCH  4/9  seq 7`.
* No command within 10 s of starting: HUD "waiting for board navigation", keep holding.
* Video checkpoints: `K` works as always; automatic checkpoints are off in this mode for now (their
  placement uses the built-in route's length, which a board-driven survey does not have).

## Not in this version

* Decision logic in `EVALUATE` (re-pass on low coverage, densify where bleaching is found).
* Obstacle avoidance: none is needed over a DEM-following route on this plot.
* One-way (`-sendonly`) operation: the board cannot steer without replies.
