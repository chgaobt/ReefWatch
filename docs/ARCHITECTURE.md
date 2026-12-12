# ReefWatchSim architecture: the Unreal side

The simulator is one UE 5.8 project, `unreal/ReefWatchSim/ReefWatchSim.uproject`, with one C++
runtime module, `ReefWatchSim`. It flies an AUV over the Gaussian-splat Tabuhan P1 reef, streams
its camera to a detection server over TCP (CSG2, port 5556, see `docs/PROTOCOL.md`) and draws
what comes back: a class mask and a running 2.5D reef-health map. The detection server is
`runtime/` today and the Kria KV260 later (`docs/FPGA_INTERFACE.md`). Nothing on the Unreal side
depends on which one answers.

## Run it

```
tools\link_external.bat      once, and again whenever tools\paths.env changes
tools\build_unreal.bat       build the editor target (editor closed)
tools\start_server.bat       detection server; wait for "READY on 127.0.0.1:5556"
tools\run_sim.bat            standalone game on /Game/Maps/LVL_ReefWatch_AUV
tools\check_unreal.bat       optional headless check (map, classes, references, tile paths)
```

The game: `tools\play.bat` (the desktop shortcut) starts the server with `--record
out\sessions\<date_time>`, waits for READY, starts the simulator fullscreen on the start-screen
map (`/Engine/Maps/Entry?game=/Script/ReefWatchSim.ReefWatchMenuGameMode`), and stops the server
(ready file deleted, then it waits for the process) when the game exits. See "Game flow" below.

Or in one command: `tools\run_demo.bat` starts the server in its own window, waits for READY
and launches the simulator. `tools\run_demo.bat autosurvey` flies the whole survey unattended,
saves the health map to `out\survey_<date>_<time>\`, quits and stops the server.
`tools\run_demo.bat r18` uses the lighter ResNet-18 model.

Use `-game` standalone (what `run_sim.bat` does), not PIE. The reef is about 2.75 GB of splats.
PIE would hold a second copy, but the module unloads the editor's copy automatically while PIE
runs (see `ReefWatchSim.cpp` below). Run one Unreal process at a time on the 8 GB GPU.

Controls: W/S/A/D or the arrow keys move, Q/E or PgDn/PgUp change depth, the mouse turns and
pitches, Left/Right arrows yaw, Shift boosts, Ctrl slows. C or V switches between the perception
and chase cameras. M cycles the five HUD modes, L toggles the headlight and P toggles the
survey autopilot. K plays a video checkpoint on demand (K again ends it). H toggles the minimap, N resets the health map and B toggles the world health overlay.
Tab opens the full health map and Esc the pause menu (`AUV_HealthMapView`, `AUV_Menu`).
The mappings are in `Config/DefaultInput.ini`. The water look (Training-matched, Tabuhan, Clear, Off) is a
choice on the Settings page, or `-water=<key>` for one run (see "Water look" below). So is the
**detection display** (Synced, Real time, Real time + motion comp.), or `-detectmode=<key>` for one
run (see "Detection display" below).

## Classes (`Source/ReefWatchSim/`)

| class | file | role |
|---|---|---|
| `FReefWatchSimGameModule` | `ReefWatchSim.cpp/.h` | Primary game module. Declares `LogCoralAUV`. Editor-only **PIE VRAM guard**: on `PreBeginPIE` it caches the editor world's `ALCCActorBase` actors and their load paths. Once the PIE copy reports loaded (or after 14 s), it `UnLoad()`s the editor copy. On `EndPIE` it `Load()`s it back. Kill switch: `r.CoralAUV.AutoPIEVram 0`. This does nothing in `-game`. |
| `AAUVGameMode` | `AUVGameMode.*` | The map's World Settings override. Sets pawn `AAUVPawn`, HUD `AAUVHUD` and controller `AAUVPlayerController` (menus). Always prefers a placed `PlayerStart` (name contains `PlayerStart_Reef`) over PIE's temporary start, and restores the start's **pitch** (-23 deg), which `AGameModeBase` drops. Spawns or finds the `AHealthMapOverlayActor` and hides it from the AUV's capture. |
| `AAUVPawn` | `AUVPawn.*` | The AUV, a neutrally buoyant inertial 6-DoF pawn. Root: a query-only 35 cm sphere that blocks `WorldStatic` (the `Proxy_Collision` heightfield) and ignores `WorldDynamic` (the marine-snow HISM). Hull built from engine primitives. **PerceptionCamera** (78 deg H-FOV, at +72/0/+8 cm) with **SegCapture** (`USceneCaptureComponent2D`, same transform, `SCS_FinalColorLDR`, `bAlwaysPersistRenderingState` so the underwater post-process applies). Also a chase camera on a spring arm, a headlight and the `ULiveSegComponent`. Manual exposure post-process on every camera. **Autopilot:** flies `AutopilotWaypoints` with a survey profile (pitch -60 deg, 1.2 m above the reef, 50 cm/s). With no route set, P or `-autosurvey` builds the **survey route** itself (`BuildSurveyRoute`, see "Survey autopilot" below); `SetAutopilotPath` still replaces it from Blueprint. |
| `ULiveSegComponent` | `LiveSegComponent.*` | Drives SegCapture at `CaptureHz` (10 Hz, or 2 Hz while disconnected). Reads frames back through a 3-slot `FRHIGPUTextureReadback` pool on the render thread, so the game thread never blocks. Converts BGRA to RGB8 and stamps each frame with the **capture-time** pose (SegCapture location, rotation, FOV, world time). Hands frames to `FSegNetClient`. On the game thread it uploads the returned mask to `SegTexture`, parses `MAP_METRICS` JSON into `FAUVMapMetrics`, decodes `MINIMAP_PNG` into `MinimapTexture`, and tracks `bOnline`, latency, E2E age and dropped frames. `ResetMap()` queues a sticky `RESET_MAP`. `bCaptureEnabled` (runtime gate, default true) stops captures while the menus are up. `bWantCameraTexture` (set by the HUD while screen A shows) makes the readback also keep each frame as BGRA and upload it to `CameraTexture` (sRGB, 640x360): no extra render, one 0.9 MB copy + upload per captured frame, and it shows the frame at the right gamma (the RTF_RGBA8 render target drawn directly is one gamma too bright). **Send-only** (`bSendOnly`, `-sendonly`, with `-segserver=<ip>` / `-segport=<n>`): no results are pumped; `bOnline` = connected, `FramesSent` / `SentFps` count what went out (`docs/FPGA_INTERFACE.md`). |
| `FSegNetClient` | `SegNetClient.*` | Worker thread that owns the TCP socket and speaks CSG2 (falls back to CSEG v1 only if the server closes on CSG2 and never answered one; it re-probes every 10 s). Keeps a single request in flight: a newer frame replaces an unsent one but inherits its minimap and reset flags. Reconnect backoff runs from 0.5 s, doubling, to 5 s. Response timeout is 2 s. Walks the TLV blocks and skips unknown ones. The byte layout is the contract in `docs/PROTOCOL.md` and was not changed by the port. In send-only mode (`SetSendOnly`) it writes the same request bytes and reads nothing; a reset counts as delivered once it is written. |
| `UCheckpointVideoComponent` | `CheckpointVideoComponent.*` | On the pawn. **Video checkpoints** on the survey (see "Video checkpoints" below): places `-checkpoints=N` stops by route progress when a survey starts (`PlanSurvey`), plays a clip from `data/checkpoint_clips/manifest.json` at its own fps through `ULiveSegComponent::SubmitClipFrame` while the pawn holds station, accumulates the replies, logs `CHECKPOINT_SUMMARY` and writes `checkpoints.json`. K = `TriggerOnDemand`. |
| `AAUVHUD` | `AUVHUD.*` | Canvas HUD (no UMG). Five modes: mask PIP, overlay PIP, full-screen mask, split, and status only. A status line shows seg fps, inference ms, E2E ms, speed, depth, keys and frame timings. Below it, a class legend and fraction bar. **Bottom-left minimap** draws `MinimapTexture` opaque, with surveyed and bleached area, coverage and GT IoU when the server has `--gt`. An OFFLINE box appears when there is no server. In send-only mode a STREAMING box (`host:port`, fps sent, frames sent/dropped) replaces the mask, and the class bars and minimap are hidden; an `AUVPERF_SEND` log line joins `AUVPERF`. **Screens** layout (the game default after the start screen, first in the M cycle): screen A = `ULiveSegComponent::CameraTexture` (the frames sent to the model), screen B = the mask with legend and class bar, each placed by `FReefWatchSettings` (corner, size, opacity; screens in one corner stack), a compact status plate, the inset stacked above a bottom-left screen. Tab draws the full health map. While `AAUVPlayerController` shows the start or loading page the HUD draws nothing except, behind Settings, a preview of the two screens. Palette (must match the server): LIVE (0,200,80), BLEACHED (255,255,255), DEGRADED (200,60,40), OTHER (60,60,200). |
| `AAUVPlayerController` | `AUVPlayerController.*` | The game flow: start screen, loading page, playing, pause menu, settings. Owns the Slate menu (`SRWMenu`) and the input mode (UI-only + cursor while a menu is up). Gates capture with `ULiveSegComponent::bCaptureEnabled`, so nothing is sent to the server (or recorded) before Start. In the menu map, Start / Auto Survey open the reef map with `?rwstart=free|survey` behind the MoviePlayer loading screen (`SRWLoadingSplash`); the reef map then keeps a loading page until every `ALCCActorBase` reports `CheckIfLoaded()` (max 120 s). Opened directly without flags, the reef map shows the same start screen in place. `-autosurvey`, `-sendonly`, `-nomenu`, `-boardnav`, `-mavnav` skip all of it. "Main menu" never leaves the reef map (switching levels with the splats resident crashes LCC4Unreal); it resets the AUV and shows the start screen in place. Console: `RWMenu start|survey|settings|back|pause|resume|main|map|quit`. |
| `AReefWatchMenuGameMode` | `ReefWatchMenuGameMode.*` | The start-screen map's game mode (no pawn, HUD for the settings preview, 60 fps cap). |
| `SRWMenu`, `SRWLoadingSplash` | `ReefWatchMenu.*` | Slate widgets built in C++ (no UMG assets): start page (Start, Auto Survey, Settings, Quit), loading page (tile progress, server state), pause page (buttons + controls table), settings page (per screen: on/off, corner, size, opacity; health-map inset; **water look**: four buttons, applied live; reset). The splash runs on the loading thread and touches no UObjects. |
| `FReefWatchSettings` | `ReefWatchSettings.*` | The player's choices, one process-wide instance, `Saved/ReefWatchSettings.json` (screen A camera / screen B mask: enabled, corner, size = fraction of screen width, opacity; health-map inset; `water` preset key, default `training`). |
| `FReefWatchWater` | `ReefWatchWater.*` | The **water-look presets** and their runtime switch. Reads `data/water/water_presets.json` at startup (built-in copy `ReefWatchWaterBuiltin.inl` if missing). `Apply(world, key)` writes every MPC_Water scalar/vector of the preset to the world's MPC **instance** (asset defaults untouched), enables/disables `PPV_Underwater` and shows/hides `UnderwaterFog`, `MarineSnow`, `OceanSurface` (by label, else by class/material), sets the fog colour. `AAUVGameMode::BeginPlay` applies `-water=` > saved setting > `training`; logs `WATER: active preset ...`. Its 4-bit id goes into every CSG2 request (flags bits 8-11) so recordings say which look the model saw. Console: `RWWater <key>`, `RWMenu water=<key>`, `RWWaterParam`. `docs/WATER_LOOK.md`. |
| `ARWWaterProbe` | `RWWaterProbe.*` | Developer tool, only with `-waterprobe=<dir>`: flies fixed poses (`tools/water/probe_poses.json`) and saves, from the SegCapture viewpoint, the water-off HDR scene colour, the depth and the LDR frame of each preset (and optionally the player's screen), then quits. Feeds the offline water fit (`tools/water/`). |
| `AHealthMapOverlayActor` | `HealthMapOverlayActor.*` | The world overlay toggled by B: one unlit translucent engine plane (`Widget3DPassThrough_Translucent`, parameter `SlateUI`) textured with the minimap. It sizes itself from the DEM grid in `MAP_METRICS` and sits 130 cm above the mean reef height with yaw 90 deg. `bHiddenInSceneCapture`, and it is added to `SegCapture->HiddenActors`, so the model never sees its own output. |

## Frame flow

```
AAUVPawn::PerceptionCamera ──(same transform)── SegCapture (SceneCapture2D, 640x360, RTF_RGBA8)
        │ ULiveSegComponent::DoCapture  (game thread, every 1/CaptureHz)
        │   copy camera post-process + exposure bias 0.70 EV, CaptureScene(),
        │   stamp {frame_id, pose of SegCapture, fov, world time, want_minimap, reset}
        ▼
FSegReadbackPool (render thread): EnqueueCopy -> poll fence -> BGRA→RGB8 -> SubmitFrame
        ▼
FSegNetClient (worker thread): CSG2 request (64 B header + RGB8) ──TCP 5556──► detection server
                                CSG2 response (32 B header + TLV)  ◄──────────  (runtime/ or KV260)
        │ MASK_RGBA→BGRA, CLASS_FRAC, STATS, MAP_METRICS json, MINIMAP_PNG, ERROR
        ▼
ULiveSegComponent::PumpResults (game thread): SegTexture, ClassFrac/Stats, MapMetrics, MinimapTexture
        ├─► AAUVHUD::DrawHUD: mask PIP / overlay / split, class bars, status, bottom-left minimap
        └─► AHealthMapOverlayActor::Tick (only while visible): size plane from grid, push minimap
```

The pose sent is SegCapture's world transform at `CaptureScene()` time, carried through the
readback slot. The pawn's transform is not used: it is 72 cm back and 1-3 frames late. The
server folds a frame into the map after replying, so `MAP_METRICS` lags the mask on screen by one
frame.

## Survey autopilot

The health map needs the survey geometry it was designed for: lawnmower legs 1.2 m above the
reef, camera pitched -60 deg, 1.2 m between legs so the swaths overlap. The old project generated
that route in Python editor scripts; here the pawn builds it itself and nothing Python runs at
survey time.

* **Route source** (`AAUVPawn::BuildSurveyRoute`):
  1. `SurveyRouteFile`, default `data/survey/tabuhan_p1_lawnmower.json` (relative paths resolve
     against the ReefWatchSim root). `{"waypoints": [[x, y, z], ...]}` in world cm: 14 legs along
     +/-X stepped 120 cm in +Y, a waypoint every 150 cm, each **1.2 m above the DEM cell under
     it**, over the whole 15 x 15 m plot (154 waypoints, 222 m). Generated offline from
     `data/healthmap/dem.npz` by `runtime/tools/make_survey_route.py`; identical to the route the
     2026-09 health-map arms flew (CoralUnreal `survey_path_120.json`, max diff 0.0 cm). Rerun the
     tool only if the reef or the geometry changes.
  2. If the file is missing or unreadable: a lawnmower generated in C++ from `SurveyAreaMin/Max`
     (default the DEM plot inset 60 cm), `SurveyLineSpacingCm` (120), `SurveyStepCm` (150). Z comes
     from a downward trace against `WorldStatic` at build time (else `SurveyFallbackZ`) and the
     live altitude hold while flying. This fallback is coarser outside the centre tiles, because
     `Proxy_Collision` only covers those.
* **Flying it** (`StartSurvey`): survey profile (`AutopilotSurveyPitchDegrees` -60,
  `SurveySpeed` 50 cm/s, arrive radius 70 cm, turn speed 2.0, no look-at targets so the pitch
  applies). A file route already terrain-follows, so the trace-based altitude hold is turned off
  for it and on for a generated route. The AUV switches to the perception camera.
* **Starting it**:
  * **P**: with no route set, builds the survey and joins it at the nearest waypoint (no teleport,
    map kept). P again stops; P after that restarts the route.
  * **`-autosurvey`** on the command line (`tools\run_sim.bat -autosurvey`, or
    `tools\run_demo.bat autosurvey`): waits until all 9 splat tiles report loaded and the
    detection server answers (at most `-autosurveymaxwait=SEC`, default 120), waits
    `-autosurveydelay=SEC` more (default 5), then teleports to waypoint 0 facing down the first
    leg, sends RESET_MAP and flies. `-autosurveylimit=SEC` stops it early. `-autosurveyquit`
    quits the game 3 s after the survey ends, so the server saves the map on disconnect. Full
    route: about 8 min at 50 cm/s.
  * **`AutoSurvey`** in the `~` console does the same as `-autosurvey` without the waiting.
  * Flag names avoid `..._seconds=`: the engine's own benchmark switch matches `seconds=` as a
    substring of any argument and quits the game after that many seconds.

## Video checkpoints

During the lawnmower survey (Auto Survey / `-autosurvey`, or P) the AUV stops at checkpoints, is
fed a short real-reef clip instead of its camera, runs detection on it, and flies on. The clips
are Kling videos pinned to real Baseline test photos (`data/checkpoint_clips/README.md`); they do
not change the health map.

* **Where** (`UCheckpointVideoComponent::PlanSurvey`, called by `StartSurvey`, by `AutoSurvey` with
  its `-autosurveylimit`, and by P restarting the route): `-checkpoints=N` (default 3, 0 = none)
  thresholds at k/(N+1) of the route length the survey will fly - from the waypoint it starts at to
  the end, or only as far as `-autosurveylimit` x survey speed reaches. Route progress = the
  cumulative horizontal waypoint distance to the current waypoint minus the distance still to it.
  K plays one at any time (manual flight too); K during a clip ends it early.
* **Which clip**: the manifest's `default_playlist` (the five 15 s `k15_*` clips, then the four
  10 s Kling pilots; Seedance `s_ken_3f` is excluded), or `-checkpointclips=a,b,c`; checkpoints and
  K presses cycle through it. Frames: `frames/<clip>/%04d.jpg`, decoded on the game thread
  (JPEG 640x480, ~3 ms) when the clip clock reaches them.
* **Holding** (`AAUVPawn::Tick`): while `IsHolding()` the pawn brakes to a stop, keeps its attitude
  and ignores input and the autopilot. `AutopilotElapsed` stands still, so `-autosurveylimit` does
  not count the pause, and the autopilot resumes at the same waypoint.
* **Sending** (`ULiveSegComponent::BeginClipMode / SubmitClipFrame / EndClipMode`): captures stop;
  camera frames still in a GPU readback are dropped (`DropLiveBelowId`), so request ids stay
  increasing; each clip frame becomes a normal `FSegRequestFrame` on the same `FSegNetClient`
  (synced, real time or send-only, with `WANT_NATIVE_CLASSES` as set) but with **`POSE_VALID`
  clear**, no `WANT_MINIMAP`, `WATER_LOOK` 0, and `bClipFrame`, which keeps the sticky
  **`RESET_MAP` off** that request (a pending reset waits for the next camera frame and is not
  acknowledged by a clip reply). Both the PC server and the board infer pose-less frames and fold
  only posed ones (`server.py`: `req["pose_valid"]` gates the fold; board: `Frame.pose = None` ->
  `Pipeline` posts nothing to the `MapWorker`); tests:
  `test_poseless_clip_frame_at_other_size_is_answered_not_folded` in both suites.
* **Size**: frames go out at the clip's own aspect, **640x480** (640x640 for `k15_norfolk`), not
  letterboxed to 640x360: the PC server pads any size to its multiple (`start_server.bat` now
  pre-warms 640x480 and 640x640 so the first clip frame is not a cold cuDNN shape past the 2 s
  deadline), the board shrinks frames larger than its 512x768 DPU input to fit and scales the ids
  back (640x480 fits as is), both answer at the request size, and the client rebuilds its mask
  texture when the reply size changes. Letterboxing would have fed the model black bars.
* **Display**: the clip frames enter screen A's frame ring, so the synced display pairs each mask
  with the clip frame it came from and the real-time display overlays the newest mask, as live. The
  HUD replaces the layout's screens with one panel at the clip's aspect (frame + mask at
  `OverlayAlpha`), the mask's class bar and legend, and a banner: checkpoint k/N, clip and
  location, frame i/total, masks back, "Video checkpoint - not added to the health map", and,
  for a clip with labelled frames, a score line (below). The minimap stays (unchanged).
* **Scoring** (labelled frames): a pinned frame IS a real Baseline test photo, and its labels in
  frame coordinates are `data/checkpoint_clips/gt/<clip>_f<frame>.png` (manifest `gt`, from
  `tools/prepare_checkpoint_gt.py`; README there). The clip never skips such a frame: it lands on
  it, sends it with `WANT_NATIVE_CLASSES` whatever the "Mask classes" setting (so the panel shows
  that one mask in 7 colours), and **holds** on it until its reply arrives, at most
  `PinHoldSeconds` (1.5 s, then "no reply"; a late reply still counts), so the newest-wins client
  slot or a streaming server cannot drop it. The reply mask (matched by `frame_id`) is decoded
  colour -> class id by exact palette match (native if `CLASS_FRAC_NATIVE` came back, else the
  palette most pixels match) and a confusion matrix is taken against the GT (255 ignored; a reply
  of another size is sampled nearest). A server that ignores the flag (4-class model, older
  server) is scored in 4c_health only, with a note. Send-only: nothing to score, no hold. Banner:
  `SCORE vs Baseline labels (k/n labelled frames): mIoU 7c | 6c | 4c | BLEACHED IoU | acc`
  (pooled), or "waiting for its mask" during a hold; log `CHECKPOINT_SCORE` per frame.
  `checkpoints.json`: `gt_frames` (per frame: status, frame id, held / wait_s / hold_timed_out,
  classes, 7c / 6c_lenient / 4c_health {miou, acc}, bleached_iou, n_pixels, unmatched_px,
  confusion) and `gt_scores` (pooled confusion over the scored frames). The expected values for the
  PC server are `server640` in `data/checkpoint_clips/gt/verify.json`.
* **End**: after the last frame it waits up to `DrainSeconds` (2.5) for the last replies, then
  live capture resumes on the next tick and a `CHECKPOINT k/N done` line plus `CHECKPOINT_SUMMARY
  {json}` go to the log: clip, world time start/end, AUV location, waypoint, route metres, frames
  shown/sent/answered, mean health and native class fractions, mean max-prob, mean infer ms, and
  `map_frames_at_start / _at_first_reply / _at_end` (MAP_METRICS `frames`). The same objects are
  written to `checkpoints.json` in `-rwoutdir=<dir>` (`tools\run_demo.bat autosurvey` passes the
  survey folder), else `Saved/checkpoints_<time>.json`.
* `-checkpointshot=<file prefix>` (developer): one screenshot 40 % into each clip,
  `<prefix>_cp<k>_<clip>.png`.

## Board navigation

The KV260 decides where the AUV goes and Unreal flies it (contract: ReefWatch
`board/docs/NAVIGATION.md`). The board runs a hardcoded state machine - DESCEND, then per patch
PICK_PATCH -> TRANSIT -> SURVEY_PATCH (a lawnmower) -> EVALUATE, then DONE - over the DEM plot cut
into 3 x 3 patches, and sends the current command back on every response. It needs the board in
reply mode (`--reply`) and Unreal in its normal mode (not `-sendonly`).

* **Starting it**: `tools\run_sim.bat -segserver=<board ip> -boardnav [-drop=random[:seed]|here]`,
  or `BoardNav` in the `~` console. It waits like `-autosurvey` (splats loaded, server answering)
  and also for `SERVER_INFO` `"nav": true`; a server that never says so is refused (logged; with
  `-autosurveyquit` the game quits). Then it drops the AUV (`AAUVPawn::PlaceBoardNavDrop`):
  a random point inside `SurveyAreaMin/Max` (`random:<seed>` reproducible, `here` = no teleport),
  3 m above a downward trace, else `SurveyFallbackZ` + 200 cm, pitched to the survey angle; sends
  RESET_MAP (the board starts a new mission) and turns NAV_DRIVE on. `-autosurveylimit=`,
  `-autosurveyquit`, `-autosurveydelay=`, `-autosurveymaxwait=` work as for `-autosurvey`;
  `-boardnav` wins if both are given, and skips the start screen.
* **Wire** (`FSegNetClient`, `ULiveSegComponent`): `bBoardNavDrive` is stamped on each capture
  (and each clip frame) as request flag bit 6 `NAV_DRIVE` plus bits 16-23 `NAV_DONE` = low 8 bits
  of the seq the pawn last finished (`SetNavDoneSeq`). Response block 10 `NAV_COMMAND` (JSON) is
  kept raw on the result and parsed on the game thread into `FBoardNavCommand`
  (`GetLatestNavCommand`: seq, mission, state, speed, waypoints, patch index, patches done /
  total, end). A malformed block is logged and ignored. Never sent in send-only.
* **Flying** (`AAUVPawn::TickBoardNav`): a seq it is not flying -> `SetAutopilotPath(waypoints, {},
  speed_cms)` + `StartAutopilot()` at the survey profile (pitch -60, arrive radius 70 cm) with the
  altitude hold **off** (the board's z already follows the DEM). Last waypoint reached -> NAV_DONE
  = that seq on every request until the board moves on. `end: true` (DONE) -> autopilot off, 3 s
  hover, then the run ends exactly like `-autosurvey`. A command left over from the previous
  mission (same mission number, seq <= the one seen at start) is ignored; a new connection clears
  that guard. No command 10 s after the start: the HUD says "waiting for board navigation" and the
  AUV holds.
* **HUD**: `BOARD NAV  <state>  <done>/<total>  seq <n>` under the status line (both layouts).
* **Checkpoints**: automatic video checkpoints are off in this mode (their placement needs the
  whole route's length up front); K still plays one, and the hold simply delays the board's
  command. Their time does not count against `-autosurveylimit`.
* **Not here yet**: a start-screen entry (command line / console only).

## Water look

The underwater image formation is one post-process material (`M_UW_ImageFormation` on the unbound
`PPV_Underwater`), so it applies to **every** camera: the player's view and the model's SegCapture always
look the same, which is intended (the model should get in-distribution input). Four presets
(`data/water/water_presets.json`):

| key | menu | what |
|---|---|---|
| `training` (default) | Training-matched | fitted so the model camera's colour statistics match the training photos (Jerlov IB-II base; `docs/WATER_LOOK.md`) |
| `tabuhan` | Tabuhan | the measured Tabuhan site look the sim shipped with (Jerlov 3C, = the MPC asset defaults) |
| `clear` | Clear | CoralUnreal's clear preset (Jerlov IB-II, iteration 2) |
| `off` | Off | no water: post-process off, fog / snow / surface hidden |

Chosen on the Settings page (live, saved), with `-water=<key>` for one run, or `RWWater <key>` in the console.
The active look is logged (`WATER: active preset ...`) and carried in CSG2 flags bits 8-11 of every frame.

## Detection display

How the detector's masks reach the HUD: a Settings-page row ("Detection display", saved as
`"detection_display"` in `Saved/ReefWatchSettings.json`), `-detectmode=synced|realtime|realtime_mc`
for one run (overrides the saved value without changing it), `RWDetect <key>` in the console (live,
not saved) or `RWMenu detect=<key>` (live, saved). Changing it while playing builds a new
`FSegNetClient` (a fresh connection) when the link changes between synced and streaming, so no reply
of the old mode can arrive afterwards; a pending map reset carries over. Real time <-> motion comp.
keeps the link. Wire contract: `PROTOCOL.md`, "Streaming replies".

| display | link | screen A | screen B |
|---|---|---|---|
| **Synced** (default) | one request in flight, 2 s deadline; the detector sets the pace (~8 fps on the KV260) | the exact frame the mask came from (a ring of the last 8 captured frames in `FSegReadbackPool`), so image and mask line up. Optional mask overlay: "Synced: also draw the mask over screen A" (`"mask_overlay_on_camera"`) | the mask |
| **Real time** | `STREAM_REPLIES` at 10 Hz, never waits; a reader thread takes replies as they come; 5 s liveness timeout | the live view (newest capture) with the newest mask overlaid at 55 % and a badge `REAL TIME · mask NNN ms old (not compensated)` | the newest raw mask, `NNN ms old` |
| **Real time + motion comp.** | as Real time | as Real time, but the mask is reprojected from its capture pose to the live frame's pose; badge `MOTION-COMPENSATED` | the newest raw mask |

* **Where the overlay goes.** On screen A, not the main view: screen A is the detector's own camera
  image (same transform, FOV and 16:9 aspect as the mask), so the overlay is pixel-aligned by
  construction and the lag is visible against the exact frame; the main view has its own aspect,
  can be the chase camera, and would hide the reef under a full-screen mask.
* **Mask age** = world time now - the capture world time of the mask's frame (`FRAME_INFO`
  echoes it; the client also keeps every sent frame's stamp), updated every tick, so it grows
  until the next mask lands.
* **Motion compensation** (`ULiveSegComponent::UpdateCompensatedMask`, CPU, 640x360, ~2-3 ms,
  only when a new mask or a new screen-A frame arrives): for every pixel of the screen-A frame,
  the ray (same camera model as `LogCaptureBasis` and the health map) is intersected with the
  horizontal reef plane `Z = ReefZ` and projected into the mask's capture camera; nearest-neighbour
  lookup, alpha 0 where the point falls outside the mask, above the horizon or behind the camera.
  `ReefZ` is measured at each capture by a downward trace against `WorldStatic`
  (`Proxy_Collision`); outside the centre tiles it falls back to the DEM mean height from
  `MAP_METRICS`, then `FallbackReefZCm` (-513). It is a plane homography: relief above or below
  the plane (tall colonies) is displaced in proportion to its height and the baseline, which is
  small at 50 cm/s and ~100-200 ms of lag.
* **Source label.** Screen B's title strip (right) and the status plate show where masks come
  from: the `SERVER_INFO` name (`PC GPU`, `KV260 DPU`, `Board program (torch, emulated DPU)`) and
  the address, or `server @ host:port` from an old server.
* **Mask classes** (Settings "Mask classes: 4 health | 7 classes", `-maskclasses=4|7`, console
  `RWMaskClasses 4|7`): stamped on each capture as `WANT_NATIVE_CLASSES` (`FCaptureStamp` ->
  `FSegRequestFrame::bWantNativeClasses` -> CSG2 flag bit 5), so it switches on the next request
  with no reconnect, in all three displays. `ULiveSegComponent::UpdateMaskClasses` keeps
  `MaskClassNames / MaskClassColors / MaskClassFrac` in step with each response: native (names and
  colours from `SERVER_INFO`, fractions from `CLASS_FRAC_NATIVE`) when block 9 came back, else the
  4 health classes. `AAUVHUD::DrawLegendFit` / `DrawClassBars` draw those for screen B and the PIP
  modes; the health-map legend (`DrawLegend`, the full map view) stays 4-class.
* **AUVPERF_DETECT** (every 5 s): `mode`, `link` (synced | streaming | connecting | server does
  not stream ...), `src`, `mask_classes` (shown/asked), `mask_colours` (distinct colours in the
  newest mask), `sent_hz`, `mask_hz`, `lag_ms` (mean/min/max age at arrival),
  `age_shown_ms` (mean age on screen), `rtt`, the server's `srv_rx/srv_done/srv_skipped`.
* **Testing by flags**: `-hudmode=screens` (the two-screen layout in scripted runs),
  `-rwshot=<file prefix> -rwshotat=T1,T2 [-rwshotquit]` (screenshots T s after the reef is up and
  detection online), `-rwdetectat=T:mode,...` (switch the display at those times).
  Screenshots: `docs/img/detect_{synced,realtime,realtime_mc}_{pc,board}.jpg`.

## Performance settings (one GPU for the splats and the detection server)

On this dev PC the reef render and the PC detection server share one 8 GB laptop GPU. Windows
time-slices the GPU between the two processes, and an uncapped Unreal (40-90 fps, GPU always
busy) starves the server: segmentation fell to 2-3 fps with 300 ms inference. This is a dev-PC
problem only. On the real system the Kria KV260 runs detection and the GPU only renders.

| setting | where | why |
|---|---|---|
| frame cap 30 fps | `AAUVGameMode::MaxFrameRate` (applied with `GEngine->SetMaxFPS` at BeginPlay) | leaves GPU idle time every frame, which the server needs. The single biggest lever: 2.2 -> 9.9 seg fps together with the server settings below. Not `t.MaxFPS` in `DefaultEngine.ini`, because `UGameUserSettings` silently resets that to 0. Override for a run with `-ExecCmds="t.MaxFPS 0"` (uncapped) or another value; an explicit value wins over the game mode |
| capture 640x360 @ 10 Hz | `ULiveSegComponent` defaults (unchanged) | the model input and the map's frame budget; 2 Hz while no server is connected |
| server priority high, cuDNN benchmark | `runtime/` defaults (`--priority`, `--cudnn-benchmark`) | the server's GPU work is scheduled ahead of Unreal's frames when both are queued (helps only with the cap) |
| map fold on a worker thread | `runtime/` default `--map-async` | the 60-115 ms map update + minimap no longer delays the next request: 4.8 -> 7.6 seg fps once the GPU is warm |
| ResNet-18 model | `tools\run_demo.bat r18` / `--ckpt` | holds 10 Hz for a whole survey, where the milestone model gives 10 Hz while the GPU is cool and 7.6 averaged over a 7-min survey; a 4-class model, not the milestone result |
| `AUVPERF` log line every 5 s | `AAUVHUD::PerfLogIntervalSeconds`, `-auvperf=SEC` (0 = off) | fps, game/render/GPU ms, capture and mask rates, inference, RTT, E2E, autopilot and map state; how unattended runs are measured (`grep AUVPERF Saved/Logs/ReefWatchSim.log`) |

Measured numbers and the diagnosis: `docs/PORT_LOG.md`, section "Performance and survey autopilot".

## Content (`Content/`, 6.4 MB)

| asset | what |
|---|---|
| `/Game/Maps/LVL_ReefWatch_AUV` | The demo map, renamed from `/Game/LVL_TabuhanP1_AUVDemo`. It holds 9 `PlyActor`s (`Splat_Tile_<x>_<y>`): 5 original tiles and 4 synthetically bleached `all_severe` tiles (0_0, -1_0, 0_-1, 1_0). It also has `PlayerStart_Reef`, `Proxy_Collision` (`SM_ProxyHeightfield_2x2`), `PPV_Underwater` (blendable `M_UW_ImageFormation`), `OceanSurface`, `MarineSnow` (HISM), `UnderwaterFog`, sun, sky, atmosphere and `CaptureCam` (inactive reference camera). World Settings GameMode: `AUVGameMode`. |
| `/Game/Underwater/MPC_Water` | Water parameters, read by all three M_UW materials. Asset defaults = the Tabuhan demo look (`moderate` preset plus animation speeds, see `tools/port/mpc_water_demo.json`). At runtime `FReefWatchWater` overrides the world's MPC instance with the chosen preset (default `training`); the asset is not changed. |
| `/Game/Underwater/M_UW_ImageFormation` | Post-process underwater image formation (attenuation, backscatter, caustics). |
| `/Game/Underwater/M_UW_OceanSurface`, `M_UW_MarineSnow` | Surface (Snell's window) and marine-snow materials. |
| `/Game/SweetCorals/SM_ProxyHeightfield_2x2` | Collision heightfield for the centre tiles (pawn collision, autopilot altitude trace). |

## Where paths are configured

| what | where |
|---|---|
| Junction targets (LCC4Unreal plugin, splat tile folders) | `tools/paths.env`, applied by `tools/link_external.bat` |
| Splat tile per actor | `PlyActor` → `LCC2Component.DefaultLoadPath` in the map, stored **relative to `Content/`**: `../../../data/splats/{tabuhan_p1,bleach_all_severe}/<tile>.ply`. LCC4Unreal resolves relative paths against the project Content folder (verified: all 9 tiles load in `-game`). |
| LCC GPU budget, SceneCapture support | `Config/DefaultLCC4Unreal.ini` (`LCC2GPUMemoryBudget=4096`, `bSupportSceneCapture=True`) |
| Detection server host/port, capture size and rate, timeouts | `ULiveSegComponent` UPROPERTYs (`ServerHost` 127.0.0.1, `ServerPort` 5556, 640x360, 10 Hz, 2 s, `StreamLivenessSeconds` 5 s). On the command line: `-segserver=<ip>`, `-segport=<n>`, `-sendonly` (one-way to the KV260, `board/README.md`), `-detectmode=synced\|realtime\|realtime_mc`. |
| Startup map, old-module redirect | `Config/DefaultEngine.ini` (`GameDefaultMap`/`EditorStartupMap`, `[CoreRedirects] /Script/SweetCoralsUE_Test → /Script/ReefWatchSim`) |
| Key bindings | `Config/DefaultInput.ini` (legacy axis/action mappings `AUV_*`) |
| Water-look presets | `data/water/water_presets.json` (generated by `tools/water/make_presets.py`; `-waterpresets=<file>` for another file); the player's choice in `Saved/ReefWatchSettings.json` (`"water"`), `-water=<key>` per run |
| Survey route | `data/survey/tabuhan_p1_lawnmower.json` (`AAUVPawn::SurveyRouteFile`); generator `runtime/tools/make_survey_route.py` |
| Frame-rate cap | `AAUVGameMode::MaxFrameRate` (30; 0 = uncapped) |
| Engine install | `UE_ROOT` env var in the tools (default `C:\Program Files\Epic Games\UE_5.8`) |

## Plugins

| plugin | why |
|---|---|
| LCC4Unreal 3.3.1 (XGRIDS, prebuilt) | Renders the splats. `Plugins/LCC4Unreal` is assembled by `link_external.bat`: Content, Resources, Shaders, Source and Intermediate are junctions into CoralUnreal; the `.uplugin`, two DLLs and `UnrealEditor.modules` are local copies (14 MB); the PDBs are hard links. |
| PythonScriptPlugin | headless checks/tools (`tools/check_unreal.py`, `tools/port/*`), remote execution on 127.0.0.1 |
| ModelContextProtocol, EditorToolset, ConfigSettingsToolset | Not used by the code. Kept for editor automation (MCP server on :8000, as in the old project). |
