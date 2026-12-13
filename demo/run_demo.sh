#!/usr/bin/env bash
# ReefWatch full demo, one command (Git Bash on the Windows laptop).
#
#   ./demo/run_demo.sh                 run the demo; when Unreal closes (or Ctrl+C) it stops
#                                      everything, saves the results and powers the board off
#   ./demo/run_demo.sh --stay-on       same, but leave the board powered on at the end
#   ./demo/run_demo.sh --stop          only stop + save + power off (e.g. after a crash)
#
# Before running: board powered + Ethernet cable in, laptop charger in, motor secured.
# It asks for the board's sudo password once and keeps it in memory only (never on disk).
#
# What it does:
#   1. finds the board over IPv6 (the laptop's "Ethernet 2" interface number changes, so it
#      looks it up), waits for SSH
#   2. checks the SD card is healthy (stops if Linux has locked it read-only)
#   3. loads the FPGA design (xmutil loadapp reefwatch_dpu) and gives the board the IPv4
#      address 192.168.137.2 that Unreal's segmentation link needs
#   4. starts on the board: segmentation (DPU) [log 4], motor/servo control over MAVLink with
#      the real motor capped at 1300 us [log 1], and a once-a-second PWM register read [log 3]
#   5. launches Unreal (board drives the vehicle over MAVLink, segmentation on the board) [log 2]
#   6. when Unreal closes: stops the board programs (motor back to 1000 us), copies the map and
#      control logs off the board, powers it off and tells you when it is safe to unplug
#
# Results: out/fullrun_<date>_<time>_hw1300_seg/
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BOARD_V6="fe80::9095:ace1:8d54:d22f"
BOARD_V4="192.168.137.2"
ADAPTER="Ethernet 2"
MOTOR_MAX_US=1300
UNREAL_EXE="C:/Program Files/Epic Games/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe"
UPROJECT="$ROOT/unreal/ReefWatchSim/ReefWatchSim.uproject"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=6 -o ServerAliveInterval=15)

MODE=run; POWEROFF=1
for a in "$@"; do
  case "$a" in
    --stop) MODE=stop ;;
    --stay-on) POWEROFF=0 ;;
    -h|--help) sed -n 2,25p "$0"; exit 0 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
ok()   { printf '   \033[32mOK\033[0m  %s\n' "$*"; }
warn() { printf '   \033[33m!!\033[0m  %s\n' "$*"; }
die()  { printf '\n\033[1;31mSTOPPED: %s\033[0m\n' "$*"; exit 1; }
ps1()  { powershell.exe -NoProfile -Command "$1" | tr -d '\r'; }

# ---- the laptop side ------------------------------------------------------------------
IFX=$(ps1 "(Get-NetAdapter -Name '$ADAPTER' -ErrorAction SilentlyContinue).ifIndex")
[ -n "$IFX" ] || die "no '$ADAPTER' adapter - is the USB Ethernet dongle plugged in?"
B="ubuntu@${BOARD_V6}%${IFX}"
link_status() { ps1 "(Get-NetAdapter -Name '$ADAPTER').Status"; }

read -rs -p "Board sudo password: " PW; echo
[ -n "$PW" ] || die "no password given"
# run a command on the board as root (password on stdin, never on the command line or disk)
bsudo() { printf '%s\n' "$PW" | ssh "${SSH_OPTS[@]}" "$B" "sudo -S -p '' $1" 2> >(grep -v 'unable to resolve host' >&2); }

# ---- stop: programs off, results copied, board powered off ------------------------------
STOPPED=0
stop_all() {
  [ "$STOPPED" = 1 ] && return; STOPPED=1
  trap - INT TERM
  say "Stopping"
  if tasklist //FI "IMAGENAME eq UnrealEditor.exe" 2>/dev/null | grep -qi UnrealEditor; then
    ps1 "Get-Process UnrealEditor -EA SilentlyContinue | % { [void]\$_.CloseMainWindow() }" >/dev/null
    for _ in $(seq 1 20); do tasklist //FI "IMAGENAME eq UnrealEditor.exe" 2>/dev/null | grep -qi UnrealEditor || break; sleep 1; done
    ok "Unreal closed"
  fi
  if ! ssh "${SSH_OPTS[@]}" "$B" true 2>/dev/null; then
    warn "can't reach the board (already off or unplugged?) - nothing more to stop"
    return
  fi
  bsudo 'bash -c "P=\$(pgrep -f \"^python3 -u -m reefwatch_(board|control)\"); [ -n \"\$P\" ] && kill -INT \$P; for i in 1 2 3 4 5 6; do pgrep -f \"^python3 -u -m reefwatch_\" >/dev/null || break; sleep 1; done; L=\$(pgrep -f \"^sh -c while true\"); [ -n \"\$L\" ] && kill \$L; true"'
  local regs; regs=$(bsudo 'python3 /home/ubuntu/bench/pwmctl.py read all' | python -u "$ROOT/demo/fmt_regs.py" | tail -1)
  ok "board programs stopped; PWM now: ${regs:-?}  (expect esc 1000 / pan 1500 / tilt 1500)"
  for _ in $(seq 1 10); do [ -z "$(jobs -pr)" ] && break; sleep 1; done
  [ -n "$(jobs -pr)" ] && kill $(jobs -pr) 2>/dev/null

  if [ -n "${TAG:-}" ]; then
    mkdir -p "$OUT/board_out"
    bsudo "tar -C /home/ubuntu/ReefWatch/board/out -cf - ${TAG}_seg -C /tmp rwc_${TAG}" 2>/dev/null \
      | tar -xf - -C "$OUT/board_out" && ok "map + control logs copied to $OUT/board_out" \
      || warn "could not copy the board's results"
    local cp; cp=$(ls -t "$ROOT"/unreal/ReefWatchSim/Saved/checkpoints_*.json 2>/dev/null | head -1)
    [ -n "$cp" ] && [ "$cp" -nt "$OUT/.started" ] && cp "$cp" "$OUT/" && ok "K-clip scores copied"
    python - "$OUT/board_out/${TAG}_seg/metrics.json" <<'EOF' 2>/dev/null
import json, sys
m = json.load(open(sys.argv[1]))
print(f"   map: {100*m['coverage_fraction']:.1f} % of the reef, {m['surveyed_area_m2']:.1f} m2 surveyed")
EOF
  fi

  if [ "$POWEROFF" = 1 ]; then
    say "Powering the board off - DON'T unplug yet"
    bsudo 'sh -c "sync; systemctl poweroff"' >/dev/null 2>&1
    for i in $(seq 1 30); do
      sleep 2
      if [ "$(link_status)" = "Disconnected" ]; then
        sleep 5
        printf '\n\033[1;32m   Board is off - SAFE TO UNPLUG.\033[0m\n'
        return
      fi
    done
    warn "couldn't confirm the board is off after 60 s - wait another 30 s before unplugging"
  else
    ok "board left on"
  fi
}

if [ "$MODE" = stop ]; then TAG=""; stop_all; exit 0; fi

# ---- preflight --------------------------------------------------------------------------
say "Checking the laptop"
[ "$(ps1 'Add-Type -AssemblyName System.Windows.Forms;[System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus')" = Online ] \
  && ok "charger in" || { warn "laptop is ON BATTERY - the GPU crashed like this before. Plug the charger in."; read -rp "   Continue anyway? [y/N] " r; [ "$r" = y ] || exit 1; }
tasklist //FI "IMAGENAME eq UnrealEditor.exe" 2>/dev/null | grep -qi UnrealEditor && die "Unreal is already running - close it first"
ok "interface $ADAPTER = %$IFX"

say "Waiting for the board (up to 3 min)"
for i in $(seq 1 60); do
  if ssh "${SSH_OPTS[@]}" -o ConnectTimeout=3 "$B" true 2>/dev/null; then break; fi
  [ "$i" = 60 ] && die "board not answering on $B - powered on? cable in? (if it never comes up, connect the micro-USB serial console: board/SETUP_UBUNTU.md)"
  sleep 3
done
ok "board answering"
printf '%s\n' "$PW" | ssh "${SSH_OPTS[@]}" "$B" 'sudo -S -p "" true' 2>/dev/null || die "wrong sudo password"

say "Checking the SD card"
ROOTMNT=$(ssh "${SSH_OPTS[@]}" "$B" 'grep " / " /proc/mounts | cut -d" " -f4 | cut -d, -f1')
FSSTATE=$(bsudo 'tune2fs -l /dev/mmcblk1p2' | sed -n 's/^Filesystem state: *//p')
[ "$ROOTMNT" = rw ] || die "the SD card is READ-ONLY (filesystem damage). Don't run - repair it first (fsck from the serial console)."
[ "$FSSTATE" = clean ] && ok "SD card healthy" || warn "SD card state: '$FSSTATE' - it still mounted read-write, continuing; get it checked after"

say "Loading the FPGA + IPv4"
ssh "${SSH_OPTS[@]}" "$B" 'for i in $(seq 1 20); do [ -S /tmp/dfx-mgrd.socket ] && exit 0; sleep 2; done; exit 1' \
  || die "the FPGA manager (dfx-mgr) isn't running - reboot the board"
# Reload the FPGA design only if it isn't already the active one, and never with the PWM timers
# running: unloading the design under a running timer crashed the FPGA manager (2026-12-11).
# pwmctl only touches the timers when the design is in the device tree, so "stop all" is safe.
bsudo 'sh -c "pkill -INT -f \"^python3 -u -m reefwatch_\"; sleep 1;
  if xmutil listapps | grep -E \"^ *reefwatch_dpu \" | grep -qE \" 0, *$\"; then echo ALREADY_LOADED; else
    python3 /home/ubuntu/bench/pwmctl.py stop all >/dev/null 2>&1; sleep 0.5;
    xmutil unloadapp >/dev/null 2>&1; sleep 1; timeout 60 xmutil loadapp reefwatch_dpu; fi;
  ip addr replace '"$BOARD_V4"'/24 dev eth0"' | grep -qE "loaded to slot|ALREADY_LOADED" \
  || die "loading the FPGA design (xmutil loadapp reefwatch_dpu) failed - reboot the board"
ok "reefwatch_dpu loaded"
ping -n 2 "$BOARD_V4" >/dev/null && ok "IPv4 $BOARD_V4 reachable" || die "can't ping $BOARD_V4"

# ---- start ------------------------------------------------------------------------------
TAG="fullrun_$(date +%Y%m%d_%H%M)"
OUT="$ROOT/out/${TAG}_hw${MOTOR_MAX_US}_seg"
mkdir -p "$OUT"; touch "$OUT/.started"
trap 'stop_all; exit 130' INT TERM

say "Starting the board programs  (logs: $OUT)"
bsudo "env LD_LIBRARY_PATH=/usr/lib PYTHONPATH=/usr/lib/python3.10/site-packages sh -c 'cd /home/ubuntu/ReefWatch/board && exec python3 -u -m reefwatch_board --backend vart --reply --map-hz 1 --host 0.0.0.0 --out /home/ubuntu/ReefWatch/board/out/${TAG}_seg 2>&1' | grep --line-buffered -v 'read range'" \
  > "$OUT/4_board_seg.log" 2>&1 &
bsudo "sh -c 'cd /home/ubuntu/rw_control_test/board && exec python3 -u -m reefwatch_control --pwm fpga --host :: --motor-hw-max-us ${MOTOR_MAX_US} --out /tmp/rwc_${TAG} 2>&1'" \
  > "$OUT/1_board_control.log" 2>&1 &
sleep 2
bsudo 'sh -c "while true; do python3 /home/ubuntu/bench/pwmctl.py read all; sleep 1; done"' 2>&1 \
  | python -u "$ROOT/demo/fmt_regs.py" > "$OUT/3_pwm_registers.log" 2>&1 &

for i in $(seq 1 45); do
  grep -q '^READY' "$OUT/1_board_control.log" 2>/dev/null && grep -q '^READY' "$OUT/4_board_seg.log" 2>/dev/null && break
  [ "$i" = 45 ] && { tail -5 "$OUT/1_board_control.log" "$OUT/4_board_seg.log"; stop_all; die "board programs didn't get READY"; }
  sleep 1
done
ok "segmentation READY (DPU), control READY (motor capped at ${MOTOR_MAX_US} us)"

say "Launching Unreal"
# MSYS_NO_PATHCONV: stop Git Bash rewriting /Game/Maps/... into a Windows path
MSYS_NO_PATHCONV=1 "$UNREAL_EXE" "$(cygpath -w "$UPROJECT")" /Game/Maps/LVL_ReefWatch_AUV -game -windowed \
  -ResX=1280 -ResY=720 -mavnav "-mavlink=[${BOARD_V6}%${IFX}]:14550" -mavdrive=physics "-drop=random:7" \
  -detectmode=realtime "-segserver=${BOARD_V4}" -segport=5556 "-abslog=$(cygpath -w "$OUT")\\2_unreal.log" \
  >/dev/null 2>&1 &
disown
cat <<EOF

   Demo running.  In the game window:  Tab = full health map   K = synthetic reef clip
                                       (avoid N = erases the map, Esc = pauses)
   Close Unreal when you're done (or Ctrl+C here). This window then shuts everything down.
   DON'T unplug the board until it says SAFE TO UNPLUG.

EOF
sleep 20
last=""
while tasklist //FI "IMAGENAME eq UnrealEditor.exe" 2>/dev/null | grep -qi UnrealEditor; do
  s=$(grep -E '^\[ctl\] .*state age' "$OUT/1_board_control.log" | tail -1 | grep -oE '^\[ctl\] [A-Z_]+( armed)? [0-9]/9')
  m=$(tail -1 "$OUT/4_board_seg.log" | grep -oE '[0-9.]+ fps  [0-9.]+ MB/s drop +[0-9]+|cov +[0-9.]+%' | paste -sd' ')
  p=$(tail -1 "$OUT/3_pwm_registers.log")
  line="   ${s#\[ctl\] } patches | seg ${m} | ${p:10}"
  [ "$line" != "$last" ] && printf '\r%-150s' "$line" && last="$line"
  sleep 3
done
echo
stop_all
