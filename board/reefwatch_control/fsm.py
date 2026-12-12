"""The mission state machine of the MAVLink control process (board/docs/CONTROL.md).

It decides WHAT area to cover next, never how to move: each moving state hands a waypoint path to
`Guidance` and waits for it to report the path done. Every state is a member of `S`; every allowed
state change is one row of `TRANSITIONS`; `Mission.tick()` is the only place that fires them, once
per control tick (50 Hz), with the newest vehicle state and its age.

    DISARMED --armed--> IDLE --start--> DESCEND --path_done--> PICK_PATCH
    PICK_PATCH --patch--> TRANSIT --path_done--> SURVEY --path_done--> EVALUATE --evaluated--> PICK_PATCH
    PICK_PATCH --at_patch--> SURVEY          (already at the patch's start corner: no transit)
    PICK_PATCH --no_patch--> DONE --start--> DESCEND (a new mission)
    any armed state --link_lost--> FAILSAFE --armed--> IDLE --start--> resumes the unfinished mission
    any state --disarm--> DISARMED            (ends the mission: arm + start begins a new one)

PICK_PATCH and EVALUATE are instant: entering them fires their next event in the same tick.
`python -m reefwatch_control --print-fsm` prints this table as a Mermaid diagram.

The geometry (patch grid, snake order, lawnmower and transit paths) is `reefwatch_board.nav.SurveyGrid`,
shared with the CSG2 mode where Unreal flies the waypoints itself.
"""
from __future__ import annotations

from enum import Enum


class S(Enum):
    DISARMED = 0
    IDLE = 1
    DESCEND = 2
    PICK_PATCH = 3
    TRANSIT = 4
    SURVEY = 5
    EVALUATE = 6
    DONE = 7
    FAILSAFE = 8


#: states in which the controller drives the motor and servos; everywhere else the output is neutral
MOVING = (S.DESCEND, S.TRANSIT, S.SURVEY)

_ARMED_STATES = (S.IDLE, S.DESCEND, S.PICK_PATCH, S.TRANSIT, S.SURVEY, S.EVALUATE, S.DONE)

#: (state, event) -> next state. The whole machine; anything not here is a bug (KeyError).
TRANSITIONS = {
    (S.DISARMED, "armed"): S.IDLE,
    (S.FAILSAFE, "armed"): S.IDLE,
    (S.IDLE, "start"): S.DESCEND,
    (S.DONE, "start"): S.DESCEND,
    (S.DESCEND, "path_done"): S.PICK_PATCH,
    (S.PICK_PATCH, "patch"): S.TRANSIT,
    (S.PICK_PATCH, "at_patch"): S.SURVEY,
    (S.PICK_PATCH, "no_patch"): S.DONE,
    (S.TRANSIT, "path_done"): S.SURVEY,
    (S.SURVEY, "path_done"): S.EVALUATE,
    (S.EVALUATE, "evaluated"): S.PICK_PATCH,
}
TRANSITIONS.update({(s, "link_lost"): S.FAILSAFE for s in _ARMED_STATES})
TRANSITIONS.update({(s, "disarm"): S.DISARMED for s in S if s is not S.DISARMED})


def mermaid():
    """The transition table as a Mermaid state diagram (for docs and slides)."""
    lines = ["stateDiagram-v2", "    [*] --> DISARMED"]
    lost = sorted(s.name for (s, e) in TRANSITIONS if e == "link_lost")
    for (s, e), t in TRANSITIONS.items():
        if e in ("link_lost", "disarm"):
            continue
        lines.append(f"    {s.name} --> {t.name}: {e}")
    lines.append(f"    note right of FAILSAFE: link_lost from {', '.join(lost)}")
    lines.append("    note left of DISARMED: disarm from every state")
    return "\n".join(lines)


class Mission:
    """The state machine. Not thread-safe on purpose: only the control loop's thread calls it
    (commands from the link are queued and applied by that thread before `tick`)."""

    def __init__(self, grid, guidance, watchdog_s=0.2, log=print, on_transition=None):
        self.geo = grid                     # reefwatch_board.nav.SurveyGrid
        self.cfg = grid.cfg
        self.guidance = guidance
        self.watchdog_s = float(watchdog_s)
        self.log = log
        self.on_transition = on_transition  # f(old, event, new, mission) -> None, e.g. MAVLink STATUSTEXT
        self.state = S.DISARMED
        self.armed = False
        self.mission = 0
        self.active = False                 # a mission is under way (started, not DONE)
        self.order = []                     # the patches in survey order (snake) for this mission
        self.done = set()                   # patch indices surveyed in this mission
        self.target = None                  # the patch being transited to / surveyed
        self.target_start = None            # (corner xy, x_from_low, legs_from_low) of the target
        self._start_requested = False
        self._vs = None                     # the vehicle state of the current tick (entry actions)
        self.transitions = 0

    # ------------------------------------------------------------------ commands (from the link)
    def arm(self):
        self.armed = True

    def disarm(self):
        """The operator's stop: it also ENDS the mission, so arm + start begins a new one (the sim
        disarms first when a new survey begins). Link loss (FAILSAFE) only pauses it instead."""
        self.armed = False
        self._start_requested = False
        self.active = False
        if self.state is not S.DISARMED:
            self._fire("disarm")

    def start(self):
        """Start (or resume) the survey at the next tick; ignored unless the FSM is in IDLE or
        DONE on that tick (so a start repeated by the vehicle cannot restart a running survey)."""
        self._start_requested = True

    # ------------------------------------------------------------------ the tick
    def tick(self, vs, age_s):
        """One control tick: `vs` the newest VehicleState (or None), `age_s` how old it is."""
        self._vs = vs
        fresh = vs is not None and age_s <= self.watchdog_s
        s = self.state
        start, self._start_requested = self._start_requested, False   # a start counts on this tick only

        if s in (S.DISARMED, S.FAILSAFE):
            if self.armed and fresh:
                self._fire("armed")
            return
        if not fresh:                               # watchdog: armed, but no vehicle state
            self.armed = False
            self._fire("link_lost", f"no vehicle state for {age_s:.2f} s")
            return

        if s in (S.IDLE, S.DONE):
            if start:
                self._begin(vs)
        elif s in MOVING:
            self.guidance.update(vs)
            if self.guidance.done:
                self._fire("path_done")

    # ------------------------------------------------------------------ transitions
    def _fire(self, event, why=""):
        old = self.state
        new = TRANSITIONS[(old, event)]
        self.state = new
        self.transitions += 1
        where = "" if self.target is None or new not in (S.TRANSIT, S.SURVEY, S.EVALUATE) else \
            f" patch {self.target.index} ({self.target.ix},{self.target.iy})"
        self.log(f"[fsm] mission {self.mission}: {old.name} --{event}--> {new.name}{where}, "
                 f"{len(self.done)}/{len(self.geo.patches)} patches done{' (' + why + ')' if why else ''}")
        if self.on_transition is not None:
            self.on_transition(old, event, new, self)
        self._ENTER[new](self)

    def _begin(self, vs):
        """`start` in IDLE / DONE: a new mission, or the resume of one cut short by FAILSAFE."""
        if not self.active:
            self.mission += 1
            self.active = True
            self.done = set()
            self.order = self.geo.snake_order(vs.xy)
        self._fire("start")

    # ------------------------------------------------------------------ entry actions
    def _enter_still(self):                         # DISARMED, IDLE, FAILSAFE: nothing to fly
        self.guidance.clear()

    def _enter_descend(self):
        vs = self._vs
        self.guidance.set_path([self.geo.wp(vs.x, vs.y)], self.cfg.transit_speed_cms)

    def _enter_pick_patch(self):
        left = [p for p in self.order if p.index not in self.done]
        if not left:
            self.target = None
            return self._fire("no_patch")
        self.target = left[0]
        d, self.target_start = self.geo.best_start(left[0], self._vs.xy,
                                                   left[1] if len(left) > 1 else None)
        self._fire("at_patch" if d < self.cfg.step_cm / 2.0 else "patch")

    def _enter_transit(self):
        self.guidance.set_path(self.geo.line(self._vs.xy, self.target_start[0]),
                               self.cfg.transit_speed_cms)

    def _enter_survey(self):
        _, xl, yl = self.target_start
        self.guidance.set_path(self.geo.lawnmower(self.target, xl, yl), self.cfg.survey_speed_cms)

    def _enter_evaluate(self):
        # The place for decisions from the vision side later (re-fly a patch with low map
        # coverage, fly tighter legs where bleaching was found). For now: the patch is done.
        self.done.add(self.target.index)
        self._fire("evaluated")

    def _enter_done(self):
        self.active = False
        self.guidance.clear()

    _ENTER = {S.DISARMED: _enter_still, S.IDLE: _enter_still, S.FAILSAFE: _enter_still,
              S.DESCEND: _enter_descend, S.PICK_PATCH: _enter_pick_patch,
              S.TRANSIT: _enter_transit, S.SURVEY: _enter_survey,
              S.EVALUATE: _enter_evaluate, S.DONE: _enter_done}

    # ------------------------------------------------------------------ status
    def status(self):
        sp = self.guidance.setpoint
        return dict(state=self.state.name, armed=self.armed, mission=self.mission,
                    patch=None if self.target is None else self.target.index,
                    patches_done=len(self.done), patches_total=len(self.geo.patches),
                    waypoint=None if sp is None else sp.index,
                    waypoints=len(self.guidance.path))
