"""Terminal display helpers for the FPGA tests (standard library only; runs on the PC and the KV260).

Colours are ANSI and switch off by themselves when the output is not a terminal or NO_COLOR is set.
"""
import os
import shutil
import sys
import time

# Box-drawing and tick characters need UTF-8 output (Windows consoles and pipes default to cp1252).
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
if os.name == "nt" and _COLOR:
    os.system("")                                    # enables ANSI escapes in the Windows console


def _c(code, s):
    return f"\033[{code}m{s}\033[0m" if _COLOR else str(s)


def bold(s):   return _c("1", s)
def dim(s):    return _c("2", s)
def green(s):  return _c("32", s)
def red(s):    return _c("31", s)
def yellow(s): return _c("33", s)
def cyan(s):   return _c("36", s)


def width():
    return min(shutil.get_terminal_size((100, 24)).columns, 110)


def banner(title, sub=""):
    w = width()
    print()
    print(cyan("━" * w))
    print(bold(f"  {title}"))
    if sub:
        print(dim(f"  {sub}"))
    print(cyan("━" * w))


def step(n, total, title):
    print()
    print(bold(cyan(f"▶ [{n}/{total}] {title}")))


def info(msg):  print(f"  {msg}")
def ok(msg):    print(f"  {green('✔')} {msg}")
def warn(msg):  print(f"  {yellow('!')} {msg}")
def fail(msg):  print(f"  {red('✘')} {msg}")


def badge(passed):
    if passed is None:
        return yellow(" N/A  ")
    return _c("30;42", " PASS ") if passed else _c("97;41", " FAIL ")


def kv(rows, key_w=None):
    """Aligned 'key   value' lines."""
    key_w = key_w or max((len(str(k)) for k, _ in rows), default=0)
    for k, v in rows:
        print(f"  {dim(str(k).ljust(key_w))}  {v}")


def table(header, rows, align=None):
    """Simple box table. align: string of 'l'/'r' per column."""
    cols = len(header)
    align = align or "l" * cols
    strs = [[str(x) for x in r] for r in rows]
    vis = lambda s: len(_strip(s))
    wid = [max([vis(header[i])] + [vis(r[i]) for r in strs]) for i in range(cols)]
    def line(cells, bolded=False):
        out = []
        for i, c in enumerate(cells):
            pad = wid[i] - vis(c)
            c2 = (c + " " * pad) if align[i] == "l" else (" " * pad + c)
            out.append(bold(c2) if bolded else c2)
        return "  │ " + " │ ".join(out) + " │"
    sep = lambda l, m, r: "  " + l + m.join("─" * (w + 2) for w in wid) + r
    print(sep("┌", "┬", "┐"))
    print(line(header, True))
    print(sep("├", "┼", "┤"))
    for r in strs:
        print(line(r))
    print(sep("└", "┴", "┘"))


def _strip(s):
    import re
    return re.sub(r"\033\[[0-9;]*m", "", str(s))


class Progress:
    """One-line progress bar: Progress(total, label); .update(n, extra); .done()."""

    def __init__(self, total, label=""):
        self.total, self.label, self.t0 = max(int(total), 1), label, time.time()
        self.tty = sys.stdout.isatty()
        self._last = 0.0

    def update(self, n, extra=""):
        now = time.time()
        if self.tty and now - self._last < 0.1 and n < self.total:
            return
        self._last = now
        frac = min(n / self.total, 1.0)
        bw = max(10, min(40, width() - 60))
        bar = "█" * int(frac * bw) + "░" * (bw - int(frac * bw))
        el = now - self.t0
        eta = (el / frac - el) if frac > 0 else 0
        txt = f"  {self.label} {cyan(bar)} {n}/{self.total} {frac * 100:5.1f}%  {el:5.0f}s ETA {eta:4.0f}s  {extra}"
        if self.tty:
            print("\r" + txt[: width() + 40] + "\033[K", end="", flush=True)
        elif n == self.total or n % max(1, self.total // 10) == 0:
            print(txt, flush=True)

    def done(self, extra=""):
        self.update(self.total, extra)
        if self.tty:
            print()


def countdown(seconds, label):
    """Wait with a visible countdown (used for idle-power windows)."""
    p = Progress(int(seconds), label)
    for i in range(int(seconds)):
        time.sleep(1)
        p.update(i + 1)
    p.done()
