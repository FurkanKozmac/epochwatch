"""Colours and column-aware string helpers."""
import re
import unicodedata

from ..config import DEFAULT_ACCENT, hex_rgb

ANSI = re.compile(r"\033\[[0-9;?]*[A-Za-z]")
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
STAR = "✻✽✶✳"


def nearest256(rgb):
    """Closest entry of the xterm 256-colour cube and gray ramp."""
    levels = (0, 95, 135, 175, 215, 255)
    table = {16 + 36 * r + 6 * g + b: (levels[r], levels[g], levels[b])
             for r in range(6) for g in range(6) for b in range(6)}
    table.update({232 + i: (8 + 10 * i,) * 3 for i in range(24)})
    return min(table, key=lambda n: sum((x - y) ** 2 for x, y in zip(table[n], rgb)))


# One colour family per run group, one shade per member. Every value is an exact xterm-256 colour,
# so the shades stay apart without truecolor. No orange: that is the accent, which marks activity and the best epoch.
FAMILIES = (
    ((95, 215, 215), (0, 135, 175), (175, 255, 255)),     # cyan
    ((175, 135, 255), (135, 95, 175), (215, 215, 255)),   # violet
    ((135, 215, 95), (95, 135, 0), (215, 255, 175)),      # green
    ((255, 135, 175), (175, 0, 95), (255, 215, 215)),     # pink
    ((95, 135, 255), (0, 0, 215), (135, 175, 255)),       # blue
    ((215, 215, 95), (135, 135, 0), (255, 255, 175)),     # yellow
)


class Theme:

    def __init__(self, color=False, truecolor=False, accent=DEFAULT_ACCENT):
        self.color = color
        base = hex_rgb(accent)
        light = lambda k: tuple(round(x + (255 - x) * k) for x in base)
        rgb = dict(ACCENT=base, GLOW=light(0.35), SHINE=light(0.75), BAR=(170, 176, 188),
                   GREEN=(126, 190, 120), SOFT=(135, 175, 135), YELLOW=(220, 180, 90), RED=(224, 108, 117),
                   DIM=(128, 134, 145),
                   FAINT=(72, 77, 88))
        rgb.update((f"RUN{f}.{s}", value) for f, shades in enumerate(FAMILIES) for s, value in enumerate(shades))
        self.codes = {k: "38;2;%d;%d;%d" % v if truecolor else "38;5;%d" % nearest256(v)
                      for k, v in rgb.items()}
        self.codes["BOLD"] = "1"

    def __call__(self, text, name=None):
        return f"\033[{self.codes[name]}m{text}\033[0m" if self.color and name else text


def char_width(ch):
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def clean(text):
    """Text from the event file, made safe to print: no control or format characters."""
    return "".join(" " if unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp") else ch
                   for ch in str(text))


def vlen(s):
    s = ANSI.sub("", s)
    return len(s) if s.isascii() else sum(map(char_width, s))


def fit(s, width):
    """Cut to `width` visible columns, ending in … (escape codes do not count)."""
    if width <= 0:
        return ""
    if vlen(s) <= width:
        return s
    out, seen, i = [], 0, 0
    while i < len(s):
        m = ANSI.match(s, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue
        if seen + char_width(s[i]) > width - 1:
            break
        out.append(s[i])
        seen += char_width(s[i])
        i += 1
    return "".join(out) + "…" + ("\033[0m" if "\033" in s else "")


def pad(s, width):
    s = fit(s, width)
    return s + " " * (width - vlen(s))


def rpad(s, width):
    s = fit(s, width)
    return " " * (width - vlen(s)) + s


def spread(left, right, width):
    """`left` at the left edge, `right` at the right edge."""
    return pad(left, max(0, width - vlen(right) - 1)) + " " + right


def clock(seconds):
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


def short(n):
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= size:
            return f"{n / size:.1f}{unit}"
    return f"{n:.0f}"


def bar(th, frac, width, color="ACCENT"):
    """Thin bar: ━ filled, ╺ tip, ─ empty."""
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    tip = "╺" if frac > 0 and full < width else ""
    return th("━" * full + tip, color) + th("─" * (width - full - len(tip)), "FAINT")


def spark(th, values, mark=None, lo=None, hi=None, color=None):
    """One character per value; index `mark` in `color`. Stops at ▇ so that
    neighbouring rows do not merge."""
    if not values:
        return ""
    lo = min(values) if lo is None else lo
    hi = max(values) if hi is None else hi
    return "".join(th("▁▂▃▄▅▆▇"[max(0, min(6, round((v - lo) / ((hi - lo) or 1) * 6)))],
                      color if i == mark else "DIM") for i, v in enumerate(values))


def shimmer(th, word, tick):
    """A soft highlight that travels from left to right."""
    at = tick % (len(word) + 8) - 3
    return "".join(th(ch, {0: "SHINE", 1: "GLOW"}.get(abs(i - at), "ACCENT")) for i, ch in enumerate(word))


def heading(th, title, width):
    """A section title followed by a faint thin line."""
    head = " " + title + " "
    return fit(head, width) + th("─" * max(0, width - vlen(head)), "FAINT")
