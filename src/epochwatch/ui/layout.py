"""Places the panels according to the terminal size.

>= 140 columns: two columns (list, epochs, summary | chart), events and status bar below
110-139       : the same with a narrower chart
75-109        : one column, short chart
< 75          : run list and status bar only
"""
from . import panels
from .text import fit, pad

MAX_WIDTH = 160
GAP = 2
# (events shown, epoch rows, summary rows, stacked chart height), tried in order until it fits
SQUEEZE = ((8, 8, 6, 12), (6, 8, 6, 12), (3, 8, 6, 12), (3, 5, 6, 12), (3, 3, 6, 12),
           (3, 3, 0, 12), (3, 3, 0, 8), (3, 3, 0, 0), (0, 3, 0, 0))


def _stack(*blocks):
    """Blocks under each other with a blank line between; empty ones vanish."""
    out = []
    for block in blocks:
        if block:
            out += ([""] if out else []) + block
    return out


def _body(v, width, events_n, rows, summary_n, chart_h, room, run_rows=None):
    events = panels.events(v, width, events_n) if events_n else []
    if width >= 110:
        left_w = max(66, min(90, round(width * 0.58)))
        right_w = width - left_w - GAP
        left = _stack(panels.run_list(v, left_w, run_rows), panels.epoch_table(v, left_w, rows),
                      panels.summary(v, left_w, summary_n) if summary_n else [])
        height = max(len(left), 12)
        if room:  # grow the chart into the space the other panels leave
            spare = room - (len(events) + 1 if events else 0)
            height = max(8, min(max(spare, len(left)), 28))
        elif height > 22:
            height = 22
        right = panels.chart(v, right_w, height) if v.store.runs else []
        both = [pad(left[i] if i < len(left) else "", left_w) + " " * GAP +
                (right[i] if i < len(right) else "") for i in range(max(len(left), len(right)))]
        return _stack(both, events)
    chart = panels.chart(v, width, chart_h) if chart_h and v.store.runs else []
    return _stack(panels.run_list(v, width, run_rows), chart, panels.epoch_table(v, width, rows),
                  panels.summary(v, width, summary_n) if summary_n else [], events)


def frame(v, width, height=None):
    """The whole screen as lines. With a height, the status bar is pinned to the last row."""
    width = min(width, MAX_WIDTH)
    # the header block needs a medium or wide window that is not too short
    top = panels.header(v, width, block=width >= 75 and (not height or height >= 20)) + [""]
    foot = panels.status_bar(v, width)
    room = max(1, height - len(top) - len(foot)) if height else None
    if width < 75:
        body = panels.run_list(v, width)
        if room and len(body) > room:
            body = panels.run_list(v, width, rows=max(1, room - 4))
    else:
        for settings in SQUEEZE:
            body = _body(v, width, *settings, room)
            if not room or len(body) <= room:
                break
        if room and len(body) > room:  # still too tall: show fewer runs
            keep = max(3, len(v.store.runs) - (len(body) - room) - 1)
            body = _body(v, width, *settings, room, run_rows=keep)
    if room:
        if len(body) > room:
            keep = max(0, room - 1)
            body = body[:keep] + [v.th(fit(f" … {len(body) - keep} more lines (enlarge the window)", width), "DIM")]
        body += [""] * (room - len(body))
    else:
        body.append("")
    return [fit(x, width).rstrip() for x in top + body + foot][:height]
