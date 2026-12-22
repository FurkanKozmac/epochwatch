"""One function per panel; each returns a list of lines no wider than asked."""
import dataclasses
import time

from .. import __version__
from ..state import ENDED, Store, fmt_epoch, fmt_metric, number
from ..config import Config
from ..sysinfo import History
from .braille import Canvas, scale
from .text import (FAMILIES, SPIN, STAR, Theme, bar, clean, clock, fit, heading, pad, rpad, shimmer, short,
                   spark, spread, vlen)

FRESH = 6  # seconds a new event stays highlighted


@dataclasses.dataclass
class View:
    store: Store
    cfg: Config
    th: Theme
    history: History
    now: float                 # wall clock of the data
    tick: int = 0
    mono: float | None = None  # viewer clock, for the highlight
    title: str = ""
    missing: str = ""          # shown while there is nothing to show
    file: str = ""             # event file name, for the header

    def label(self, run):
        return clean(self.cfg.labels.get(run.name, run.name))

    def colors(self):
        """run name -> colour: a family per group, a shade per member, in order of appearance."""
        groups, out = {}, {}
        for name in self.store.runs:
            members = groups.setdefault(self.cfg.group(name), [])
            family = list(groups).index(self.cfg.group(name))
            out[name] = f"RUN{family % len(FAMILIES)}.{len(members) % len(FAMILIES[0])}"
            members.append(name)
        return out

    def grouped(self):
        return len({self.cfg.group(n) for n in self.store.runs}) < len(self.store.runs)

    def ran_runs(self):
        return [r for r in self.store.runs.values() if r.series(self.store.metric)]


def hhmm(when, seconds=False):
    try:
        return time.strftime("%H:%M:%S" if seconds else "%H:%M", time.localtime(when))
    except (OverflowError, OSError, ValueError):
        return "—"


# ---- header ----------------------------------------------------------------------
LOGO = ("▌▚    ",   # a falling loss curve on its axes
        "▌ ▀▄▖ ",
        "▙▄▄▄▝▀")


def _count(n):
    """240M, 2.9M, 850k."""
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= size * 0.9995:
            x = n / size
            return (f"{x:.0f}" if x >= 99.95 else f"{x:.1f}".removesuffix(".0")) + unit
    return f"{n:.0f}"


def _rate(x):
    """3e-4 rather than 0.0003."""
    if x >= 0.01:
        return f"{x:g}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


def _text(value):
    return clean(value).strip() if isinstance(value, (str, int, float)) else ""


def model_parts(s):
    total, trainable = number(s.get("params")), number(s.get("trainable_params"))
    parts = [_text(s.get("model"))]
    if total is not None and total > 0:
        parts.append(f"{_count(total)} params")
    parts.append(_text(s.get("adapter")))
    if trainable is not None and trainable >= 0:
        part = f"{_count(trainable)} trainable"
        if total is not None and total > 0:
            share = 100 * trainable / total
            shown = "<0.1" if 0 < share < 0.05 else f"{share:.1f}".removesuffix(".0")
            part += f" ({shown}%)"
        parts.append(part)
    return [x for x in parts if x]


def run_parts(s, file):
    batch, lr, data = number(s.get("batch")), number(s.get("lr")), number(s.get("dataset"))
    parts = [_text(s.get("device")), _text(s.get("dtype")).removeprefix("torch."),
             f"batch {batch:.0f}" if batch is not None else "",
             f"lr {_rate(lr)}" if lr is not None and lr > 0 else "",
             clean(file),
             f"{data:,.0f} examples" if data is not None else _text(s.get("dataset")),
             _text(s.get("notes"))]
    return [x for x in parts if x]


def header(v, width, block=False):
    """One line; with `block` and a session event, the logo beside three lines."""
    th, session = v.th, v.store.session
    block = block and session is not None
    arrow = "↓" if v.store.mode == "min" else "↑"
    if block:
        left = f" {th(LOGO[0], 'ACCENT')}  {th('epochwatch', 'BOLD')} {th('v' + __version__, 'DIM')}"
        title = "" if v.title == v.file else v.title  # the file is named on the third line
    else:
        busy = any(r.status == "running" for r in v.store.runs.values())
        left = f" {th(STAR[v.tick % len(STAR) if busy else 0], 'ACCENT')} {th('epochwatch', 'BOLD')}"
        title = v.title
    if title:
        left += th(f" · {clean(title)}", "DIM")
    if width >= 75:
        left += th(f" · {clean(v.store.metric)} {arrow}", "DIM")
    fraction, seconds = v.store.overall(v.now)
    first = fit(left, width)
    if fraction is not None:
        tail = ""
        if seconds is not None:
            tail = f"~{int(seconds // 60) + 1} min left"
        elif fraction >= 1:
            tail = "done"
        bw = max(6, min(32, width // 4, width - vlen(left) - len(tail) - 12))
        right = f"{bar(th, fraction, bw, 'BAR')}  {fraction:4.0%}  {th(tail, 'DIM')} "
        first = fit(spread(left, right, width), width)
    if not block:
        return [first]
    sep = th(" · ", "FAINT")
    rows = (sep.join(model_parts(session)), sep.join(th(x, "DIM") for x in run_parts(session, v.file)))
    return [first] + [fit(f" {th(mark, 'ACCENT')}  {row}", width) for mark, row in zip(LOGO[1:], rows)]


# ---- run list --------------------------------------------------------------------
def _icon(v, run):
    th = v.th
    return {"running": th(SPIN[v.tick % len(SPIN)], "ACCENT"), "done": th("●", "GREEN"),
            "early_stop": th("●", "SOFT"), "failed": th("✗", "RED"),
            "interrupted": th("○", "YELLOW")}.get(run.status, th("○", "DIM"))


def _took(v, run):
    if run.status == "failed":
        return v.th("failed", "RED")
    if run.status == "interrupted":
        return v.th("stopped", "YELLOW")
    elapsed = run.elapsed(v.now)
    return v.th("queued" if elapsed is None else clock(elapsed), "DIM")


def _sub_lines(v, run, width):
    th, hook = v.th, "   " + v.th("⎿", "FAINT") + "  "
    if run.status == "failed":
        return [fit(hook + th("failed", "RED") + th(f" · {clean(run.reason or 'no reason given')}", "DIM"), width)]
    if run.status == "interrupted":
        return [fit(hook + th("process ended without run_end", "DIM"), width)]
    if run.status == "early_stop":
        best = f" · best {fmt_metric(run.best[0])} at ep {fmt_epoch(run.best[1])}" if run.best else ""
        return [fit(hook + th("early stop" + best, "DIM"), width)]
    if run.status != "running":
        return []
    frac, step = v.store.epoch_fraction(run, v.now)
    left = hook + shimmer(th, "training", v.tick)
    current = run.epochs_done + 1
    if run.planned_epochs:
        current = min(current, run.planned_epochs)
    left += th(f"  epoch {fmt_epoch(current)}" + (f"/{fmt_epoch(run.planned_epochs)}" if run.planned_epochs else ""), "DIM")
    if width >= 66:
        if step is not None:
            left += th(f" · step {step}/{int(run.spe)}", "DIM")
        elif v.store.epoch_seconds(run):
            left += th(" · estimated from time", "DIM")
    if step is None and not v.store.epoch_seconds(run):
        return [fit(left, width)]
    per = v.store.epoch_seconds(run)
    tail = f"  {frac:4.0%}" + (th(f"  {per:.0f} s/epoch", "DIM") if per and width >= 75 else "")
    bw = max(4, min(24, width - vlen(left) - vlen(tail) - 3))
    return [fit(f"{left}  {bar(th, frac, bw)}{tail}", width)]


def fmt_delta(x, reference):
    """A difference with the precision of the metric itself, so a tiny one reads as ±0.000."""
    shown = fmt_metric(abs(reference))
    if "e" in shown:
        text = fmt_metric(abs(x))
    else:
        text = f"{abs(x):.{len(shown.partition('.')[2])}f}"
    sign = "±" if not text.strip("0.") else "−" if x < 0 else "+"
    return sign + text


def run_list(v, width, rows=None):
    """`rows` caps the number of runs; the running ones are kept."""
    th, store = v.th, v.store
    runs = list(store.runs.values())
    if not runs:
        return [fit(" " + th("○", "DIM") + " " + th(v.missing or "waiting for events", "DIM"), width)]
    hidden = 0
    if rows and len(runs) > rows:
        keep = sorted(runs, key=lambda r: (r.status != "running", -(r.last_time or 0)))[:rows]
        hidden, runs = len(runs) - rows, [r for r in runs if r in keep]
    show_spark, show_delta, show_time = width >= 66, width >= 52, width >= 60
    fixed = 3 + 2 + 2 + 5 + 2 + 7 + 10 * show_spark + 9 * show_delta
    longest = max(vlen(v.label(r)) for r in runs)
    ids = any(r.name in v.cfg.labels for r in runs)
    idw = min(6, max(vlen(clean(r.name)) for r in runs)) + 2 if ids else 0
    tail = 11 if show_time else 0
    name_w = max(4, min(18, longest, width - fixed - tail - idw - 6))
    bar_w = max(4, min(16, width - fixed - tail - idw - name_w))
    colors = v.colors()
    ref = store.reference(v.cfg.ref)
    out = []
    for run in runs:
        total = run.planned_epochs
        ran = run.epochs_done
        if run.status == "early_stop":  # it is over: nothing is left to fill
            value, count = 1.0, fmt_epoch(ran) + (f"/{fmt_epoch(total)}" if total else "")
        elif total:
            have = ran + store.epoch_fraction(run, v.now)[0]
            value, count = have / total, f"{fmt_epoch(ran)}/{fmt_epoch(total)}"
        else:
            value, count = (1.0 if run.status in ENDED else 0.0), fmt_epoch(ran)
        color = colors[run.name]
        line = f" {_icon(v, run)} "
        if ids:
            line += th(pad(clean(run.name), idw - 2), "BOLD") + "  "
        name = pad(v.label(run), name_w)
        line += th(name, color) + "  "
        line += f"{bar(th, value, bar_w, color)}  {th(pad(count, 5), 'DIM')}  "
        line += rpad(fmt_metric(run.best[0]) if run.best else th("—", "DIM"), 7)
        if show_spark:
            points = run.series(store.metric)[-8:]
            mark = next((i for i, (x, y) in enumerate(points) if run.best and (y, x) == run.best), None)
            line += "  " + pad(spark(th, [y for _, y in points], mark, color=color), 8)
        if show_delta:
            if run is ref and run.best:
                delta = th("ref", "DIM")
            elif run.best and ref and ref.best:
                x = run.best[0] - ref.best[0]
                delta = fmt_delta(x, ref.best[0])
            else:
                delta = ""
            line += "  " + rpad(delta, 7)
        if show_time:
            line += "  " + rpad(_took(v, run), 9)
        out.append(fit(line, width))
        out += _sub_lines(v, run, width)
    if hidden:
        out.append(fit(th(f"   … {hidden} more runs", "DIM"), width))
    return out


# ---- chart -------------------------------------------------------------------------
def _markers(runs, grouped):
    """One character per run for plots without colour: the names themselves if they are all single
    characters, else A, B, C in the order shown (1, 2, 3 for grouped runs, whose groups are often
    called A, B, C)."""
    names = [clean(r.name) for r in runs]
    if all(len(x) == 1 and x.isascii() and x.isalnum() for x in names):
        return {r.name: x for r, x in zip(runs, names)}
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    if grouped:
        letters = "123456789" + letters[:26]
    return {r.name: letters[i % len(letters)] for i, r in enumerate(runs)}


def axis_labels(values):
    """Metric labels with as many decimals as it takes to tell them apart."""
    out = [fmt_metric(x) for x in values]
    for digits in range(4, 9):
        if len(set(out)) == len(set(values)):
            break
        out = [f"{x:.{digits}f}" for x in values]
    return out


def _legend(v, runs, colors, marks, width):
    """A group is named once, followed by its members, each with a stroke in its own shade
    (without colour: its marker). A run alone in its group is listed by itself."""
    th, groups = v.th, {}
    for run in runs:
        groups.setdefault(v.cfg.group(run.name), []).append(run)
    items = []  # lists of parts that should stay on one line
    for (_, key), members in groups.items():
        if len(members) == 1:
            run = members[0]
            swatch = th("──", colors[run.name]) if th.color else marks[run.name] + " ="
            items.append([f"{swatch} {v.label(run)}"])
            continue
        parts = []
        for run in members:
            name = clean(v.cfg.labels.get(run.name, v.cfg.member(run.name)))
            parts.append(th(f"── {name}", colors[run.name]) if th.color else f"{marks[run.name]} = {name}")
        parts[0] = f"{th(clean(key), 'BOLD')}  {parts[0]}"
        items.append(parts)

    lines, row = [], "  "
    for parts in items:
        if vlen(row) + vlen(" ".join(parts)) > width and row.strip():
            lines.append(row)
            row = "  "
        for part in parts:
            if vlen(row) + vlen(part) > width and row.strip():
                lines.append(row)
                row = "     "
            row += part + " "
        row += "  "
    lines.append(row)
    return [fit(x.rstrip(), width) for x in lines[:3]]


def chart(v, width, height):
    """Title, `height` lines in all: plot, x axis, legend."""
    th, store = v.th, v.store
    title = heading(th, th(clean(store.metric), "BOLD") + th(" by epoch", "DIM"), width)
    runs = v.ran_runs()
    if not runs:
        return [title, fit(th("   no validation values yet", "DIM"), width)]
    series = {r.name: r.series(store.metric) for r in runs}
    colors = v.colors()
    marks = _markers(runs, v.grouped())

    # legend first: it may take more than one line
    legend = _legend(v, runs, colors, marks, width)

    ys = [y for points in series.values() for _, y in points]
    lo, hi = min(ys), max(ys)
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    xs = [x for points in series.values() for x, _ in points]
    x0 = min(1.0, min(xs))
    x1 = max([max(xs), x0 + 1] + [r.planned_epochs or 0 for r in runs])

    plot_h = max(3, height - 2 - len(legend))
    count = 4 if plot_h >= 7 else 3
    rows = [round(i * (plot_h - 1) / (count - 1)) for i in range(count)]
    # the value at each labelled row: the top, the middle of an inner row, the bottom
    dots = plot_h * 4 - 1
    levels = [lo + (hi - lo) * (dots - (0 if i == 0 else dots if i == plot_h - 1 else i * 4 + 2)) / dots
              for i in rows]
    labels = dict(zip(rows, axis_labels(levels)))
    label_w = max(map(vlen, labels.values())) + 1
    plot_w = max(8, width - label_w - 3)  # one column spare for the end letters
    canvas = Canvas(plot_w, plot_h)
    dot = lambda p: (scale(p[0], x0, x1, plot_w * 2), plot_h * 4 - 1 - scale(p[1], lo, hi, plot_h * 4))

    active = store.active()
    for run in sorted(runs, key=lambda r: r is active):  # the active run is drawn last: it wins
        canvas.path([dot(p) for p in series[run.name]], run.name)
    cells = canvas.cells()
    for row in cells:
        for cell in row:
            cell[1] = colors.get(cell[1])
    for run in runs:
        if run.best:
            x, y = dot((run.best[1], run.best[0]))
            cells[y // 4][x // 2] = ["★", "ACCENT"]
    if not th.color:
        for row in cells:
            row.append([" ", None])
        for run in runs:
            x, y = dot(series[run.name][-1])
            col = x // 2 + 1
            for dy in (0, -1, 1, -2, 2):  # step aside if another letter or a star is there
                at = y // 4 + dy
                if 0 <= at < plot_h and cells[at][col][0] not in set(marks.values()) | {"★"}:
                    cells[at][col] = [marks[run.name], None]
                    break

    out = [title]
    for i, row in enumerate(cells):
        if i in labels:
            axis = th(rpad(labels[i], label_w) + " ┤", "DIM")
        else:
            axis = th(" " * label_w + " │", "FAINT")
        out.append(fit(axis + "".join(th(ch, color) for ch, color in row).rstrip(), width))
    ticks = [" "] * plot_w
    taken = -1
    for x in (x1, x0, round((x0 + x1) / 2)):
        text = fmt_epoch(x)
        col = max(0, min(plot_w - len(text), scale(x, x0, x1, plot_w * 2) // 2))
        if all(c == " " for c in ticks[max(0, col - 1):col + len(text) + 1]):
            ticks[col:col + len(text)] = text
    out.append(fit(" " * (label_w + 2) + th("".join(ticks).rstrip(), "DIM"), width))
    return out + legend


# ---- epoch table -------------------------------------------------------------------
def epoch_table(v, width, rows):
    th, store = v.th, v.store
    run = store.active()
    if not run:
        return []
    color = v.colors()[run.name]
    title = th(v.label(run), color) + th(" · epochs", "DIM")
    desc = v.cfg.descs.get(run.name) or run.desc
    if desc:
        title += th(f" · {clean(desc)}", "DIM")
    out = [heading(th, title, width)]
    records = run.epoch_records()
    if not records:
        return out + [fit(th("    waiting for the first epoch", "DIM"), width)]
    values = [number(r["metrics"].get(store.metric)) for r in records]
    finite = [x for x in values if x is not None]
    lo, hi = (min(finite), max(finite)) if finite else (0, 0)
    train = store.metric != "train_loss" and any("train_loss" in r["metrics"] for r in records)
    lr = any("lr" in r["metrics"] for r in records)
    name = clean(store.metric)
    name = "val" if name == "val_loss" else fit(name, 9)
    vw = max(7, vlen(name))
    used = 4 + 4 + 2 + 7 + 2 + vw + 2 + 2 + (9 if train else 0) + (9 if lr else 0)
    bw = max(0, min(20, width - used))
    head = f"    {'ep':>4}  {'time':>7}" + (f"  {'train':>7}" if train else "") + f"  {name:>{vw}}  "
    head += ("  " + "lr".rjust(7)) if lr else ""
    out.append(th(fit(head, width), "DIM"))
    for r, value in list(zip(records, values))[::-1][:rows]:
        best = run.best is not None and (value, r["epoch"]) == run.best
        line = f"    {fmt_epoch(r['epoch']):>4}  {clock(r['duration']) if r['duration'] else '—':>7}"
        if train:
            line += f"  {fmt_metric(number(r['metrics'].get('train_loss'))):>7}"
        raw = r["metrics"].get(store.metric)
        text = fmt_metric(value) if value is not None else clean(raw) if raw is not None else "—"
        line += f"  {rpad(text, vw)} {th('★', 'ACCENT') if best else ' '}"
        if lr:
            rate = number(r["metrics"].get("lr"))
            line += "  " + th(f"{'—' if rate is None else format(rate, '.1e'):>7}", "DIM")
        if bw >= 6 and value is not None:
            size = (value - lo) / (hi - lo) if hi > lo else 0
            line += "  " + th("━" * max(1, round((0.15 + 0.85 * size) * bw)), color if best else "DIM")
        out.append(fit(line, width))
    return out


# ---- summary ---------------------------------------------------------------------------
def summary(v, width, rows=6):
    th, store = v.th, v.store
    done = [r for r in store.runs.values() if r.status in ENDED]
    if not done:
        return []
    done = sorted(done, key=lambda r: r.end or 0)[-rows:]
    tokens = any(r.tokens() for r in done)
    nw = max(3, min(18, max(vlen(v.label(r)) for r in done)))
    out = [heading(th, th("summary", "BOLD") + th(" · finished runs", "DIM"), width)]
    head = f"   {pad('run', nw)}  {'best ep':>7}  {'steps':>7}" + (f"  {'tokens':>7}" if tokens else "")
    out.append(th(fit(head + f"  {'time':>7}  {'ended':>5}", width), "DIM"))
    colors = v.colors()
    for r in done:
        step, elapsed = r.last_known_step(), r.elapsed(v.now)
        line = f"   {th(pad(v.label(r), nw), colors[r.name])}  {fmt_epoch(r.best[1]) if r.best else '—':>7}  "
        line += f"{f'{step:,}' if step is not None else '—':>7}"
        if tokens:
            line += f"  {short(r.tokens()) if r.tokens() else '—':>7}"
        line += f"  {clock(elapsed) if elapsed is not None else '—':>7}  {hhmm(r.end):>5}"
        out.append(fit(line, width))
    return out


# ---- events -------------------------------------------------------------------------------
def events(v, width, rows):
    th, store = v.th, v.store
    if not store.log:
        return []
    out = [heading(th, th("events", "BOLD"), width)]
    newest = sorted(store.log, key=lambda x: x[0], reverse=True)[:rows]
    labels = [v.label(store.runs[x[1]]) if x[1] in store.runs else clean(x[1] or "") for x in newest]
    nw = min(14, max(map(vlen, labels)))
    colors = v.colors()
    for (when, name, kind, text, seen), label in zip(newest, labels):
        if seen is not None and v.mono is not None and v.mono - seen < FRESH:
            style = "BOLD"
        else:
            style = {"failed": "RED", "early_stop": "SOFT"}.get(kind, "DIM")
        line = th(f"   {hhmm(when, True)}  ", style) + th(pad(label, nw), colors.get(name, style))
        out.append(fit(line + th(f"  {clean(text)}", style), width))
    return out


# ---- status bar ------------------------------------------------------------------------------
def status_bar(v, width):
    th, store, history = v.th, v.store, v.history
    readings = dict(history.latest)
    active = store.active()
    if active and "mps" in active.mem and "ram" in readings:
        readings["mps"] = (active.mem["mps"] / 2**30, readings["ram"][1])

    def part(key, spark_on):
        used, total = readings[key]
        ratio = used / total if total else 0
        color = None if ratio < 0.6 else "YELLOW" if ratio <= 0.85 else "RED"
        text = f"{used:.1f}/{total:.0f} GB" if key in ("ram", "swap", "gpu") else f"{used:.1f} GB"
        out = f"{th(key, 'DIM')} {th(text, color)}"
        past = list(history.past.get(key, ()))
        if spark_on and len(past) > 1:
            out += " " + spark(th, past, lo=0.0, hi=1.0)
        return out

    fraction, seconds = store.overall(v.now)
    right = []
    rate = active.throughput() if active and active.status == "running" else None
    if rate:
        right.append(f"{short(rate[0])} {rate[1]}")
    if seconds is not None:
        right += [f"{int(seconds // 60) + 1} min left", f"≈ {hhmm(v.now + seconds)}"]
    keys = [k for k in ("ram", "swap", "mps", "gpu") if k in readings]
    # drop detail until it fits: sparklines, then the rate, then everything but the time
    for spark_on, tail, shown in ((True, right, keys), (False, right, keys),
                                  (False, right[1 if rate else 0:], keys),
                                  (False, right[-1:], keys), (False, right[-1:], keys[:1])):
        left = " " + th(" · ", "FAINT").join(part(k, spark_on) for k in shown)
        end = th(" · ", "FAINT").join(tail) + " " if tail else ""
        if vlen(left) + vlen(end) + 1 <= width:
            break
    return [th("─" * width, "FAINT"), fit(spread(left, end, width), width)]
