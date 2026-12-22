"""The live screen: alternate screen, no cursor, flicker free redraws."""
import shutil
import signal
import sys
import time

from .layout import frame
from .text import vlen

FPS = 8


def live(tick_view):
    """`tick_view(mono)` returns (View, animating) for the current instant."""
    resized = [False]

    def on_resize(*_):
        resized[0] = True

    def on_quit(*_):
        raise KeyboardInterrupt

    for name, handler in (("SIGWINCH", on_resize), ("SIGTERM", on_quit), ("SIGHUP", on_quit)):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), handler)
    last = None
    try:
        sys.stdout.write("\033[?1049h\033[?25l\033[?7l")  # alternate screen, no cursor, no autowrap
        while True:
            now = time.monotonic()
            view, animating = tick_view(now)
            view.tick = int(now * FPS)
            if resized[0]:
                resized[0], last = False, None
                sys.stdout.write("\033[2J")
            size = shutil.get_terminal_size((100, 30))
            width = max(30, size.columns)
            lines = frame(view, width, max(6, size.lines))
            # no clear-to-end-of-line after a full-width line: it would erase the last column
            body = "\n".join(x + ("\033[K" if vlen(x) < width else "") for x in lines)
            if body != last:  # synchronized update, so a frame never shows half drawn
                sys.stdout.write("\033[?2026h\033[H" + body + "\033[?2026l")
                sys.stdout.flush()
                last = body
            wake = time.monotonic() + (1 / FPS if animating else 0.5)
            while time.monotonic() < wake and not resized[0]:
                time.sleep(0.025)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?7h\033[?25h\033[?1049l")
        sys.stdout.flush()
