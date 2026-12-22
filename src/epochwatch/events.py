"""Incremental JSON Lines reading, tolerant of half-written and broken lines."""
import json
import os

KINDS = ("run_start", "epoch", "step", "eval", "run_end", "note", "session")


def parse_line(line):
    """The event of one line, or None if the line is not a usable event."""
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(event, dict) or event.get("event") not in KINDS:
        return None
    if event["event"] not in ("note", "session") and not isinstance(event.get("run"), (str, int)):
        return None
    when = event.get("time")
    if not isinstance(when, (int, float)) or isinstance(when, bool) or not 0 <= when < 1e11:
        return None
    return event


class Tail:
    """Returns the events added to a file since the last read."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self._reset()

    def _reset(self):
        self.offset, self.rest, self.inode = 0, b"", None

    def read(self):
        """(events, restarted): restarted is True when the file was truncated or replaced."""
        restarted = False
        try:
            with open(self.path, "rb") as f:
                stat = os.fstat(f.fileno())
                if self.inode is not None and (stat.st_ino != self.inode or stat.st_size < self.offset):
                    self._reset()
                    restarted = True
                self.inode = stat.st_ino
                f.seek(self.offset)
                chunk = f.read()
        except OSError:
            return [], False
        self.offset += len(chunk)
        *lines, self.rest = (self.rest + chunk).split(b"\n")
        events = (parse_line(x.decode("utf-8", errors="replace")) for x in lines)
        return [e for e in events if e], restarted
