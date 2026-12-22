"""RAM, swap and GPU memory in GB. Whatever cannot be read is simply absent."""
import os
import re
import shutil
import subprocess
import sys
from collections import deque


def run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def parse_vm_stat(text, total_bytes):
    """(used, total) GB: active + wired + compressed pages."""
    page = re.search(r"page size of (\d+) bytes", text)
    pages = dict(re.findall(r"^(.+?):\s+(\d+)\.", text, re.MULTILINE))
    keys = ("Pages active", "Pages wired down", "Pages occupied by compressor")
    if not page or not total_bytes or not all(k in pages for k in keys):
        return None
    used = sum(int(pages[k]) for k in keys) * int(page.group(1))
    return used / 2**30, total_bytes / 2**30


def parse_swapusage(text):
    m = re.search(r"total = ([\d.,]+)M\s+used = ([\d.,]+)M", text)
    if not m:
        return None
    total, used = (float(x.replace(",", ".")) / 1024 for x in m.groups())
    return used, total


def parse_meminfo(text):
    """{'ram': (used, total), 'swap': (used, total)} in GB."""
    kb = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+) kB", text, re.MULTILINE)}
    out = {}
    if "MemTotal" in kb and "MemAvailable" in kb:
        out["ram"] = ((kb["MemTotal"] - kb["MemAvailable"]) / 2**20, kb["MemTotal"] / 2**20)
    if kb.get("SwapTotal") and "SwapFree" in kb:
        out["swap"] = ((kb["SwapTotal"] - kb["SwapFree"]) / 2**20, kb["SwapTotal"] / 2**20)
    return out


def parse_nvidia(text):
    """Memory summed over all GPUs, from csv lines of 'used, total' in MiB."""
    rows = [re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*", x) for x in text.splitlines()]
    rows = [(int(m.group(1)), int(m.group(2))) for m in rows if m]
    if not rows:
        return None
    return sum(u for u, _ in rows) / 1024, sum(t for _, t in rows) / 1024


def sample():
    out = {}
    if sys.platform == "darwin":
        total = run("sysctl", "-n", "hw.memsize").strip()
        ram = parse_vm_stat(run("vm_stat"), int(total) if total.isdigit() else 0)
        swap = parse_swapusage(run("sysctl", "-n", "vm.swapusage"))
        if ram:
            out["ram"] = ram
        if swap:
            out["swap"] = swap
    elif os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", encoding="ascii", errors="replace") as f:
                out.update(parse_meminfo(f.read()))
        except OSError:
            pass
    if shutil.which("nvidia-smi"):
        gpu = parse_nvidia(run("nvidia-smi", "--query-gpu=memory.used,memory.total",
                               "--format=csv,noheader,nounits"))
        if gpu:
            out["gpu"] = gpu
    return out


class History:
    """The last samples, for the sparklines."""

    def __init__(self):
        self.latest = {}
        self.past = {}

    def add(self, values):
        self.latest = values
        for key, (used, total) in values.items():
            self.record(key, used / total if total else 0.0)

    def record(self, key, ratio):
        self.past.setdefault(key, deque(maxlen=8)).append(ratio)
