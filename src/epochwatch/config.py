"""Settings from flags and an optional TOML file."""
import dataclasses
import re

NEEDS_TOML = ("reading --config needs Python 3.11+ or the 'tomli' package; "
              "you can use the flags instead (--metric, --mode, --ref, --accent)")
DEFAULT_ACCENT = "#E8894A"
SEED_SUFFIX = r"^(.+)-s\d+$"  # <group>-s<seed>
HIGHER_IS_BETTER = re.compile(r"acc|f1|auc|bleu|chrf|comet|rouge|precision|recall|reward|score|psnr|iou|map$",
                              re.IGNORECASE)


class ConfigError(Exception):
    pass


@dataclasses.dataclass
class Config:
    metric: str = "val_loss"
    mode: str = "min"
    ref: str | None = None
    accent: str = DEFAULT_ACCENT
    title: str = ""
    labels: dict = dataclasses.field(default_factory=dict)  # run -> display name
    descs: dict = dataclasses.field(default_factory=dict)   # run -> description
    group_by: str = SEED_SUFFIX

    def member(self, name):
        """What tells a run apart inside its group: its name without the group part (wide-s1 -> s1)."""
        found = re.search(self.group_by, name)
        if found:
            start, end = found.span(1 if found.re.groups and found.group(1) is not None else 0)
            return (name[:start] + name[end:]).strip("-_./ ") or name
        return name

    def group(self, name):
        """The group of a run: the first capture of `group_by`, else the whole match.
        A run that does not match is alone."""
        found = re.search(self.group_by, name)
        if not found:
            return ("run", name)
        key = found.group(1) if found.re.groups else None
        return ("group", found.group(0) if key is None else key)


def _toml_module():
    try:
        import tomllib
        return tomllib
    except ImportError:
        pass
    try:
        import tomli
        return tomli
    except ImportError:
        return None


def read_toml(path):
    module = _toml_module()
    if module is None:
        raise ConfigError(NEEDS_TOML)
    try:
        with open(path, "rb") as f:
            return module.load(f)
    except OSError as error:
        raise ConfigError(f"cannot read {path}: {error.strerror}") from None
    except ValueError as error:  # TOMLDecodeError, bad UTF-8
        raise ConfigError(f"{path} is not valid TOML: {error}") from None


def hex_rgb(text):
    h = str(text).strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        raise ConfigError(f"colour must look like #RRGGBB, got {text!r}")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def load(path=None, metric=None, mode=None, ref=None, accent=None, env=None, group_by=None):
    """Flags win over the environment, which wins over the file."""
    data = read_toml(path) if path else {}
    runs = data.get("runs", {})
    if not isinstance(runs, dict) or not all(isinstance(v, dict) for v in runs.values()):
        raise ConfigError("[runs.NAME] entries must be tables")
    name = metric or str(data.get("metric", "val_loss"))
    chosen = mode or data.get("mode") or ("max" if HIGHER_IS_BETTER.search(name) else "min")
    if chosen not in ("min", "max"):
        raise ConfigError(f"mode must be 'min' or 'max', got {chosen!r}")
    colour = accent or (env or {}).get("EPOCHWATCH_ACCENT") or data.get("accent") or DEFAULT_ACCENT
    hex_rgb(colour)
    ref = ref or data.get("ref")
    try:
        re.compile(group_by or SEED_SUFFIX)
    except re.error as error:
        raise ConfigError(f"--group-by is not a valid regular expression: {error}") from None
    return Config(
        group_by=group_by or SEED_SUFFIX, metric=name, mode=chosen, ref=str(ref) if ref else None, accent=colour,
        title=str(data.get("title", "")),
        labels={k: str(v["name"]) for k, v in runs.items() if v.get("name")},
        descs={k: str(v["desc"]) for k, v in runs.items() if v.get("desc")})
