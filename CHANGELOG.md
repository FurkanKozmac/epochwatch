# Changelog

## 0.1.0 (2026-12-23)

First release.

- Terminal dashboard fed by a JSON Lines event file: run list, braille chart, epoch table,
  summary, events and a status bar with memory and time left.
- Header block with the model and run settings, from an optional `session` event.
- `Logger` for training code, and a Hugging Face Trainer callback example.
- Run groups (`<group>-s<seed>`, or `--group-by REGEX`) with one colour family per group.
- Early-stopped runs count as finished.
- `--snapshot`, `--demo`, `--speed`, `--demo-start`, `--version`, TOML settings.
- No dependencies. Python 3.10+, macOS and Linux.
