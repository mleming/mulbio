"""Let an argument-driven stage take its arguments from a JSON file.

Stages 2, 3 and 4/5 are separate scripts with their own argparse parsers, so a config
file sitting beside one of them is read by nothing unless something does this. That is
not hypothetical: the stage-2 pipeline config declared a set of head checkpoints, a
world-dynamics block and six fusion weights, none of which any code read, and a run
against it used defaults throughout while reporting success.

The rule here is that the parser is the only source of truth for what a stage accepts.
Keys are checked against its own destinations rather than a list kept by hand, so a
config cannot name a knob the stage does not have, and this cannot drift from the flags
themselves. Keys beginning with `_` are notes for humans, as in the trainer configs.

Explicit command-line flags still win, because they are parsed after these defaults are
applied.
"""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any

__all__ = ["StageConfigError", "apply_stage_config"]


class StageConfigError(ValueError):
    """A stage config names keys the stage will not read, or cannot be loaded."""


def _parser_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """The destinations `parser` declares, minus the ones a config may not set.

    `_actions` is argparse's own record of what was registered, which is why this is
    read from it rather than from a duplicate list.
    """
    return {a.dest: a for a in parser._actions if a.dest not in {"help", "config"}}


def _coerce(action: argparse.Action, raw: Any, *, stage: str, path: Path) -> Any:
    """Apply the argument's own `type` to a value that came from JSON.

    argparse applies `type` only to strings it parsed itself, so a value arriving
    through `set_defaults` would stay as JSON wrote it -- `out_dir` would be a `str`
    where the stage expects a `Path`, and the failure would surface much later.
    """
    if action.type is None or not callable(action.type):
        return raw
    convert = action.type
    try:
        if isinstance(raw, list):
            return [convert(v) for v in raw]
        return convert(raw)
    except (TypeError, ValueError) as exc:
        name = getattr(convert, "__name__", str(convert))
        raise StageConfigError(
            f"stage {stage}: {path}: {action.dest!r} is {raw!r}, which is not a valid "
            f"{name} ({exc})."
        ) from None


def apply_stage_config(
    parser: argparse.ArgumentParser, argv: list[str], *, stage: str
) -> list[str]:
    """Fold a `--config FILE` in `argv` into `parser`'s defaults; return argv without it.

    Returns `argv` unchanged when it names no config, so a stage keeps working exactly
    as before for callers that pass flags.
    """
    if "--config" not in argv:
        return list(argv)
    idx = argv.index("--config")
    if idx + 1 >= len(argv):
        raise StageConfigError(f"stage {stage}: --config needs a path.")
    path = Path(argv[idx + 1])
    rest = argv[:idx] + argv[idx + 2 :]
    if not path.is_file():
        raise StageConfigError(f"stage {stage}: --config file not found: {path}")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StageConfigError(
            f"stage {stage}: {path} is not valid JSON: {exc}"
        ) from None
    if not isinstance(cfg, dict):
        raise StageConfigError(f"stage {stage}: {path} must hold a JSON object.")

    actions = _parser_actions(parser)
    supplied: dict[str, Any] = {}
    problems: list[str] = []
    for key, value in cfg.items():
        if key.startswith("_"):
            continue
        if key not in actions:
            close = difflib.get_close_matches(key, sorted(actions), n=2, cutoff=0.6)
            hint = (
                f" (did you mean {' or '.join(repr(c) for c in close)}?)"
                if close
                else ""
            )
            problems.append(f"{key!r}: stage {stage} has no such argument{hint}")
            continue
        supplied[key] = value
    if problems:
        raise StageConfigError(
            f"stage {stage}: {len(problems)} unusable key(s) in {path}. They would be "
            "ignored in silence and the run would use defaults:\n  - "
            + "\n  - ".join(problems)
            + "\nPrefix a key with '_' to keep it as a note."
        )

    # `head_ckpts` is a list of "head=path" strings on the command line, but a mapping is
    # the natural shape in JSON, so accept both.
    head = supplied.get("head_ckpts")
    if isinstance(head, dict):
        supplied["head_ckpts"] = [f"{k}={v}" for k, v in head.items()]

    for dest, value in list(supplied.items()):
        supplied[dest] = _coerce(actions[dest], value, stage=stage, path=path)
        # A config that supplies a required argument satisfies it.
        actions[dest].required = False

    parser.set_defaults(**supplied)
    return rest
