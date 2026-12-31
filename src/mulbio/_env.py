"""
Install advice that works on the interpreter actually running.

Every optional-dependency error in this project used to end with a bare
`pip install ...`. On a PEP 668 interpreter - which is what Homebrew, Debian and
Fedora all ship - that command cannot succeed: pip refuses with
`externally-managed-environment` and prints a wall of text about venvs. Telling
someone to run a command that will certainly fail is worse than saying nothing,
because they try it, it fails, and the real fix is buried in pip's output.

So the hint checks for the PEP 668 marker and for an active venv first.
"""

from __future__ import annotations

import sys
from pathlib import Path

__all__ = ["in_virtualenv", "is_externally_managed", "install_hint"]


def in_virtualenv() -> bool:
    """True when running inside a venv or virtualenv."""
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def is_externally_managed() -> bool:
    """True when PEP 668 marks this interpreter as managed by the OS or Homebrew."""
    import sysconfig

    try:
        stdlib = sysconfig.get_path("stdlib")
    except (KeyError, OSError):  # pragma: no cover - exotic sysconfig layouts
        return False
    return bool(stdlib) and (Path(stdlib) / "EXTERNALLY-MANAGED").is_file()


def install_hint(package: str, *, rerun: str = "") -> str:
    """
    How to install `package` here.

    `package` is the pip target, e.g. `mulbio[imaging]` or `-e ".[pages]"`;
    an extras spec is quoted for the shell automatically. Inside a venv, or on an unmanaged interpreter, the plain
    command is right. On a managed one it is not, so the venv route is given
    instead rather than a command that is going to be refused.
    """
    # Shells split on the brackets in an extras spec, so quote it here rather
    # than making every call site embed escaped quotes inside an f-string.
    target = (
        f'"{package}"'
        if ("[" in package and not package.startswith(("-", '"')))
        else package
    )
    plain = f"  pip install {target}"
    if in_virtualenv() or not is_externally_managed():
        return plain
    tail = f"\n  Then re-run {rerun}." if rerun else ""
    return (
        "  This Python is externally managed (Homebrew or the system package\n"
        "  manager), so pip will refuse to install into it. Use a venv:\n"
        "    python3 -m venv .venv\n"
        "    source .venv/bin/activate\n"
        f"    pip install {target}" + tail
    )
