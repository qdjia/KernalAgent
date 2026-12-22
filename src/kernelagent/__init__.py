"""KernelAgent public CLI entry point."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def project_env(name: str, default=None):
    """Prefer the current prefix while existing .env files migrate."""
    return os.getenv(f"KERNELAGENT_{name}", os.getenv(f"KERNALAGENT_{name}", default))


def main() -> int:
    from .cli.commands import main as dispatch

    return dispatch()
