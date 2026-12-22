"""KernalAgent public CLI entry point."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    from .cli.commands import main as dispatch

    return dispatch()
