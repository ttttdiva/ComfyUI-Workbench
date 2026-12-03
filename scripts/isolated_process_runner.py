"""Run an isolated child process with OS-owned file output redirection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[2] != "--":
        return 64

    stdout_path = Path(argv[0])
    stderr_path = Path(argv[1])
    command = argv[3:]
    if not command:
        return 64

    try:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("a", encoding="utf-8", errors="replace") as stdout_file:
            with stderr_path.open("a", encoding="utf-8", errors="replace") as stderr_file:
                try:
                    child = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=stdout_file,
                        stderr=stderr_file,
                        env=os.environ.copy(),
                    )
                except OSError as exc:
                    stderr_file.write(f"isolated child launch failed: {type(exc).__name__}\n")
                    stderr_file.flush()
                    return 127
                return int(child.wait())
    except OSError as exc:
        try:
            with stderr_path.open("a", encoding="utf-8", errors="replace") as stderr_file:
                stderr_file.write(f"isolated process runner failed: {type(exc).__name__}\n")
        except OSError:
            pass
        return 126


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
