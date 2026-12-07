"""Launch the checker in its isolated Python environment."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


SKILL = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--runtime", type=Path)
    options, arguments = parser.parse_known_args()
    runtime = options.runtime
    settings = SKILL / "runtime.json"
    if runtime is None and settings.is_file():
        runtime = Path(json.loads(settings.read_text(encoding="utf-8-sig"))["runtime"])
    if runtime is None:
        runtime = Path.cwd() / "work" / "russian-stress-runtime"
    runtime = runtime.resolve()
    python = runtime / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print(
            f"Среда Python для скилла отсутствует в {runtime}. "
            f"Инструкция: {SKILL / 'references' / 'setup.md'}",
            file=sys.stderr,
        )
        return 2
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return subprocess.call(
        [str(python), str(Path(__file__).with_name("check_stress.py")),
         "--runtime", str(runtime), *arguments],
        env=environment,
    )


if __name__ == "__main__":
    raise SystemExit(main())
