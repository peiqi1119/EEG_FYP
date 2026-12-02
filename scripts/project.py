"""Run common project operations without rebuilding private research outputs."""

import argparse
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def commands(action, port=None, model=None, pattern=None):
    if action != 'run' and (port is not None or model is not None):
        raise ValueError('Port and model are only valid for run.')
    if action != 'test' and pattern is not None:
        raise ValueError('Pattern is only valid for test.')
    if action == 'run':
        port = 8501 if port is None else port
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError('Port must be an integer from 1 to 65535.')
        args = ['main.py', 'serve-prototype', '--port', str(port)]
        if model is not None:
            path = Path(model)
            path = (path if path.is_absolute() else ROOT / path).resolve()
            if not path.is_dir():
                raise ValueError('Model directory does not exist. No model is prepared automatically.')
            args += ['--model', str(path)]
        return [args]
    if action == 'test':
        return [['-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern or 'test_*.py', '-v']]
    if action == 'check':
        return [['main.py', '--help'], ['-m', 'pip', 'check']]
    raise ValueError('Unknown action.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'test', 'check'])
    parser.add_argument('--port', type=int)
    parser.add_argument('--model')
    parser.add_argument('--pattern')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    interpreter = ROOT / ('.venv/Scripts/python.exe' if os.name == 'nt' else '.venv/bin/python')
    if not interpreter.is_file():
        parser.error('Project virtual environment not found. See docs/QUICKSTART.md.')
    try:
        planned = commands(args.action, args.port, args.model, args.pattern)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(dict(action=args.action, working_directory=str(ROOT),
                              interpreter=str(interpreter), commands=planned), indent=2))
        return 0
    try:
        for command in planned:
            result = subprocess.call([str(interpreter), *command], cwd=ROOT)
            if result != 0:
                return result
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
