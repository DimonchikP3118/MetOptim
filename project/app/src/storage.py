import json
from pathlib import Path

from .model import parse_problem


def load_problem(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return parse_problem(json.load(file))


def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
