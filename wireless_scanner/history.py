from __future__ import annotations

import json
import os
from pathlib import Path


def data_dir() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return root / "ClearWave"


def history_path() -> Path:
    return data_dir() / "history.json"


def load_history() -> list[dict]:
    try:
        value = json.loads(history_path().read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_session(session: dict, limit: int = 50) -> None:
    path = history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    history = [session, *load_history()][:limit]
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temp.replace(path)


def clear_history() -> None:
    try:
        history_path().unlink()
    except FileNotFoundError:
        pass
