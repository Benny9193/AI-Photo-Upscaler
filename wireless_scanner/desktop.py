from __future__ import annotations

import os
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from wireless_scanner.server import app


def _ensure_streams() -> None:
    if sys.stdout is not None and sys.stderr is not None:
        return
    root = Path(os.environ.get("LOCALAPPDATA", ".")) / "ClearWave"
    root.mkdir(parents=True, exist_ok=True)
    log = open(root / "desktop.log", "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


def main() -> None:
    _ensure_streams()
    address = "http://127.0.0.1:7860"
    threading.Timer(1.0, lambda: webbrowser.open(address)).start()
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")


if __name__ == "__main__":
    main()
