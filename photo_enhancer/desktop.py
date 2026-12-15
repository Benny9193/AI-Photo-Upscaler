"""Desktop entry point for the packaged Windows application."""

from __future__ import annotations

import sys
import threading
import webbrowser

import uvicorn

# Absolute imports: PyInstaller runs this file as a script, and it only bundles
# modules it can see being imported.
from photo_enhancer.models import cache_dir
from photo_enhancer.server import app


def _ensure_streams() -> None:
    """A windowed executable has no console, so send output to a log file instead."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    path = cache_dir().parent / "desktop.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    log = open(path, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


def main() -> None:
    _ensure_streams()
    host = "127.0.0.1"
    port = 7860
    address = f"http://{host}:{port}"
    threading.Timer(1.5, lambda: webbrowser.open(address)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
