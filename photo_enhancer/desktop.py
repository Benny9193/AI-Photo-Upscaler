"""Desktop entry point for the packaged Windows application."""

from __future__ import annotations

import threading
import webbrowser

import uvicorn


def main() -> None:
    host = "127.0.0.1"
    port = 7860
    address = f"http://{host}:{port}"
    threading.Timer(1.5, lambda: webbrowser.open(address)).start()
    uvicorn.run("photo_enhancer.server:app", host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
