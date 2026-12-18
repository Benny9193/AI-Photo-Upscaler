from __future__ import annotations

import csv
import io
import platform
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

from . import __version__
from .history import clear_history, load_history, save_session
from .insights import build_insights, health_score
from .scanner import scan_all

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="ClearWave", version=__version__)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info() -> dict:
    return {"name": "ClearWave", "version": __version__, "platform": platform.system(), "local_only": True}


@app.post("/api/scan")
async def run_scan(seconds: float = 6.0) -> dict:
    if not 2 <= seconds <= 15:
        raise HTTPException(400, "Scan duration must be between 2 and 15 seconds.")
    wifi, ble, errors = await scan_all(seconds)
    findings = build_insights(wifi, ble)
    session = {
        "id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "score": health_score(wifi, findings),
        "wifi": [item.public() for item in wifi],
        "ble": [item.public() for item in ble],
        "findings": findings,
        "errors": errors,
    }
    save_session(session)
    return session


@app.get("/api/history")
def history() -> list[dict]:
    return load_history()


@app.delete("/api/history")
def delete_history() -> dict:
    clear_history()
    return {"cleared": True}


def _session(session_id: str) -> dict:
    session = next((item for item in load_history() if item.get("id") == session_id), None)
    if session is None:
        raise HTTPException(404, "Scan session not found.")
    return session


@app.get("/api/history/{session_id}/export")
def export_session(session_id: str) -> Response:
    session = _session(session_id)
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["type", "name", "identifier", "signal", "quality/type", "channel/band", "security/vendor"])
    for item in session["wifi"]:
        writer.writerow(["Wi-Fi", item["ssid"], item["bssid"], f'{item["rssi"]} dBm (estimated)',
                         item["quality"], f'{item["channel"]} / {item["band"]}', item["authentication"]])
    for item in session["ble"]:
        writer.writerow(["Bluetooth LE", item["name"], item["address"],
                         f'{item["rssi"]} dBm' if item["rssi"] is not None else "Unknown",
                         item["category"], "", item["manufacturer"]])
    return Response(output.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="clearwave-{session_id[:8]}.csv"'
    })
