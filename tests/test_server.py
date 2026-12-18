import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import wireless_scanner.server as server  # noqa: E402
from wireless_scanner.models import BleDevice, WifiNetwork  # noqa: E402

client = TestClient(server.app)


def test_index_and_info():
    assert "ClearWave" in client.get("/").text
    info = client.get("/api/info").json()
    assert info["local_only"] is True
    assert info["name"] == "ClearWave"


def test_scan_endpoint(monkeypatch):
    async def fake_scan(seconds):
        return ([WifiNetwork("Test", "aa:bb:cc:dd:ee:ff", 80, -60, 36, authentication="WPA3-Personal",
                             encryption="CCMP", connected=True, quality="Good", band="5 GHz")],
                [BleDevice("01:02:03:04:05:06", "Watch", -62, "Apple", "Smartwatch")], [])

    monkeypatch.setattr(server, "scan_all", fake_scan)
    monkeypatch.setattr(server, "save_session", lambda session: None)
    result = client.post("/api/scan?seconds=3").json()
    assert result["wifi"][0]["ssid"] == "Test"
    assert result["ble"][0]["category"] == "Smartwatch"
    assert result["score"] > 0


def test_bad_scan_duration():
    assert client.post("/api/scan?seconds=1").status_code == 400


def test_rejects_untrusted_host_header():
    # A DNS-rebinding page would arrive with its own domain in the Host header.
    assert client.get("/api/history", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/info", headers={"host": "127.0.0.1:7860"}).status_code == 200
    assert client.get("/api/info", headers={"host": "localhost:7860"}).status_code == 200


def test_export_escapes_spreadsheet_formulas(monkeypatch):
    session = {
        "id": "abc123", "created_at": "2026-01-01T00:00:00+00:00", "score": 80, "findings": [], "errors": [],
        "wifi": [{"ssid": '=HYPERLINK("http://evil","x")', "bssid": "aa:bb:cc:dd:ee:ff", "rssi": -60,
                  "quality": "Good", "channel": 6, "band": "2.4 GHz", "authentication": "WPA2-Personal"}],
        "ble": [{"name": "@SUM(1,2)", "address": "01:02:03:04:05:06", "rssi": -70,
                 "category": "Unidentified", "manufacturer": "Unknown"}],
    }
    monkeypatch.setattr(server, "load_history", lambda: [session])
    text = client.get("/api/history/abc123/export").text
    assert "'=HYPERLINK" in text
    assert "'@SUM" in text
    assert "-60 dBm (estimated)" in text  # trusted numeric cells stay unchanged
    assert ",=" not in text and ",@" not in text
