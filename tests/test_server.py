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
