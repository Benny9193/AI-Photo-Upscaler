from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class WifiNetwork:
    ssid: str
    bssid: str
    signal_percent: int
    rssi: int
    channel: int | None = None
    radio: str = "Unknown"
    authentication: str = "Unknown"
    encryption: str = "Unknown"
    connected: bool = False
    quality: str = "Unknown"
    band: str = "Unknown"

    def public(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class BleDevice:
    address: str
    name: str = "Unnamed device"
    rssi: int | None = None
    manufacturer: str = "Unknown"
    category: str = "Unidentified"
    service_uuids: list[str] = field(default_factory=list)
    connectable: bool | None = None

    def public(self) -> dict:
        return asdict(self)
