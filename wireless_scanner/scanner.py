from __future__ import annotations

import asyncio
import re
import subprocess
from collections.abc import Callable

from .insights import signal_quality, wifi_band
from .models import BleDevice, WifiNetwork

MANUFACTURERS = {
    0x004C: "Apple", 0x0006: "Microsoft", 0x000F: "Broadcom", 0x0059: "Nordic Semiconductor",
    0x0075: "Samsung", 0x00E0: "Google", 0x0131: "Bose", 0x0157: "Anker Innovations",
}

SERVICE_CATEGORIES = {
    "180d": "Fitness or heart-rate sensor", "180f": "Battery-powered accessory",
    "1812": "Keyboard, mouse, or controller", "181a": "Environmental sensor",
    "1816": "Cycling sensor", "fe9f": "Google Fast Pair accessory", "fd6f": "Exposure notification device",
}


def _run_netsh(*args: str) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(
        ["netsh", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=20, creationflags=flags, check=False,
    )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or "Windows could not scan Wi-Fi."
        raise RuntimeError(message)
    return result.stdout


def _connected_bssid() -> str | None:
    try:
        text = _run_netsh("wlan", "show", "interfaces")
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"^\s*BSSID\s*:\s*([0-9a-f:]{17})\s*$", text, re.I | re.M)
    return match.group(1).lower() if match else None


def parse_wifi_output(text: str, connected_bssid: str | None = None) -> list[WifiNetwork]:
    networks: list[WifiNetwork] = []
    ssid = "Hidden network"
    authentication = encryption = "Unknown"
    current: dict | None = None

    def finish() -> None:
        nonlocal current
        if not current:
            return
        signal = int(current.get("signal", 0))
        rssi = round(signal / 2 - 100)  # Microsoft documents percentage, not dBm; this is an estimate.
        channel = current.get("channel")
        item = WifiNetwork(
            ssid=ssid or "Hidden network", bssid=current["bssid"], signal_percent=signal, rssi=rssi,
            channel=channel, radio=current.get("radio", "Unknown"), authentication=authentication,
            encryption=encryption, connected=current["bssid"].lower() == (connected_bssid or "").lower(),
        )
        item.quality = signal_quality(item.rssi)
        item.band = wifi_band(channel)
        networks.append(item)
        current = None

    for raw in text.splitlines():
        line = raw.strip()
        match = re.match(r"SSID\s+\d+\s*:\s*(.*)", line, re.I)
        if match:
            finish()
            ssid = match.group(1).strip() or "Hidden network"
            continue
        match = re.match(r"Authentication\s*:\s*(.*)", line, re.I)
        if match:
            authentication = match.group(1).strip()
            continue
        match = re.match(r"Encryption\s*:\s*(.*)", line, re.I)
        if match:
            encryption = match.group(1).strip()
            continue
        match = re.match(r"BSSID\s+\d+\s*:\s*([0-9a-f:]{17})", line, re.I)
        if match:
            finish()
            current = {"bssid": match.group(1).lower()}
            continue
        if current:
            match = re.match(r"Signal\s*:\s*(\d+)%", line, re.I)
            if match:
                current["signal"] = int(match.group(1))
            match = re.match(r"Radio type\s*:\s*(.*)", line, re.I)
            if match:
                current["radio"] = match.group(1).strip()
            match = re.match(r"Channel\s*:\s*(\d+)", line, re.I)
            if match:
                current["channel"] = int(match.group(1))
    finish()
    return sorted(networks, key=lambda n: (not n.connected, -n.signal_percent, n.ssid.lower()))


def scan_wifi() -> list[WifiNetwork]:
    try:
        text = _run_netsh("wlan", "show", "networks", "mode=bssid")
    except FileNotFoundError as exc:
        raise RuntimeError("Wi-Fi scanning is only available on Windows.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Windows took too long to return Wi-Fi results.") from exc
    return parse_wifi_output(text, _connected_bssid())


def _category(name: str, uuids: list[str]) -> str:
    lowered = name.lower()
    for word, category in (("airpods", "Headphones"), ("buds", "Headphones"), ("watch", "Smartwatch"),
                           ("fitbit", "Fitness tracker"), ("tile", "Bluetooth tracker"),
                           ("mouse", "Mouse"), ("keyboard", "Keyboard"), ("tv", "Television or streamer")):
        if word in lowered:
            return category
    for uuid in uuids:
        short = uuid.lower().replace("-0000-1000-8000-00805f9b34fb", "").removeprefix("0000")
        if short in SERVICE_CATEGORIES:
            return SERVICE_CATEGORIES[short]
    return "Unidentified"


async def scan_ble(timeout: float = 6.0) -> list[BleDevice]:
    try:
        from bleak import BleakScanner
    except ImportError as exc:
        raise RuntimeError("Bluetooth support is not installed. Run: pip install bleak") from exc
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    devices: list[BleDevice] = []
    for address, pair in found.items():
        device, adv = pair
        manufacturer_ids = list(adv.manufacturer_data)
        manufacturer = MANUFACTURERS.get(manufacturer_ids[0], "Unknown") if manufacturer_ids else "Unknown"
        name = adv.local_name or device.name or "Unnamed device"
        uuids = list(adv.service_uuids or [])
        devices.append(BleDevice(
            address=address, name=name, rssi=adv.rssi, manufacturer=manufacturer,
            category=_category(name, uuids), service_uuids=uuids,
        ))
    return sorted(devices, key=lambda d: d.rssi if d.rssi is not None else -999, reverse=True)


async def scan_all(ble_timeout: float = 6.0, wifi_scanner: Callable = scan_wifi) -> tuple[list[WifiNetwork], list[BleDevice], list[str]]:
    errors: list[str] = []
    wifi_result, ble_result = await asyncio.gather(
        asyncio.to_thread(wifi_scanner), scan_ble(ble_timeout), return_exceptions=True,
    )
    if isinstance(wifi_result, BaseException):
        errors.append(f"Wi-Fi: {wifi_result}")
        wifi: list[WifiNetwork] = []
    else:
        wifi = wifi_result
    if isinstance(ble_result, BaseException):
        errors.append(f"Bluetooth: {ble_result}")
        ble: list[BleDevice] = []
    else:
        ble = ble_result
    return wifi, ble, errors
