from __future__ import annotations

from collections import Counter

from .models import BleDevice, WifiNetwork


def signal_quality(rssi: int | None) -> str:
    if rssi is None:
        return "Unknown"
    if rssi >= -55:
        return "Excellent"
    if rssi >= -67:
        return "Good"
    if rssi >= -75:
        return "Fair"
    return "Weak"


def wifi_band(channel: int | None) -> str:
    if channel is None:
        return "Unknown"
    if channel <= 14:
        return "2.4 GHz"
    if channel <= 177:
        return "5 GHz"
    return "6 GHz"


def security_level(authentication: str, encryption: str) -> tuple[str, str]:
    text = f"{authentication} {encryption}".upper()
    if "OPEN" in text or "NONE" in text:
        return "risk", "Open network — other people nearby may be able to observe unprotected traffic."
    if "WEP" in text or "WPA-PERSONAL" in text or "WPA1" in text:
        return "risk", "Outdated Wi-Fi security — use WPA2 or WPA3 if your router supports it."
    if "WPA3" in text:
        return "good", "Modern WPA3 security is enabled."
    if "WPA2" in text:
        return "good", "WPA2 security is enabled and is still widely supported."
    return "info", "The security type could not be confidently classified."


def build_insights(wifi: list[WifiNetwork], ble: list[BleDevice]) -> list[dict]:
    findings: list[dict] = []
    connected = next((n for n in wifi if n.connected), None)
    if connected:
        if connected.quality == "Weak":
            findings.append({"level": "risk", "title": "Your Wi-Fi signal is weak", "detail":
                "Pages may load slowly or disconnect here. Move closer to the router or reposition it in the open."})
        elif connected.quality == "Fair":
            findings.append({"level": "watch", "title": "Your Wi-Fi signal is usable, but not strong", "detail":
                "Video calls may become unreliable. Try a more central router position before buying new equipment."})
        else:
            findings.append({"level": "good", "title": f"Your Wi-Fi signal is {connected.quality.lower()}", "detail":
                "Signal strength should be sufficient for normal use at this location."})
        level, detail = security_level(connected.authentication, connected.encryption)
        findings.append({"level": level, "title": "Connected network security", "detail": detail})

    channels = Counter(n.channel for n in wifi if n.channel is not None and n.signal_percent >= 30)
    crowded = [(ch, count) for ch, count in channels.items() if count >= 3]
    if crowded:
        ch, count = max(crowded, key=lambda item: item[1])
        findings.append({"level": "watch", "title": f"Channel {ch} looks crowded", "detail":
            f"{count} visible access points use this channel. Congestion can reduce speed even when signal strength is good."})
    if not wifi:
        findings.append({"level": "info", "title": "No Wi-Fi results", "detail":
            "Turn on Wi-Fi and allow Windows location access, then scan again."})
    if ble:
        unnamed = sum(d.name == "Unnamed device" for d in ble)
        detail = f"Found {len(ble)} nearby BLE devices"
        if unnamed:
            detail += f"; {unnamed} do not broadcast a friendly name"
        findings.append({"level": "info", "title": "Bluetooth activity detected", "detail": detail + ". This is normal in most homes and offices."})
    return findings


def health_score(wifi: list[WifiNetwork], findings: list[dict]) -> int:
    connected = next((n for n in wifi if n.connected), None)
    score = 50 if not connected else max(20, min(100, connected.signal_percent))
    score -= sum(15 for f in findings if f["level"] == "risk")
    score -= sum(6 for f in findings if f["level"] == "watch")
    return max(0, min(100, score))
