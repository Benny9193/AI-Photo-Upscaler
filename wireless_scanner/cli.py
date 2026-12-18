from __future__ import annotations

import argparse
import asyncio
import json

from .scanner import scan_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan nearby Wi-Fi and Bluetooth LE signals.")
    parser.add_argument("--json", action="store_true", help="print machine-readable results instead of opening the app")
    parser.add_argument("--seconds", type=float, default=6, help="BLE scan duration (2–15 seconds)")
    args = parser.parse_args()
    if args.json:
        wifi, ble, errors = asyncio.run(scan_all(max(2, min(15, args.seconds))))
        print(json.dumps({"wifi": [x.public() for x in wifi], "ble": [x.public() for x in ble], "errors": errors}, indent=2))
        return 0
    from .desktop import main as desktop_main

    desktop_main()
    return 0
