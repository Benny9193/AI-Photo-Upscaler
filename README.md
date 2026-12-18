# ClearWave

ClearWave is a local Windows Wi-Fi and Bluetooth Low Energy scanner designed for people who do not want to interpret radio jargon. It shows the measurements, then explains what they are likely to mean and what action is reasonable.

## What it does

- Scans nearby Wi-Fi access points using the Windows WLAN service.
- Scans nearby Bluetooth LE advertisements using the Windows Bluetooth stack.
- Explains connected signal quality, Wi-Fi security, and obvious channel crowding.
- Labels recognizable BLE device categories while clearly marking uncertain results.
- Saves the latest 50 sessions locally and exports a session to CSV.
- Makes no cloud requests and requires no account.

Signal strength is not exact distance or direction. BLE names and addresses can be missing, randomized, or changed. ClearWave deliberately does not label an unknown device as dangerous.

## Run from source

Requires Windows 10 or 11 and Python 3.10+.

```powershell
python -m pip install -e ".[dev]"
python -m wireless_scanner
```

The desktop launcher opens `http://127.0.0.1:7860`. It is only reachable from this computer.

For JSON output in a terminal:

```powershell
clearwave --json --seconds 6
```

## Windows permissions

- Turn on Bluetooth to scan BLE devices.
- Turn on Wi-Fi to scan access points.
- Windows may require **Settings → Privacy & security → Location → Location services** for nearby Wi-Fi names and scan results.

Permission or hardware failures are shown independently, so Wi-Fi can still work when Bluetooth is unavailable and vice versa.

## Test

```powershell
pytest
ruff check .
```

Tests use recorded scanner output and do not require wireless hardware.

## Package for Windows

```powershell
python -m pip install -e ".[build]"
pyinstaller ClearWave.spec
```

The packaged app is written to `dist/ClearWave/`.
