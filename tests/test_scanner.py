from wireless_scanner.insights import build_insights, security_level, signal_quality, wifi_band
from wireless_scanner.models import WifiNetwork
from wireless_scanner.scanner import parse_wifi_output

SAMPLE = """
SSID 1 : Home
    Authentication          : WPA2-Personal
    Encryption              : CCMP
    BSSID 1                 : aa:bb:cc:dd:ee:ff
         Signal             : 86%
         Radio type         : 802.11ax
         Channel            : 36
SSID 2 : Cafe
    Authentication          : Open
    Encryption              : None
    BSSID 1                 : 11:22:33:44:55:66
         Signal             : 42%
         Radio type         : 802.11n
         Channel            : 6
"""


def test_parse_wifi_output():
    networks = parse_wifi_output(SAMPLE, "aa:bb:cc:dd:ee:ff")
    assert len(networks) == 2
    assert networks[0].ssid == "Home"
    assert networks[0].connected is True
    assert networks[0].rssi == -57
    assert networks[0].band == "5 GHz"
    assert networks[1].authentication == "Open"


def test_plain_language_classification():
    assert signal_quality(-52) == "Excellent"
    assert signal_quality(-70) == "Fair"
    assert signal_quality(-82) == "Weak"
    assert wifi_band(6) == "2.4 GHz"
    assert wifi_band(149) == "5 GHz"
    assert security_level("Open", "None")[0] == "risk"
    assert security_level("WPA3-Personal", "CCMP")[0] == "good"


def test_insights_explain_weak_connected_network():
    network = WifiNetwork("Home", "aa:bb:cc:dd:ee:ff", 32, -84, 6, authentication="WPA2-Personal",
                          encryption="CCMP", connected=True, quality="Weak", band="2.4 GHz")
    findings = build_insights([network], [])
    assert any("weak" in item["title"].lower() for item in findings)
    assert any("WPA2" in item["detail"] for item in findings)
