"""Unit tests for Android log parsing, burst folding, windowing, and PII redaction."""

import unittest

from autolog.data import (
    SessionSanitizer,
    fold_bursts,
    parse_log_lines,
    sanitize_records,
    scan_for_pii,
    segment_windows,
)


class TestLogParser(unittest.TestCase):
    def test_parse_threadtime_and_buffer_headers(self) -> None:
        lines = [
            "--------- beginning of system",
            "03-14 10:15:02.000  1200  1210 I ActivityTaskManager: START u0 {cmp=com.example.app/.MainActivity}",
            "03-14 10:15:03.250  1200  1210 I ActivityTaskManager: Displayed com.example.app/.MainActivity: +1250ms",
        ]
        records = parse_log_lines(lines, start_line_id=101)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].line_id, 101)
        self.assertEqual(records[0].buffer, "system")
        self.assertEqual(records[0].pid, 1200)
        self.assertEqual(records[0].tid, 1210)
        self.assertEqual(records[0].timestamp_ms, 0)
        self.assertEqual(records[1].line_id, 102)
        self.assertEqual(records[1].timestamp_ms, 1250)
        self.assertEqual(records[1].delta_ms, 1250)

    def test_parse_brief_time_dmesg_and_unparsed(self) -> None:
        lines = [
            "I/ActivityManager( 1245): Start proc 2401:com.example.app/u0a123",
            "03-14 10:15:05.500 E/AndroidRuntime( 2401): FATAL EXCEPTION: main",
            "[  124.502110] usb 1-1: new high-speed USB device",
            "    at com.example.app.MainActivity.onCreate(MainActivity.java:42)",
        ]
        records = parse_log_lines(lines)
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0].tag, "ActivityManager")
        self.assertEqual(records[0].pid, 1245)
        self.assertEqual(records[1].level, "E")
        self.assertEqual(records[1].tag, "AndroidRuntime")
        self.assertEqual(records[2].buffer, "kernel")
        self.assertEqual(records[2].tag, "usb 1-1")
        self.assertEqual(records[3].tag, "UNPARSED")

    def test_clock_jump_preserves_monotonicity(self) -> None:
        lines = [
            "03-14 10:15:10.000  100  100 I SystemServer: Before NTP sync",
            "03-14 10:15:05.000  100  100 I SystemServer: Clock stepped backwards",
            "03-14 10:15:07.000  100  100 I SystemServer: Two seconds later",
        ]
        records = parse_log_lines(lines)
        self.assertEqual(records[0].timestamp_ms, 0)
        self.assertTrue(records[1].clock_adjusted)
        self.assertEqual(records[1].delta_ms, 0)
        self.assertEqual(records[1].timestamp_ms, 0)
        self.assertEqual(records[2].delta_ms, 2000)
        self.assertEqual(records[2].timestamp_ms, 2000)

    def test_burst_folding_and_windowing(self) -> None:
        lines = [
            "[+0ms] I SensorHub: Keepalive ping",
            "[+200ms] I SensorHub: Keepalive ping",
            "[+500ms] I SensorHub: Keepalive ping",
            "[+5000ms] I SensorHub: Keepalive ping",
            "[+26000ms] E SensorHub: Timeout",
        ]
        records = parse_log_lines(lines, start_line_id=10)
        folded = fold_bursts(records, max_gap_ms=1000)
        self.assertEqual(len(folded), 3)
        self.assertEqual(folded[0].line_id, 10)
        self.assertEqual(folded[0].repeat_count, 3)
        self.assertEqual(folded[1].line_id, 13)

        windows = segment_windows(folded, window_ms=20000)
        self.assertEqual(len(windows), 2)
        self.assertEqual([r.line_id for r in windows[0]], [10, 13])
        self.assertEqual([r.line_id for r in windows[1]], [14])


class TestSessionSanitizer(unittest.TestCase):
    def test_consistent_pseudonymization_and_zero_leaks(self) -> None:
        raw_lines = [
            "[+0ms] I Bluetooth: Device discovered A4:5E:60:11:22:33 device_name=\"Alex's Pixel\"",
            "[+1000ms] I Bluetooth: Device discovered B8:27:EB:44:55:66",
            "[+2000ms] E Bluetooth: Pairing timeout A4:5E:60:11:22:33",
            "[+3000ms] I WifiService: connect networkId=4 ssid=\"HomeWifi_5G\" bssid=aa:bb:cc:dd:ee:ff",
            "[+4000ms] I Telematics: vin=1HGCM82633A004352 imei=356938035643809 phone=+1-555-019-2834",
            "[+5000ms] I Auth: user=alice@example.com ip=192.168.1.42 loopback=127.0.0.1 lat=37.4220,lon=-122.0841",
            "[+6000ms] D Http: Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload api_key=sk_live_12345",
        ]
        records = parse_log_lines(raw_lines)
        sanitized, sanitizer = sanitize_records(records)

        # MAC consistency across lines 0 and 2, distinct from line 1
        self.assertIn("<MAC_1>", sanitized[0].message)
        self.assertIn("<BT_NAME_1>", sanitized[0].message)
        self.assertIn("<MAC_2>", sanitized[1].message)
        self.assertIn("<MAC_1>", sanitized[2].message)
        self.assertNotIn("<MAC_2>", sanitized[2].message)

        # Wi-Fi, Automotive, Phone, Network, Secrets
        self.assertIn('ssid="<SSID_1>"', sanitized[3].message)
        self.assertIn("bssid=<BSSID_1>", sanitized[3].message)
        self.assertIn("vin=<VIN_1>", sanitized[4].message)
        self.assertIn("imei=<DEVICE_ID_1>", sanitized[4].message)
        self.assertIn("phone=<PHONE_1>", sanitized[4].message)
        self.assertIn("<EMAIL_1>", sanitized[5].message)
        self.assertIn("ip=<IP_1>", sanitized[5].message)
        self.assertIn("loopback=127.0.0.1", sanitized[5].message)
        self.assertIn("<GPS_1>", sanitized[5].message)
        self.assertIn("Bearer <SECRET>", sanitized[6].message)
        self.assertIn("api_key=<SECRET>", sanitized[6].message)

        # Zero leaks on all sanitized lines
        for rec in sanitized:
            self.assertEqual(scan_for_pii(rec.message), [], f"Leak detected in: {rec.message}")

        self.assertEqual(sanitizer.entity_counts["MAC"], 2)

    def test_scan_for_pii_detects_mixed_secret_leak(self) -> None:
        self.assertIn("SECRET", scan_for_pii("Bearer <SECRET> and Bearer real_leaked_token_123"))
        self.assertEqual(scan_for_pii("Bearer <SECRET> api_key=<SECRET>"), [])

    def test_sanitizer_is_idempotent_on_already_redacted_text(self) -> None:
        sanitizer = SessionSanitizer()
        first = sanitizer.sanitize_text('ssid="CorpWifi" bssid=11:22:33:44:55:66')
        second = sanitizer.sanitize_text(first)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
