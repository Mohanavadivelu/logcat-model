"""Unit tests for Domain Packs, Event Normalizer, Journey Engine, and Six-Gate Validator."""

import json
import unittest

from autolog.data import parse_log_lines, sanitize_records
from autolog.diagnostics import (
    EventNormalizer,
    EvidenceValidator,
    JourneyEngine,
    load_domain_pack,
)


class TestDomainPacksAndJourneyEngine(unittest.TestCase):
    def test_pack_inheritance_chains(self) -> None:
        phone_pack = load_domain_pack("android-phone")
        self.assertEqual(phone_pack.pack_chain, ("android-core", "android-phone"))
        self.assertIn("APP_COLD_START", phone_pack.valid_use_cases)
        self.assertIn("BLUETOOTH_DEVICE_PAIRING", phone_pack.valid_use_cases)
        self.assertIn("WIFI_NETWORK_CONNECT", phone_pack.valid_use_cases)

        auto_pack = load_domain_pack("android-automotive")
        self.assertEqual(auto_pack.pack_chain, ("android-core", "android-automotive"))
        self.assertIn("APP_COLD_START", auto_pack.valid_use_cases)
        self.assertIn("BLUETOOTH_DEVICE_PAIRING", auto_pack.valid_use_cases)
        self.assertIn("BT_PROFILE_CONNECT", auto_pack.valid_use_cases)

    def test_android_core_app_cold_start_success_and_crash(self) -> None:
        pack = load_domain_pack("android-core")
        normalizer = EventNormalizer(pack)
        engine = JourneyEngine(pack)

        # Success
        ok_logs = parse_log_lines(
            [
                "03-14 10:00:00.000 1000 1010 I ActivityTaskManager: START u0 {cmp=com.demo.maps/.Main}",
                "03-14 10:00:00.400 1000 1010 I ActivityManager: Start proc 3100:com.demo.maps/u0a99",
                "03-14 10:00:01.200 1000 1010 I ActivityTaskManager: Displayed com.demo.maps/.Main: +1200ms",
            ],
            start_line_id=10,
        )
        ok_norm = normalizer.normalize(ok_logs)
        ok_journeys = engine.evaluate(ok_norm.events, window_end_ms=1200)
        self.assertEqual(len(ok_journeys), 1)
        self.assertEqual(ok_journeys[0].use_case, "APP_COLD_START")
        self.assertEqual(ok_journeys[0].status, "SUCCESS")

        # Fatal crash
        crash_logs = parse_log_lines(
            [
                "03-14 10:00:00.000 1000 1010 I ActivityTaskManager: START u0 {cmp=com.demo.maps/.Main}",
                "03-14 10:00:00.500 3100 3100 E AndroidRuntime: Process: com.demo.maps, PID: 3100",
            ],
            start_line_id=20,
        )
        crash_norm = normalizer.normalize(crash_logs)
        crash_journeys = engine.evaluate(crash_norm.events, window_end_ms=500)
        self.assertEqual(len(crash_journeys), 1)
        self.assertEqual(crash_journeys[0].status, "FAILED")
        self.assertEqual(crash_journeys[0].failure_stage, "PROCESS_INIT")
        self.assertEqual(crash_journeys[0].error_code, "FATAL_EXCEPTION")

    def test_android_phone_wifi_connect_failure_and_confounder(self) -> None:
        pack = load_domain_pack("android-phone")
        normalizer = EventNormalizer(pack)
        engine = JourneyEngine(pack)

        # Wi-Fi AssocReject failure
        raw = parse_log_lines(
            [
                "[+0ms] I WifiService: connect networkId=4 ssid=\"Home5G\" bssid=AA:BB:CC:DD:EE:FF",
                "[+300ms] I WifiClientModeImpl: Associating bssid=AA:BB:CC:DD:EE:FF",
                "[+1850ms] W WifiClientModeImpl: AssocRejectEvent bssid=AA:BB:CC:DD:EE:FF status=17",
            ],
            start_line_id=201,
        )
        sanitized, _ = sanitize_records(raw)
        norm = normalizer.normalize(sanitized)
        journeys = engine.evaluate(norm.events, window_end_ms=1850)
        self.assertEqual(len(journeys), 1)
        self.assertEqual(journeys[0].use_case, "WIFI_NETWORK_CONNECT")
        self.assertEqual(journeys[0].status, "FAILED")
        self.assertEqual(journeys[0].failure_stage, "ASSOCIATION")
        self.assertEqual(journeys[0].error_code, "WIFI_ASSOC_REJECTED")

        # Negative/confounder: periodic background scan only -> 0 journeys
        scan_logs = parse_log_lines(
            ["[+0ms] I WifiScanningService: Starting periodic background scan"]
        )
        scan_norm = normalizer.normalize(scan_logs)
        scan_journeys = engine.evaluate(scan_norm.events, window_end_ms=1000)
        self.assertEqual(scan_journeys, [])

    def test_android_automotive_bt_concurrent_pairing_and_guards(self) -> None:
        pack = load_domain_pack("android-automotive")
        normalizer = EventNormalizer(pack)
        engine = JourneyEngine(pack)

        # Concurrent pairing: MAC_1 succeeds, MAC_2 times out
        raw = parse_log_lines(
            [
                "[+0ms] I DCSM: Bluetooth discovery started",
                "[+1000ms] I Bluetooth: Device discovered A4:5E:60:11:22:33",
                "[+1500ms] I Bluetooth: Device discovered B8:27:EB:44:55:66",
                "[+2000ms] I Bluetooth: Pairing initiated A4:5E:60:11:22:33",
                "[+2500ms] I Bluetooth: Pairing initiated B8:27:EB:44:55:66",
                "[+4500ms] I Bluetooth: Bond state changed to BONDED A4:5E:60:11:22:33",
                "[+17500ms] E Bluetooth: Pairing timeout B8:27:EB:44:55:66",
            ],
            start_line_id=101,
        )
        sanitized, _ = sanitize_records(raw)
        norm = normalizer.normalize(sanitized)
        journeys = engine.evaluate(norm.events, window_end_ms=17500)
        by_mac = {j.correlation_id: j for j in journeys if j.use_case == "BLUETOOTH_DEVICE_PAIRING"}
        self.assertEqual(set(by_mac.keys()), {"<MAC_1>", "<MAC_2>"})
        self.assertEqual(by_mac["<MAC_1>"].status, "SUCCESS")
        self.assertEqual(by_mac["<MAC_2>"].status, "FAILED")
        self.assertEqual(by_mac["<MAC_2>"].failure_stage, "PAIRING")
        self.assertEqual(by_mac["<MAC_2>"].error_code, "PAIRING_TIMEOUT")

        # Device discovered but NOT paired over a 20s window -> must NOT falsely mark PAIRING_TIMEOUT
        disc_only = parse_log_lines(
            [
                "[+0ms] I DCSM: Bluetooth discovery started",
                "[+1000ms] I Bluetooth: Device discovered A4:5E:60:11:22:33",
                "[+20000ms] I SystemUI: Screen dimmed",
            ]
        )
        disc_san, _ = sanitize_records(disc_only)
        disc_journeys = engine.evaluate(
            normalizer.normalize(disc_san).events, window_end_ms=20000
        )
        self.assertEqual(len(disc_journeys), 1)
        self.assertEqual(disc_journeys[0].status, "IN_PROGRESS")

        # Short incomplete pairing window (5s < 15s timeout) -> must stay IN_PROGRESS
        short_pair = parse_log_lines(
            [
                "[+0ms] I Bluetooth: Pairing initiated A4:5E:60:11:22:33",
                "[+5000ms] I Bluetooth: Bond state changed to BONDING A4:5E:60:11:22:33",
            ]
        )
        short_san, _ = sanitize_records(short_pair)
        short_journeys = engine.evaluate(
            normalizer.normalize(short_san).events, window_end_ms=5000
        )
        self.assertEqual(short_journeys[0].status, "IN_PROGRESS")

        # Auto-reconnect confounder -> suppressed from BLUETOOTH_DEVICE_PAIRING
        auto_rec = parse_log_lines(
            [
                "[+0ms] I DCSM: Auto-reconnect triggered for A4:5E:60:11:22:33",
                "[+500ms] I Bluetooth: Bond state changed to BONDED A4:5E:60:11:22:33",
            ]
        )
        auto_san, _ = sanitize_records(auto_rec)
        auto_journeys = engine.evaluate(
            normalizer.normalize(auto_san).events, window_end_ms=1000
        )
        self.assertEqual(auto_journeys, [])

    def test_automotive_hfp_profile_failure(self) -> None:
        pack = load_domain_pack("android-automotive")
        normalizer = EventNormalizer(pack)
        engine = JourneyEngine(pack)

        logs = parse_log_lines(
            [
                "[+0ms] I DCSM: Connecting HFP A4:5E:60:11:22:33",
                "[+4000ms] E HeadsetClientService: HFP connection failed A4:5E:60:11:22:33",
            ]
        )
        san, _ = sanitize_records(logs)
        journeys = engine.evaluate(normalizer.normalize(san).events, window_end_ms=4000)
        self.assertEqual(len(journeys), 1)
        self.assertEqual(journeys[0].use_case, "BT_PROFILE_CONNECT")
        self.assertEqual(journeys[0].status, "FAILED")
        self.assertEqual(journeys[0].error_code, "HFP_CONNECTION_FAILED")


class TestEvidenceValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.pack = load_domain_pack("android-automotive")
        self.normalizer = EventNormalizer(self.pack)
        self.engine = JourneyEngine(self.pack)
        self.validator = EvidenceValidator(self.pack)

        raw = parse_log_lines(
            [
                "[+0ms] I DCSM: Bluetooth discovery started",
                "[+1000ms] I Bluetooth: Device discovered A4:5E:60:11:22:33",
                "[+2000ms] I Bluetooth: Pairing initiated A4:5E:60:11:22:33",
                "[+17000ms] E Bluetooth: Pairing timeout A4:5E:60:11:22:33",
            ],
            start_line_id=101,
        )
        self.logs, _ = sanitize_records(raw)
        self.norm = self.normalizer.normalize(self.logs)
        self.journeys = self.engine.evaluate(self.norm.events, window_end_ms=17000)

    def test_happy_path_hybrid_passes(self) -> None:
        payload = {
            "use_case": "BLUETOOTH_DEVICE_PAIRING",
            "status": "FAILED",
            "failure_stage": "PAIRING",
            "error_code": "PAIRING_TIMEOUT",
            "evidence": [
                {"line_id": 103, "supports": "BT_PAIRING_STARTED"},
                {"line_id": 104, "supports": "BT_PAIRING_FAILED"},
            ],
            "explanation": "Pairing started for <MAC_1> and timed out after 15 seconds.",
            "root_cause_hypothesis": "Remote device did not finish pairing in time.",
            "unknowns": ["Remote phone logs are unavailable."],
            "confidence": None,
        }
        raw_out = f"<|json_start|>{json.dumps(payload)}<|json_end|>"
        report = self.validator.validate(
            raw_out,
            input_logs=self.logs,
            platform_profile="android_automotive",
            software_version="HU_5.2.1",
            normalized_events=self.norm.events,
            deterministic_journeys=self.journeys,
        )
        self.assertEqual(report.validation.status, "PASSED")
        self.assertEqual(report.validation.authoritative_source, "hybrid")
        self.assertEqual(report.status, "FAILED")
        self.assertEqual([e.line_id for e in report.evidence], [103, 104])
        self.assertIsNone(report.confidence)

    def test_gate1_malformed_json_rejected(self) -> None:
        report = self.validator.validate(
            "<|json_start|>{\"use_case\": \"BLUETOOTH_DEVICE_PAIRING\", broken<|json_end|>",
            input_logs=self.logs,
            platform_profile="android_automotive",
        )
        self.assertEqual(report.validation.status, "REJECTED_SCHEMA")
        self.assertEqual(report.status, "UNKNOWN")

    def test_gate2_invalid_taxonomy_rejected(self) -> None:
        payload = {
            "use_case": "NON_EXISTENT_USE_CASE",
            "status": "FAILED",
            "evidence": [{"line_id": 104, "supports": "BT_PAIRING_FAILED"}],
            "explanation": "Bad use case.",
            "unknowns": [],
        }
        report = self.validator.validate(
            json.dumps(payload),
            input_logs=self.logs,
            platform_profile="android_automotive",
        )
        self.assertEqual(report.validation.status, "REJECTED_SCHEMA")
        self.assertEqual(report.status, "UNKNOWN")

    def test_gate3_hallucinated_line_id_downgraded(self) -> None:
        payload = {
            "use_case": "BLUETOOTH_DEVICE_PAIRING",
            "status": "FAILED",
            "failure_stage": "PAIRING",
            "error_code": "PAIRING_TIMEOUT",
            "evidence": [{"line_id": 999, "supports": "BT_PAIRING_FAILED"}],
            "explanation": "Hallucinated line.",
            "unknowns": [],
        }
        # Without deterministic journeys -> DOWNGRADED_TO_UNKNOWN with zero hallucinated IDs
        report = self.validator.validate(
            json.dumps(payload),
            input_logs=self.logs,
            platform_profile="android_automotive",
        )
        self.assertEqual(report.validation.status, "DOWNGRADED_TO_UNKNOWN")
        self.assertEqual(report.evidence, ())
        self.assertEqual(report.status, "UNKNOWN")

    def test_gate4_ungrounded_event_on_wrong_line_downgraded(self) -> None:
        payload = {
            "use_case": "BLUETOOTH_DEVICE_PAIRING",
            "status": "FAILED",
            "failure_stage": "PAIRING",
            "error_code": "PAIRING_TIMEOUT",
            "evidence": [{"line_id": 101, "supports": "BT_PAIRING_FAILED"}],  # 101 is discovery!
            "explanation": "Wrong line cited.",
            "unknowns": [],
        }
        report = self.validator.validate(
            json.dumps(payload),
            input_logs=self.logs,
            platform_profile="android_automotive",
            normalized_events=self.norm.events,
            deterministic_journeys=self.journeys,
        )
        self.assertEqual(report.validation.status, "DOWNGRADED_TO_DETERMINISTIC")
        self.assertEqual(report.validation.authoritative_source, "deterministic")
        self.assertEqual(report.status, "FAILED")
        # Verified deterministic evidence replaces bad model evidence
        self.assertIn(104, [e.line_id for e in report.evidence])

    def test_gate5_state_contradiction_downgraded_to_deterministic(self) -> None:
        payload = {
            "use_case": "BLUETOOTH_DEVICE_PAIRING",
            "status": "SUCCESS",  # Contradicts authoritative FAILED!
            "evidence": [{"line_id": 103, "supports": "BT_PAIRING_STARTED"}],
            "explanation": "Wrongly claimed success.",
            "unknowns": [],
        }
        report = self.validator.validate(
            json.dumps(payload),
            input_logs=self.logs,
            platform_profile="android_automotive",
            normalized_events=self.norm.events,
            deterministic_journeys=self.journeys,
        )
        self.assertEqual(report.validation.status, "DOWNGRADED_TO_DETERMINISTIC")
        self.assertEqual(report.status, "FAILED")
        self.assertEqual(report.error_code, "PAIRING_TIMEOUT")

    def test_gate6_strips_uncalibrated_confidence_and_supports_model_only_ood(self) -> None:
        ood_logs = parse_log_lines(
            ["[+0ms] E VendorCustomStack: Proprietary handshake failure code=0x42"],
            start_line_id=50,
        )
        payload = {
            "use_case": "UNKNOWN",
            "status": "FAILED",
            "evidence": [{"line_id": 50, "supports": "PROPRIETARY_HANDSHAKE_FAILURE"}],
            "explanation": "Observed proprietary handshake failure in VendorCustomStack.",
            "root_cause_hypothesis": "Vendor stack rejected handshake.",
            "unknowns": [],
            "confidence": 0.99,
        }
        report = self.validator.validate(
            json.dumps(payload),
            input_logs=ood_logs,
            platform_profile="android_phone",
            unmapped_tags=["VendorCustomStack"],
        )
        self.assertEqual(report.validation.status, "PASSED_MODEL_ONLY")
        self.assertEqual(report.validation.authoritative_source, "model_only")
        self.assertEqual(report.validation.unmapped_tags, ("VendorCustomStack",))
        self.assertIsNone(report.confidence)
        self.assertTrue(len(report.unknowns) >= 1)


if __name__ == "__main__":
    unittest.main()
