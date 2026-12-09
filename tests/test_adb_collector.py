"""Unit tests for automated ADB dataset collector (window pruning, sample building, app discovery)."""

import subprocess
import unittest
from unittest.mock import patch

from autolog.data import parse_log_lines
from autolog.data.adb_collector import (
    build_sample_from_capture,
    discover_launchable_activities,
    select_diagnostic_window_lines,
)
from autolog.inference import HybridDiagnosticPipeline


class TestAdbCollector(unittest.TestCase):
    def test_select_diagnostic_window_lines_preserves_anchors_and_caps_size(self) -> None:
        raw = [f"[+{i * 10}ms] I NoiseTag: chatter {i}" for i in range(100)]
        raw[10] = "[+100ms] I ActivityTaskManager: START u0 {cmp=com.android.settings/.Settings}"
        raw[85] = "[+850ms] I ActivityTaskManager: Displayed com.android.settings/.Settings: +750ms"
        records = parse_log_lines(raw, start_line_id=1)

        pruned = select_diagnostic_window_lines(records, anchor_line_ids={11, 86}, max_lines=20, context_radius=1)
        self.assertLessEqual(len(pruned), 20)
        kept_ids = {r.line_id for r in pruned}
        self.assertIn(11, kept_ids)
        self.assertIn(86, kept_ids)
        # Context lines immediately adjacent to anchor 11 should be kept
        self.assertIn(10, kept_ids)
        self.assertIn(12, kept_ids)

    def test_build_sample_from_real_api37_crash_and_rejected_launch(self) -> None:
        pipe = HybridDiagnosticPipeline.from_profile("android-phone")

        # 1. Invalid activity launch (result code=-92)
        rej_lines = [
            "12-10 00:58:25.550   677  1400 I ActivityTaskManager: START u0 {flg=0x10000000 cmp=com.android.settings/.Missing} result code=-92",
        ]
        sample_rej, _ = build_sample_from_capture(
            rej_lines,
            pipeline=pipe,
            sample_id="TEST_REJ",
            session_id="sess_rej",
            scenario_name="settings_invalid",
            android_api=37,
            software_version="CE2A",
            device_group="pixel8",
        )
        self.assertEqual(sample_rej.expected_output["use_case"], "APP_COLD_START")
        self.assertEqual(sample_rej.expected_output["status"], "FAILED")
        self.assertEqual(sample_rej.expected_output["error_code"], "ACTIVITY_START_REJECTED")

        # 2. Standalone runtime crash (no START u0 -> APP_RUNTIME_SESSION)
        crash_lines = [
            "12-10 00:58:57.390  8655  8655 E AndroidRuntime: FATAL EXCEPTION: main",
            "12-10 00:58:57.391  8655  8655 E AndroidRuntime: Process: com.android.settings, PID: 8655",
            "12-10 00:58:57.419   677  1250 W ActivityTaskManager:   Force finishing activity com.android.settings/.Settings",
        ]
        sample_crash, _ = build_sample_from_capture(
            crash_lines,
            pipeline=pipe,
            sample_id="TEST_CRASH",
            session_id="sess_crash",
            scenario_name="settings_crash",
            android_api=37,
            software_version="CE2A",
            device_group="pixel8",
        )
        self.assertEqual(sample_crash.expected_output["use_case"], "APP_RUNTIME_SESSION")
        self.assertEqual(sample_crash.expected_output["status"], "FAILED")
        self.assertEqual(sample_crash.expected_output["error_code"], "FATAL_EXCEPTION")

        # 3. Android API 37 Wi-Fi enable -> connected broadcast
        wifi_lines = [
            "12-10 00:58:29.305   677  2085 I WifiService: setWifiEnabled package=com.android.shell uid=2000 enable=true",
            "12-10 00:58:34.079   677  1080 D ConnectivityService: Sending CONNECTED broadcast for type 1 [103 WIFI] isDefaultNetwork=true",
        ]
        sample_wifi, _ = build_sample_from_capture(
            wifi_lines,
            pipeline=pipe,
            sample_id="TEST_WIFI",
            session_id="sess_wifi",
            scenario_name="wifi_ok",
            android_api=37,
            software_version="CE2A",
            device_group="pixel8",
        )
        self.assertEqual(sample_wifi.expected_output["use_case"], "WIFI_NETWORK_CONNECT")
        self.assertEqual(sample_wifi.expected_output["status"], "SUCCESS")

    def test_discover_launchable_activities_parses_query_output(self) -> None:
        mock_stdout = """3 activities found:
  Activity #0:
    priority=0 preferredOrder=0 match=0x108000
    com.example.random/.Main
  Activity #1:
    priority=0 preferredOrder=0 match=0x108000
    com.android.settings/.Settings
  Activity #2:
    priority=0 preferredOrder=0 match=0x108000
    com.google.android.contacts/com.android.contacts.activities.PeopleActivity
"""
        fake_proc = subprocess.CompletedProcess(args=["adb"], returncode=0, stdout=mock_stdout, stderr="")
        with patch("autolog.data.adb_collector._adb_run", return_value=fake_proc):
            apps = discover_launchable_activities("adb", max_apps=3)
        self.assertEqual(apps[0], ("com.android.settings", "com.android.settings/.Settings"))
        self.assertEqual(
            apps[1],
            ("com.google.android.contacts", "com.google.android.contacts/com.android.contacts.activities.PeopleActivity"),
        )
        self.assertEqual(apps[2], ("com.example.random", "com.example.random/.Main"))


if __name__ == "__main__":
    unittest.main()
