"""Unit tests for AILemGend live_telemetry and behavior_tracker."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import live_telemetry
from behavior_tracker import BehaviorTracker


class TestBehaviorTracker(unittest.TestCase):
    """Verify GUI navigation tracking and struggle hint detection."""

    def test_empty_context_and_hint(self) -> None:
        """Empty tracker should return no context and no hint."""
        tracker = BehaviorTracker()
        self.assertEqual(tracker.format_context(), "")
        self.assertIsNone(tracker.get_proactive_hint())

    def test_navigation_and_frequent_views(self) -> None:
        """Tracker should record views, frequency order, and action trail."""
        tracker = BehaviorTracker()
        tracker.record("navigate", "training", "Training Suite")
        tracker.record("navigate", "compiler", "Dataset Compiler")
        tracker.record("navigate", "training", "Training Suite")
        ctx = tracker.format_context()
        self.assertIn("[USER_ACTIVITY_STATE]", ctx)
        self.assertIn("Current View: training", ctx)
        self.assertIn("Frequent Views: training, compiler", ctx)
        self.assertIn("navigate:Training Suite", ctx)

    def test_proactive_hint_on_repeated_errors(self) -> None:
        """Repeated error events should trigger a proactive diagnostic hint."""
        tracker = BehaviorTracker()
        tracker.record("error", "training", "export", "OOM")
        self.assertIsNone(tracker.get_proactive_hint())
        tracker.record("error", "training", "export", "MemoryError")
        hint = tracker.get_proactive_hint()
        self.assertIsNotNone(hint)
        self.assertIn("MemoryError", str(hint))


class TestLiveTelemetry(unittest.TestCase):
    """Verify hardware and active job summarization."""

    def test_summarize_hardware(self) -> None:
        """Hardware summary should format backend, GPU, and VRAM."""
        summary = live_telemetry.summarize_hardware(
            {"backend": "cuda", "gpu_name": "RTX 4090", "vram_used_gb": 4, "vram_total_gb": 24}
        )
        self.assertIn("Backend: cuda", summary)
        self.assertIn("GPU: RTX 4090", summary)
        self.assertIn("VRAM: 4/24 GB", summary)

    def test_summarize_jobs_empty_and_active(self) -> None:
        """Job summary should handle both empty and running job lists."""
        self.assertIn("none running", live_telemetry.summarize_jobs([]))
        summary = live_telemetry.summarize_jobs(
            [{"model_key": "upn_v2", "job_type": "train", "status": "running", "job_id": "j1"}]
        )
        self.assertIn("upn_v2 (train, running, id=j1)", summary)

    def test_fetch_live_ecosystem_context_combines_sources(self) -> None:
        """Combined context should include hardware and running jobs."""
        with (
            patch.object(
                live_telemetry,
                "_resolve_service_url",
                side_effect=["http://127.0.0.1:1", "http://127.0.0.1:2"],
            ),
            patch.object(
                live_telemetry,
                "_fetch_json",
                side_effect=[{"backend": "cuda", "gpu_name": "GTX 1650"}, []],
            ),
        ):
            ctx = live_telemetry.fetch_live_ecosystem_context()
        self.assertIn("[LIVE_ECOSYSTEM_STATE]", ctx)
        self.assertIn("GTX 1650", ctx)
        self.assertIn("none running", ctx)


if __name__ == "__main__":
    unittest.main()
