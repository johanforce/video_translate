import tempfile
import threading
import unittest
from pathlib import Path

from video_translator.core.batch_pipeline_service import (
    BatchApiKeysExhaustedError,
    BatchPipelineCancelledError,
    BatchPipelineService,
)
from video_translator.gemini.client import GeminiClientError, GeminiRateLimitError


class FakePipeline:
    def __init__(self, factory, **_kwargs):
        self.factory = factory

    def run(self, **kwargs):
        self.factory.run_arguments.append(kwargs)
        self.factory.calls.append(kwargs["gemini_api_key"])
        self.factory.context_models.append(kwargs["gemini_context_model"])
        self.factory.translation_models.append(kwargs["gemini_translation_model"])
        self.factory.whisper_models.append(kwargs["whisper_model"])
        self.factory.batch_sizes.append(kwargs["translation_batch_size"])
        if self.factory.errors:
            raise self.factory.errors.pop(0)
        return {"video": Path("/output/final.mp4")}


class FakeFactory:
    def __init__(self, errors=None):
        self.errors = list(errors or [])
        self.calls = []
        self.context_models = []
        self.translation_models = []
        self.whisper_models = []
        self.batch_sizes = []
        self.run_arguments = []

    def __call__(self, **kwargs):
        return FakePipeline(self, **kwargs)


class BatchPipelineServiceTests(unittest.TestCase):
    def _run(self, factory, urls=None, keys=None, **overrides):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = BatchPipelineService(pipeline_factory=factory)
            arguments = {
                "urls": urls or ["https://youtu.be/abc123"],
                "api_keys": keys or ["key-one"],
                "output_dir": Path(temp_dir),
                "retry_delay_seconds": 0,
            }
            arguments.update(overrides)
            return service.run(**arguments)

    def test_retries_non_429_error_three_times_then_succeeds(self):
        factory = FakeFactory([
            GeminiClientError("temporary error 1"),
            GeminiClientError("temporary error 2"),
            GeminiClientError("temporary error 3"),
        ])

        results = self._run(factory)

        self.assertEqual(factory.calls, ["key-one"] * 4)
        self.assertEqual(len(results), 1)

    def test_switches_key_immediately_on_http_429(self):
        factory = FakeFactory([
            GeminiRateLimitError("Gemini đang giới hạn tốc độ hoặc hết quota: HTTP 429"),
        ])

        results = self._run(factory, keys=["key-one", "key-two"])

        self.assertEqual(factory.calls, ["key-one", "key-two"])
        self.assertEqual(len(results), 1)

    def test_switches_key_after_three_non_429_retries(self):
        factory = FakeFactory([GeminiClientError("temporary error")] * 4)

        results = self._run(factory, keys=["key-one", "key-two"])

        self.assertEqual(factory.calls, ["key-one"] * 4 + ["key-two"])
        self.assertEqual(len(results), 1)

    def test_selected_voice_is_used_for_every_url_in_batch(self):
        factory = FakeFactory()

        self._run(
            factory,
            urls=["https://youtu.be/abc123", "https://youtu.be/def456"],
            voice_id="Hải Đăng",
        )

        self.assertEqual(
            [arguments["voice_id"] for arguments in factory.run_arguments],
            ["Hải Đăng", "Hải Đăng"],
        )

    def test_batch_model_roles_whisper_and_segment_size_are_fixed(self):
        factory = FakeFactory()

        self._run(factory, whisper_model="medium", translation_batch_size=30)

        self.assertEqual(factory.context_models, ["gemini-3.8-flash"])
        self.assertEqual(factory.translation_models, ["gemini-3.5-flash-lite"])
        self.assertEqual(factory.whisper_models, ["medium"])
        self.assertEqual(factory.batch_sizes, [30])
        self.assertEqual(factory.run_arguments[0]["gemini_max_attempts"], 1)

    def test_stops_queue_when_all_keys_fail_after_retry_allowance(self):
        factory = FakeFactory([GeminiClientError("failure")] * 8)

        with self.assertRaises(BatchApiKeysExhaustedError):
            self._run(
                factory,
                urls=["https://youtu.be/abc123", "https://youtu.be/def456"],
                keys=["key-one", "key-two"],
            )

        self.assertEqual(factory.calls, ["key-one"] * 4 + ["key-two"] * 4)

    def test_stops_when_every_key_returns_429(self):
        factory = FakeFactory([
            GeminiRateLimitError("HTTP 429"),
            GeminiRateLimitError("HTTP 429"),
        ])

        with self.assertRaises(BatchApiKeysExhaustedError):
            self._run(factory, keys=["key-one", "key-two"])

        self.assertEqual(factory.calls, ["key-one", "key-two"])

    def test_duplicate_keys_are_not_retried_as_separate_keys(self):
        factory = FakeFactory([GeminiClientError("failure")] * 4)

        with self.assertRaises(BatchApiKeysExhaustedError):
            self._run(
                factory,
                keys=["key-one", "key-one", "key-one"],
            )

        self.assertEqual(factory.calls, ["key-one"] * 4)

    def test_api_keys_are_redacted_from_failure_logs(self):
        secret = "secret-key-123"
        factory = FakeFactory([
            GeminiClientError(f"invalid API key {secret}")
        ] * 4)
        messages = []

        with tempfile.TemporaryDirectory() as temp_dir:
            service = BatchPipelineService(
                pipeline_factory=factory,
                log_callback=messages.append,
            )
            with self.assertRaises(BatchApiKeysExhaustedError) as raised:
                service.run(
                    urls=["https://youtu.be/abc123"],
                    api_keys=[secret],
                    output_dir=Path(temp_dir),
                    retry_delay_seconds=0,
                )

        combined = "\n".join(messages) + str(raised.exception)
        self.assertNotIn(secret, combined)
        self.assertIn("[REDACTED]", combined)

    def test_rejects_invalid_url_before_running_pipeline(self):
        factory = FakeFactory()

        with self.assertRaises(Exception):
            self._run(factory, urls=["https://example.com/not-a-video"])

        self.assertEqual(factory.calls, [])

    def test_cancellation_during_retry_wait_stops_queue(self):
        factory = FakeFactory([GeminiClientError("temporary error")])
        cancel_event = threading.Event()

        def cancel_on_log(message):
            if "Chờ" in message:
                cancel_event.set()

        with tempfile.TemporaryDirectory() as temp_dir:
            service = BatchPipelineService(
                pipeline_factory=factory,
                log_callback=cancel_on_log,
            )
            with self.assertRaises(BatchPipelineCancelledError):
                service.run(
                    urls=["https://youtu.be/abc123"],
                    api_keys=["key-one"],
                    output_dir=Path(temp_dir),
                    retry_delay_seconds=0,
                    cancel_event=cancel_event,
                )

        self.assertEqual(factory.calls, ["key-one"])


if __name__ == "__main__":
    unittest.main()
