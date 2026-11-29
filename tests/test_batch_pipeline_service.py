import tempfile
import threading
import unittest
from pathlib import Path

from video_translator.core.batch_pipeline_service import (
    BatchApiKeysExhaustedError,
    BatchPipelineCancelledError,
    BatchPipelineService,
)


class FakePipeline:
    def __init__(self, factory, **_kwargs):
        self.factory = factory
        self.pipeline_arguments = _kwargs

    def run(self, **kwargs):
        self.factory.run_arguments.append(kwargs)
        self.factory.calls.append(kwargs["gemini_api_key"])
        self.factory.models.append(kwargs["gemini_model"])
        if self.factory.errors:
            error = self.factory.errors.pop(0)
            raise RuntimeError(error)
        return {"video": Path("/output/final.mp4")}


class FakeFactory:
    def __init__(self, errors=None):
        self.errors = list(errors or [])
        self.calls = []
        self.models = []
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

    def test_retries_same_url_with_same_key_until_success(self):
        factory = FakeFactory(["temporary error 1", "temporary error 2"])

        results = self._run(factory)

        self.assertEqual(factory.calls, ["key-one", "key-one", "key-one"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["video"], Path("/output/final.mp4"))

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

    def test_rotates_key_after_five_failures_and_resumes_same_url(self):
        factory = FakeFactory(["failure"] * 5)

        results = self._run(
            factory,
            keys=["key-one", "key-two"],
        )

        self.assertEqual(
            factory.calls,
            ["key-one"] * 5 + ["key-two"],
        )
        self.assertEqual(len(results), 1)


    def test_falls_back_to_lower_model_after_all_keys_fail(self):
        factory = FakeFactory(["failure"] * 5)

        results = self._run(factory, keys=["key-one"])

        self.assertEqual(len(results), 1)
        self.assertEqual(factory.models, ["gemini-3.8-flash"] * 5 + ["gemini-3.6-flash"])
        self.assertEqual(factory.calls, ["key-one"] * 6)

    def test_model_fallback_chain_starts_at_selected_model(self):
        self.assertEqual(
            BatchPipelineService._model_fallback_chain("gemini-3.6-flash"),
            ["gemini-3.6-flash", "gemini-3.5-flash-lite"],
        )

    def test_stops_entire_queue_when_all_keys_are_exhausted(self):
        factory = FakeFactory(["failure"] * 10)

        with self.assertRaises(BatchApiKeysExhaustedError):
            self._run(
                factory,
                urls=["https://youtu.be/abc123", "https://youtu.be/def456"],
                keys=["key-one", "key-two"],
            )

        self.assertEqual(factory.calls, ["key-one"] * 5 + ["key-two"] * 5)

    def test_duplicate_keys_are_not_retried_as_separate_keys(self):
        factory = FakeFactory(["failure"] * 5)

        with self.assertRaises(BatchApiKeysExhaustedError):
            self._run(
                factory,
                keys=["key-one", "key-one", "key-one"],
            )

        self.assertEqual(factory.calls, ["key-one"] * 5)

    def test_api_keys_are_redacted_from_failure_logs(self):
        secret = "secret-key-123"
        factory = FakeFactory([f"invalid API key {secret}"] * 5)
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

        combined = "\\n".join(messages) + str(raised.exception)
        self.assertNotIn(secret, combined)
        self.assertIn("[REDACTED]", combined)

    def test_rejects_invalid_url_before_running_pipeline(self):
        factory = FakeFactory()

        with self.assertRaises(Exception):
            self._run(factory, urls=["https://example.com/not-a-video"])

        self.assertEqual(factory.calls, [])

    def test_cancellation_during_retry_wait_stops_queue(self):
        factory = FakeFactory(["temporary error"])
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
