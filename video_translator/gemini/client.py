from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from video_translator.core.errors import VideoTranslatorError


class GeminiClientError(VideoTranslatorError):
    """Raised for Gemini API, response, or configuration errors."""


class GeminiOutputLimitError(GeminiClientError):
    """Raised when Gemini truncates a response because it reached MAX_TOKENS."""


class GeminiRateLimitError(GeminiClientError):
    """Raised for HTTP 429 / RESOURCE_EXHAUSTED so batch mode can rotate keys immediately."""


class GeminiJsonClient:
    """Small provider wrapper that requests JSON and retries transient failures."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.6-flash",
        max_attempts: int = 4,
    ) -> None:
        key = (api_key or "").strip()
        if not key:
            raise GeminiClientError(
                "Thiếu Gemini API key. Nhập key trong ứng dụng hoặc đặt GEMINI_API_KEY trong .env."
            )
        self.model = (model or "gemini-3.6-flash").strip()
        self.max_attempts = max(1, int(max_attempts))
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiClientError(
                "Chưa cài Google Gen AI SDK. Hãy chạy pip install -r requirements.txt."
            ) from exc

        self._types = types
        self._client = genai.Client(api_key=key)

    def generate_json(
        self,
        prompt: str,
        system_instruction: str,
        cancel_event: threading.Event | None = None,
        max_attempts: int | None = None,
        debug_path: Path | None = None,
        max_output_tokens: int = 8192,
        expected_root_key: str | None = None,
    ) -> dict[str, Any]:
        cancel_event = cancel_event or threading.Event()
        max_attempts = max(
            1,
            int(
                max_attempts
                if max_attempts is not None
                else getattr(self, "max_attempts", 4)
            ),
        )
        config = self._types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=max(1024, min(int(max_output_tokens), 8192)),
        )
        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            if cancel_event.is_set():
                raise GeminiClientError("Đã hủy tác vụ Gemini.")
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                response_text = getattr(response, "text", None)
                if not response_text or not response_text.strip():
                    diagnostics = self._response_diagnostics(response)
                    if self._hit_output_limit(response):
                        message = "Gemini đã chạm MAX_TOKENS nhưng không trả về nội dung JSON."
                        if diagnostics:
                            message += f" [{diagnostics}]"
                        saved_path = self._save_raw_response(
                            debug_path, response_text or ""
                        )
                        if saved_path:
                            message += f" {saved_path}"
                        raise GeminiOutputLimitError(message)
                    raise GeminiClientError("Gemini trả về nội dung rỗng.")
                try:
                    return self._parse_json(response_text, expected_root_key=expected_root_key)
                except GeminiClientError as parse_error:
                    diagnostics = self._response_diagnostics(response)
                    saved_path = self._save_raw_response(debug_path, response_text)
                    details = [str(parse_error)]
                    if diagnostics:
                        details.append(diagnostics)
                    if saved_path:
                        details.append(saved_path)
                    message = " ".join(details)
                    if self._hit_output_limit(response):
                        raise GeminiOutputLimitError(message) from parse_error

                    # A normal STOP with malformed JSON or an unexpected root
                    # shape is not an output-limit failure. Give the model one
                    # syntax/shape repair attempt before failing the current request.
                    if cancel_event.is_set():
                        raise GeminiClientError("Đã hủy tác vụ Gemini.") from parse_error
                    repair_system = (
                        "You are a strict JSON syntax and shape repair tool. "
                        "Return exactly one valid JSON object. Preserve all source "
                        "information, IDs, values, and list items. Repair syntax or "
                        "root shape only; do not summarize, translate, infer, or "
                        "change the meaning. Do not include Markdown fences or prose."
                    )
                    expected_shape = (
                        f"The required top-level array field is '{expected_root_key}'. "
                        "If the entire input is an array of records for that field, "
                        f'wrap it as {{"{expected_root_key}": <array>}}. '
                        if expected_root_key
                        else "The expected root type is a JSON object. "
                    )
                    repair_prompt = (
                        "The following response was intended to be a JSON object, "
                        "but its syntax or root JSON type/shape was invalid. "
                        "Repair it and return the complete corrected object. "
                        + expected_shape
                        + f"Validation error: {parse_error}\n\n"
                        + "RESPONSE TO REPAIR:\n"
                        + response_text
                    )
                    repair_config = self._types.GenerateContentConfig(
                        system_instruction=repair_system,
                        response_mime_type="application/json",
                        temperature=0.0,
                        max_output_tokens=max(1024, min(int(max_output_tokens), 8192)),
                    )
                    try:
                        repaired_response = self._client.models.generate_content(
                            model=self.model,
                            contents=repair_prompt,
                            config=repair_config,
                        )
                    except Exception as repair_exc:
                        if self._is_rate_limited(repair_exc):
                            raise GeminiRateLimitError(
                                self._friendly_error(repair_exc)
                            ) from repair_exc
                        raise GeminiClientError(
                            message
                            + " Tự sửa JSON không thành công: "
                            + self._friendly_error(repair_exc)
                        ) from repair_exc

                    repaired_text = getattr(repaired_response, "text", None)
                    if not repaired_text or not repaired_text.strip():
                        if self._hit_output_limit(repaired_response):
                            repair_diagnostics = self._response_diagnostics(
                                repaired_response
                            )
                            raise GeminiOutputLimitError(
                                message
                                + " Lần tự sửa JSON chạm MAX_TOKENS. "
                                + repair_diagnostics
                            ) from parse_error
                        raise GeminiClientError(
                            message + " Gemini không trả nội dung trong lần tự sửa JSON."
                        ) from parse_error

                    try:
                        repaired_value = self._parse_json(repaired_text, expected_root_key=expected_root_key)
                    except GeminiClientError as repair_error:
                        repair_diagnostics = self._response_diagnostics(
                            repaired_response
                        )
                        repair_path = (
                            debug_path.with_suffix(".repair.raw.txt")
                            if debug_path is not None
                            else None
                        )
                        repair_saved = self._save_raw_response(
                            repair_path, repaired_text
                        )
                        repair_details = [
                            message,
                            "Gemini đã thử tự sửa JSON nhưng kết quả vẫn không hợp lệ:",
                            str(repair_error),
                        ]
                        if repair_diagnostics:
                            repair_details.append(repair_diagnostics)
                        if repair_saved:
                            repair_details.append(repair_saved)
                        if self._hit_output_limit(repaired_response):
                            raise GeminiOutputLimitError(
                                " ".join(repair_details)
                            ) from repair_error
                        raise GeminiClientError(
                            " ".join(repair_details)
                        ) from repair_error

                    if debug_path is not None:
                        repaired_path = debug_path.with_suffix(".repaired.json")
                        try:
                            repaired_path.write_text(
                                json.dumps(
                                    repaired_value,
                                    ensure_ascii=False,
                                    indent=2,
                                ),
                                encoding="utf-8",
                                newline="\n",
                            )
                        except OSError:
                            pass
                    return repaired_value
            except Exception as exc:
                if isinstance(exc, GeminiRateLimitError):
                    raise
                if self._is_rate_limited(exc):
                    raise GeminiRateLimitError(self._friendly_error(exc)) from exc
                last_error = exc
                if not self._is_retryable(exc) or attempt >= max_attempts:
                    if isinstance(exc, GeminiClientError):
                        raise
                    raise GeminiClientError(self._friendly_error(exc)) from exc
                delay = min(30, 2 ** (attempt - 1) * 2)
                if cancel_event.wait(delay):
                    raise GeminiClientError("Đã hủy tác vụ Gemini.") from exc
        raise GeminiClientError(self._friendly_error(last_error or RuntimeError("Unknown error")))

    @staticmethod
    def _parse_json(
        text: str,
        expected_root_key: str | None = None,
    ) -> dict[str, Any]:
        cleaned = text.strip()
        fence = chr(96) * 3
        if cleaned.startswith(fence):
            cleaned = re.sub(
                r"^" + re.escape(fence) + r"(?:json)?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = re.sub(r"\s*" + re.escape(fence) + r"$", "", cleaned)
        try:
            value = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise GeminiClientError(
                f"Gemini không trả về JSON hợp lệ (dòng {exc.lineno}, cột {exc.colno})."
            ) from exc

        # Gemini occasionally emits the requested collection as the JSON root
        # array, despite the prompt asking for an object. When the caller knows
        # the one unambiguous collection key, normalize that shape locally.
        if isinstance(value, list) and expected_root_key:
            return {expected_root_key: value}

        if not isinstance(value, dict):
            root_type = "null" if value is None else type(value).__name__
            raise GeminiClientError(
                "Gemini trả về JSON hợp lệ nhưng kiểu dữ liệu gốc là "
                f"'{root_type}'; yêu cầu JSON object."
            )
        return value

    @staticmethod
    def _response_diagnostics(response: Any) -> str:
        """Extract provider metadata useful for diagnosing incomplete JSON output."""
        details: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            finish_reason = getattr(candidates[0], "finish_reason", None)
            if finish_reason is not None:
                details.append(f"finish_reason={finish_reason}")
        usage = getattr(response, "usage_metadata", None)
        total_tokens = getattr(usage, "total_token_count", None) if usage else None
        if total_tokens is not None:
            details.append(f"total_token_count={total_tokens}")
        return f"[Gemini: {'; '.join(details)}]" if details else ""

    @staticmethod
    def _hit_output_limit(response: Any) -> bool:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return False
        finish_reason = getattr(candidates[0], "finish_reason", None)
        return "MAX_TOKENS" in str(finish_reason).upper()

    @staticmethod
    def _save_raw_response(debug_path: Path | None, response_text: str) -> str:
        """Save invalid model output without allowing a disk error to hide the parse error."""
        if debug_path is None:
            return ""
        path = Path(debug_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(response_text, encoding="utf-8", newline="\n")
        except OSError as exc:
            return f"Không lưu được phản hồi gốc ({path}): {exc}"
        return f"Phản hồi Gemini gốc đã lưu: {path}"

    @staticmethod
    def _is_rate_limited(exc: Exception) -> bool:
        """Detect quota/rate-limit responses across Google Gen AI SDK versions."""
        candidates = [exc, getattr(exc, "response", None)]
        for candidate in candidates:
            if candidate is None:
                continue
            for attribute in ("code", "status_code", "status"):
                value = getattr(candidate, attribute, None)
                if value is not None:
                    normalized = str(value).upper()
                    if normalized == "429" or "RESOURCE_EXHAUSTED" in normalized:
                        return True
        message = str(exc).lower()
        return (
            bool(re.search(r"(^|\\D)429($|\\D)", message))
            or "resource_exhausted" in message
            or "too many requests" in message
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        message = str(exc).lower()
        return any(
            marker in message
            for marker in (
                "429", "500", "502", "503", "504",
                "timeout", "timed out", "temporarily unavailable",
                "connection reset", "connection error", "resource exhausted",
            )
        )

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        message = str(exc).strip() or exc.__class__.__name__
        lowered = message.lower()
        if "api_key_invalid" in lowered or "api key not valid" in lowered or "401" in lowered:
            return "Gemini API key không hợp lệ. Hãy kiểm tra GEMINI_API_KEY."
        if "429" in lowered or "resource exhausted" in lowered:
            return f"Gemini đang giới hạn tốc độ hoặc hết quota: {message}"
        if "404" in lowered or "not found" in lowered:
            return f"Không tìm thấy Gemini model hoặc endpoint: {message}"
        return f"Gemini API lỗi: {message}"
