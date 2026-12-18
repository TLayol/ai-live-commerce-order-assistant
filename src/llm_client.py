# ==============================================================================
# FILE: src/llm_client.py
# MỤC ĐÍCH: Bộ giao tiếp LLM, quản lý API Key, Timeout, Retry và Mock Fallback
# ==============================================================================
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import os
import time

import httpx
from dotenv import load_dotenv

from backend.schemas import ExtractionResult
from src.parser import fake_extract, parse_json_object
from src.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt

load_dotenv()

RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class ExtractionMetadata:
    """Telemetry metadata emitted for every extraction call (no raw PII or secrets)."""

    model_id: str
    prompt_template_version: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    retry_count: int
    validation_status: str
    error_type: str | None = None


def _attach_meta(exc: Exception, meta: ExtractionMetadata) -> None:
    try:
        setattr(exc, "llm_meta", meta)
    except Exception:
        pass


def _parse_retry_after(header_value: str | None, attempt: int) -> float:
    if header_value is not None:
        stripped = header_value.strip()
        try:
            return min(4.0, max(0.0, float(stripped)))
        except ValueError:
            try:
                dt = parsedate_to_datetime(stripped)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                return min(4.0, max(0.0, delta))
            except (TypeError, ValueError, OverflowError):
                pass
    return 0.5 * (2 ** attempt)


class FakeLLMClient:
    """
    Bộ bóc tách giả lập (Mock Extractor) chạy offline cục bộ:
    - Được kích hoạt khi không có API key hoặc khi chạy bài test tự động.
    - Chạy hoàn toàn bằng code Python, không phụ thuộc vào mạng.
    """

    @property
    def mode(self) -> str:
        return "mock"

    def extract(self, message: str, catalog: list[dict]) -> ExtractionResult:
        return fake_extract(message, catalog)

    def extract_with_meta(self, message: str, catalog: list[dict]) -> tuple[ExtractionResult, ExtractionMetadata]:
        t0 = time.perf_counter()
        result = fake_extract(message, catalog)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        meta = ExtractionMetadata(
            model_id="deterministic-mock",
            prompt_template_version=PROMPT_VERSION,
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            retry_count=0,
            validation_status="valid",
            error_type=None,
        )
        return result, meta


class LLMClient:
    """
    Client kết nối LLM chuẩn OpenAI-compatible (hỗ trợ OpenAI, Ollama, LM Studio):
    - Tự động chuyển đổi giữa chế độ 'api' (khi có key & model) và 'mock' (khi không có key).
    - Timeout có giới hạn và retry có backoff chỉ cho lỗi tạm thời (429/5xx/timeout/network).
    """

    def __init__(self) -> None:
        self.api_key = os.getenv("LLM_API_KEY", "").strip()
        self.model_id = os.getenv("LLM_MODEL_ID", "").strip()
        self.base_url = (os.getenv("LLM_BASE_URL", "").strip() or "https://api.openai.com/v1").rstrip("/")
        self.timeout = max(3, _env_int("LLM_TIMEOUT_SECONDS", 30))
        self.max_retries = min(3, max(0, _env_int("LLM_MAX_RETRIES", 2)))
        self.fake_client = FakeLLMClient()

    @property
    def mode(self) -> str:
        """Kiểm tra chế độ hoạt động: 'api' nếu đã điền đủ key và model, ngược lại là 'mock'."""
        return "api" if self.api_key and self.model_id else "mock"

    def extract(self, message: str, catalog: list[dict]) -> ExtractionResult:
        result, _ = self.extract_with_meta(message, catalog)
        return result

    def extract_with_meta(self, message: str, catalog: list[dict]) -> tuple[ExtractionResult, ExtractionMetadata]:
        if self.mode == "mock":
            return self.fake_client.extract_with_meta(message, catalog)
        return self._extract_api_with_meta(message, catalog)

    def _extract_api(self, message: str, catalog: list[dict]) -> ExtractionResult:
        result, _ = self._extract_api_with_meta(message, catalog)
        return result

    def _extract_api_with_meta(self, message: str, catalog: list[dict]) -> tuple[ExtractionResult, ExtractionMetadata]:
        """Gửi request tới LLM qua HTTP POST với bounded retry cho lỗi tạm thời."""
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_id,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT + f"\nPrompt version: {PROMPT_VERSION}"},
                {"role": "user", "content": build_user_prompt(message, catalog)},
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        t0 = time.perf_counter()
        retries_used = 0

        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    delay = _parse_retry_after(response.headers.get("Retry-After"), attempt)
                    retries_used += 1
                    if delay > 0:
                        time.sleep(delay)
                    continue

                response.raise_for_status()
                body = response.json()
                message_obj = body["choices"][0]["message"]
                if not isinstance(message_obj, dict):
                    raise ValueError("LLM response message must be a JSON object")
                if message_obj.get("refusal") or not isinstance(message_obj.get("content"), str):
                    raise ValueError("LLM response did not contain text content")
                content = message_obj["content"]
                parsed = parse_json_object(content)
                result = ExtractionResult.model_validate(parsed)

                usage = body.get("usage") if isinstance(body, dict) else None
                usage = usage if isinstance(usage, dict) else {}
                input_tokens = int(usage.get("prompt_tokens") or 0)
                output_tokens = int(usage.get("completion_tokens") or 0)
                latency_ms = round((time.perf_counter() - t0) * 1000, 3)

                meta = ExtractionMetadata(
                    model_id=self.model_id,
                    prompt_template_version=PROMPT_VERSION,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    retry_count=retries_used,
                    validation_status="valid",
                    error_type=None,
                )
                return result, meta

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt < self.max_retries:
                    retries_used += 1
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                meta = ExtractionMetadata(
                    model_id=self.model_id,
                    prompt_template_version=PROMPT_VERSION,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=retries_used,
                    validation_status="api_error",
                    error_type=type(exc).__name__,
                )
                _attach_meta(exc, meta)
                raise

            except httpx.HTTPStatusError as exc:
                meta = ExtractionMetadata(
                    model_id=self.model_id,
                    prompt_template_version=PROMPT_VERSION,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=retries_used,
                    validation_status="api_error",
                    error_type=type(exc).__name__,
                )
                _attach_meta(exc, meta)
                raise

            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                meta = ExtractionMetadata(
                    model_id=self.model_id,
                    prompt_template_version=PROMPT_VERSION,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                    input_tokens=0,
                    output_tokens=0,
                    retry_count=retries_used,
                    validation_status="invalid_output",
                    error_type=type(exc).__name__,
                )
                _attach_meta(exc, meta)
                raise

        raise RuntimeError("LLM request exhausted retry attempts")
