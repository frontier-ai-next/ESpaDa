"""Calls OpenAI-compatible multimodal VLM endpoints."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import math
import os
import threading
import time

from ..configuration.runtime import VlmLoadBalancingConfig
from .vlm_endpoints import (
    VlmEndpointLease,
    VlmEndpointPool,
    model_names_from_environment,
)


class VlmOutputTruncated(ValueError):
    """The endpoint reached its output limit before finishing the reply."""


@dataclass(frozen=True)
class VlmClientConfig:
    """Stores the endpoint, model, temperature, and retry settings."""

    base_url: str
    api_key: str
    model_names: tuple[str, ...]
    temperature: float
    timeout_seconds: float
    max_attempts: int
    retry_backoff_seconds: float
    max_tokens: int | None = None
    reasoning_enabled: bool | None = None
    structured_output: bool = False


class VlmRequestGate:
    """Bounds concurrent VLM requests and reports process-wide activity."""

    semaphore: threading.BoundedSemaphore
    state_lock: threading.Lock
    active_requests: int
    maximum_active_requests: int

    def __init__(self, maximum_concurrency: int) -> None:
        if maximum_concurrency <= 0:
            raise ValueError("maximum VLM concurrency must be positive")
        self.semaphore = threading.BoundedSemaphore(maximum_concurrency)
        self.state_lock = threading.Lock()
        self.active_requests = 0
        self.maximum_active_requests = 0

    def acquire(self) -> tuple[float, int]:
        """Waits for one request slot and returns wait time and active count."""

        started_at = time.monotonic()
        self.semaphore.acquire()
        wait_seconds = time.monotonic() - started_at
        with self.state_lock:
            self.active_requests += 1
            self.maximum_active_requests = max(
                self.maximum_active_requests,
                self.active_requests,
            )
            return wait_seconds, self.active_requests

    def release(self) -> None:
        """Releases one request slot after updating the active count."""

        with self.state_lock:
            self.active_requests -= 1
        self.semaphore.release()


class VlmClient:
    """Sends multimodal chat completions through a shared endpoint pool."""

    config: VlmClientConfig
    logger: logging.Logger
    gate: VlmRequestGate
    session_factory: object
    sessions: threading.local
    request_error_type: type[Exception]
    pool: VlmEndpointPool

    def __init__(
        self,
        config: VlmClientConfig,
        logger: logging.Logger | None = None,
        gate: VlmRequestGate | None = None,
        session_factory: object | None = None,
        pool: VlmEndpointPool | None = None,
    ) -> None:
        import requests

        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.gate = gate or VlmRequestGate(1)
        self.session_factory = session_factory or requests.Session
        self.sessions = threading.local()
        self.request_error_type = requests.RequestException
        self.pool = pool or VlmEndpointPool(
            config.model_names, VlmLoadBalancingConfig(), self.logger,
        )

    def complete(
        self,
        system_prompt: str | None,
        user_prompt: str,
        image_bytes: bytes,
        request_label: str | None = None,
        *,
        json_object_on_truncation: bool = False,
        response_schema: dict[str, object] | None = None,
    ) -> str:
        return self.complete_with_images(
            system_prompt,
            user_prompt,
            [image_bytes],
            request_label,
            json_object_on_truncation=json_object_on_truncation,
            response_schema=response_schema,
        )

    def complete_with_images(
        self,
        system_prompt: str | None,
        user_prompt: str,
        images: list[bytes],
        request_label: str | None = None,
        *,
        json_object_on_truncation: bool = False,
        response_schema: dict[str, object] | None = None,
    ) -> str:
        """Returns assistant text for a prompt with ordered JPEG images."""

        messages: list[dict[str, object]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        user_content: list[dict[str, object]] = [
            {"type": "text", "text": user_prompt}
        ]
        for image_bytes in images:
            encoded_image = base64.b64encode(image_bytes).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded_image}"
                    },
                }
            )
        messages.append(
            {
                "role": "user",
                "content": user_content,
            }
        )
        payload: dict[str, object] = {
            "messages": messages,
            "temperature": self.config.temperature,
        }
        if self.config.reasoning_enabled is None:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            payload["reasoning"] = {"enabled": self.config.reasoning_enabled}
        if self.config.max_tokens is not None:
            payload["max_tokens"] = self.config.max_tokens
        if self.config.structured_output and response_schema is not None:
            payload['response_format'] = {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'espada_annotation', 'schema': response_schema,
                },
            }
            json_object_on_truncation = False
        return self._complete_with_retries(
            payload, request_label, json_object_on_truncation
        )

    def _complete_with_retries(
        self,
        payload: dict[str, object],
        request_label: str | None,
        json_object_on_truncation: bool = False,
    ) -> str:
        """Returns non-empty assistant text with configured retries."""

        endpoint = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        retryable_statuses = {408, 409, 425, 429, 500, 502, 503, 504}
        response_schema_enabled = payload.get("response_format", {}).get("type") == "json_schema"
        wait_budget = self.pool.config.unavailable_wait_timeout_seconds
        for attempt in range(1, self.config.max_attempts + 1):
            lease, gate_wait, active_requests, wait_budget = (
                self._acquire_endpoint(wait_budget)
            )
            attempt_payload = {**payload, "model": lease.model_name}
            request_started_at = time.monotonic()
            label = request_label or "unlabeled"
            self.logger.debug(
                "VLM request started: request=%s model=%s attempt=%d "
                "gate_wait=%.3fs "
                "active=%d images=%d",
                label,
                lease.model_name,
                attempt,
                gate_wait,
                active_requests,
                _image_count(payload),
            )
            try:
                try:
                    response = self._session().post(
                        endpoint,
                        headers=headers,
                        json=attempt_payload,
                        timeout=self.config.timeout_seconds,
                    )
                    if response.status_code in retryable_statuses:
                        self.pool.fail(
                            lease,
                            f"HTTP {response.status_code}",
                            overloaded=response.status_code == 429,
                            retry_after_seconds=(
                                _retry_after_seconds(response)
                                if response.status_code == 429 else 0.0
                            ),
                        )
                    else:
                        self.pool.succeed(lease)
                except self.request_error_type as error:
                    self.pool.fail(lease, type(error).__name__)
                    raise
                finally:
                    self.gate.release()
            except self.request_error_type as error:
                elapsed = time.monotonic() - request_started_at
                self.logger.warning(
                    "VLM %s: model=%s %s; HTTP attempt %d/%d; elapsed=%.3fs",
                    label,
                    lease.model_name,
                    type(error).__name__,
                    attempt,
                    self.config.max_attempts,
                    elapsed,
                )
                if attempt == self.config.max_attempts:
                    raise
                continue
            if response.status_code < 400:
                try:
                    response_data = response.json()
                    content = _response_content_data(response_data)
                except ValueError as error:
                    if attempt == self.config.max_attempts:
                        raise
                    if isinstance(error, VlmOutputTruncated) and response_schema_enabled:
                        # The annotation parser can request a shorter complete response.
                        raise
                    if isinstance(error, VlmOutputTruncated) and json_object_on_truncation:
                        payload = {**payload, "response_format": {"type": "json_object"}}
                        self.logger.info("Requesting JSON object output on retry: request=%s", label)
                    self._wait_before_retry(attempt, str(error), label)
                    continue
                elapsed = time.monotonic() - request_started_at
                usage = _response_usage(response_data)
                self.logger.debug(
                    "VLM request completed: request=%s model=%s "
                    "attempt=%d status=%d "
                    "elapsed=%.3fs response_chars=%d prompt_tokens=%s "
                    "completion_tokens=%s total_tokens=%s",
                    label,
                    lease.model_name,
                    attempt,
                    response.status_code,
                    elapsed,
                    len(content),
                    usage[0],
                    usage[1],
                    usage[2],
                )
                return content
            if (
                response.status_code in {400, 422}
                and payload.get('response_format') == {'type': 'json_object'}
                and attempt < self.config.max_attempts
            ):
                # Some compatible endpoints only implement ordinary text output.
                payload.pop("response_format")
                json_object_on_truncation = False
                self.logger.warning(
                    "HTTP %d on JSON object retry for %s; retrying ordinary output",
                    response.status_code, label,
                )
                continue
            if (
                response.status_code not in retryable_statuses
                or attempt == self.config.max_attempts
            ):
                response_excerpt = response.text
                if self.config.api_key:
                    response_excerpt = response_excerpt.replace(
                        self.config.api_key, '[redacted]',
                    )
                response_excerpt = response_excerpt[:1000]
                raise RuntimeError(
                    f"VLM API returned HTTP {response.status_code} "
                    f"for {label} using {lease.model_name}: {response_excerpt}"
                )
            self.logger.warning(
                "VLM %s: model=%s HTTP %d; attempt %d/%d; "
                "retrying on the next available endpoint",
                label, lease.model_name, response.status_code,
                attempt, self.config.max_attempts,
            )
        raise RuntimeError("VLM request exhausted all configured attempts")

    def _acquire_endpoint(
        self,
        wait_budget: float,
    ) -> tuple[VlmEndpointLease, float, int, float]:
        """Selects an Endpoint without holding an HTTP slot during cooldown."""

        gate_wait = 0.0
        while True:
            elapsed, active_requests = self.gate.acquire()
            gate_wait += elapsed
            lease = None
            try:
                lease = self.pool.select()
            finally:
                if lease is None:
                    self.gate.release()
            if lease is not None:
                return lease, gate_wait, active_requests, wait_budget
            wait_budget -= self.pool.wait_available(wait_budget)

    def _session(self) -> object:
        """Returns the HTTP session owned by the current worker thread."""

        session = getattr(self.sessions, "value", None)
        if session is None:
            session = self.session_factory()
            self.sessions.value = session
        return session

    def _wait_before_retry(
        self,
        attempt: int,
        reason: str,
        request_label: str = "unlabeled",
    ) -> None:
        """Logs request context and waits before the next attempt."""

        delay = self.config.retry_backoff_seconds * (2 ** (attempt - 1))
        self.logger.warning(
            "VLM %s: %s; HTTP attempt %d/%d; retrying in %.1fs",
            request_label,
            reason,
            attempt,
            self.config.max_attempts,
            delay,
        )
        time.sleep(delay)


def _response_content_data(data: object) -> str:
    """Returns required assistant text from a decoded API response."""

    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError("VLM response has no assistant content") from error
    details = _response_diagnostics(data, choice, content)
    if choice.get("finish_reason") == "length":
        raise VlmOutputTruncated(
            f"VLM response exceeded output token limit; {details}"
        )
    if not isinstance(content, str):
        raise ValueError(f"VLM assistant content must be a string; {details}")
    if not content.strip():
        raise ValueError(f"VLM assistant content is empty; {details}")
    return content


def _response_diagnostics(
    data: dict[str, object],
    choice: dict[str, object],
    content: object,
) -> str:
    """Summarizes response metadata without logging prompts or answer text."""

    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    token_details = usage.get("completion_tokens_details")
    if not isinstance(token_details, dict):
        token_details = {}
    return (
        f"finish_reason={choice.get('finish_reason')} "
        f"content_type={type(content).__name__} "
        f"completion_tokens={usage.get('completion_tokens')} "
        f"reasoning_tokens={token_details.get('reasoning_tokens')}"
    )


def _response_usage(data: object) -> tuple[object, object, object]:
    """Returns optional prompt, completion, and total token counts."""

    if not isinstance(data, dict) or not isinstance(data.get("usage"), dict):
        return None, None, None
    usage = data["usage"]
    return (
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
        usage.get("total_tokens"),
    )


def _image_count(payload: dict[str, object]) -> int:
    """Counts image parts in one OpenAI-compatible request payload."""

    messages = payload["messages"]
    user_content = messages[-1]["content"]
    return sum(item.get("type") == "image_url" for item in user_content)


def vlm_client_config_from_environment(
    config: dict[str, object],
    environment_prefix: str,
) -> VlmClientConfig:
    """Builds client settings from one VLM environment-variable prefix."""

    reasoning_enabled = config.get("reasoning_enabled")
    if (
        reasoning_enabled is not None
        and not isinstance(reasoning_enabled, bool)
    ):
        raise ValueError("reasoning_enabled must be a boolean or null")
    structured_output = config.get('structured_output', False)
    if not isinstance(structured_output, bool):
        raise ValueError('structured_output must be a boolean')
    return VlmClientConfig(
        base_url=os.environ[f"{environment_prefix}_BASE_URL"],
        api_key=os.environ[f"{environment_prefix}_API_KEY"],
        model_names=model_names_from_environment(environment_prefix),
        temperature=float(config["temperature"]),
        timeout_seconds=float(config["request_timeout_seconds"]),
        max_attempts=int(config["max_attempts"]),
        retry_backoff_seconds=float(config["retry_backoff_seconds"]),
        max_tokens=(
            int(config["max_tokens"])
            if config.get("max_tokens") is not None
            else None
        ),
        reasoning_enabled=reasoning_enabled,
        structured_output=structured_output,
    )


def _retry_after_seconds(response: object) -> float:
    """Reads a valid Retry-After duration or date from a throttled response."""

    value = response.headers.get("Retry-After")
    if value is None:
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return 0.0
    return max(0.0, seconds) if math.isfinite(seconds) else 0.0
