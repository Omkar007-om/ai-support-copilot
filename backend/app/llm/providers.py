"""OpenAI-compatible LLM provider with rate limiting, timeouts, and secret sanitization."""

import time
from collections import deque
from typing import Any, Dict, List, Optional
import httpx

from app.core.config import settings


class LLMError(Exception):
    """Base exception for LLM provider errors."""


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider responds with HTTP 429 or quota exhaustion."""


class LLMUnavailableError(LLMError):
    """Raised when the LLM provider times out, refuses authentication, or is offline."""


class HourlyCallLimiter:
    """In-memory sliding window rate limiter to protect local developer quotas and prevent costs."""

    def __init__(self, max_calls_per_hour: int = 30) -> None:
        self.max_calls_per_hour = max_calls_per_hour
        self.call_timestamps: deque = deque()

    def allow_call(self) -> bool:
        """Check if an LLM call is allowed under the current hourly budget."""
        now = time.time()
        one_hour_ago = now - 3600.0

        # Purge calls older than 1 hour
        while self.call_timestamps and self.call_timestamps[0] < one_hour_ago:
            self.call_timestamps.popleft()

        if len(self.call_timestamps) >= self.max_calls_per_hour:
            return False

        self.call_timestamps.append(now)
        return True

    def reset(self) -> None:
        """Reset the rate limiter state (used in testing)."""
        self.call_timestamps.clear()


# Global in-memory limiter using settings quota
call_limiter = HourlyCallLimiter(max_calls_per_hour=settings.LLM_MAX_CALLS_PER_HOUR)


def sanitize_secrets(message: str, secret: Optional[str]) -> str:
    """Ensure API keys or secrets are never leaked into error messages or logs."""
    if not secret or len(secret) < 4:
        return message
    return message.replace(secret, "***REDACTED_API_KEY***")


class OpenAICompatibleClient:
    """Generic OpenAI-compatible chat completions client using httpx.

    Compatible with Google AI Studio (Gemini v1beta/openai/), OpenAI, vLLM, or Ollama.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")
        self.api_key = api_key or settings.LLM_API_KEY
        self.model = model or settings.LLM_MODEL
        self.timeout_seconds = timeout_seconds or settings.LLM_TIMEOUT_SECONDS
        self.transport = transport

    def complete_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Invoke the chat completions endpoint and return the JSON response text.

        Raises:
            LLMRateLimitError: If provider returns 429 or local rate cap is exceeded.
            LLMUnavailableError: If timeout, 401/403, or connection drop occurs.
        """
        if not call_limiter.allow_call():
            raise LLMRateLimitError(
                f"Local safety guard: Hourly LLM call limit ({call_limiter.max_calls_per_hour}/hr) reached."
            )

        if not self.base_url or not self.model:
            raise LLMUnavailableError("LLM provider base_url or model is not configured.")

        # Ensure correct endpoint path
        endpoint = f"{self.base_url}/chat/completions" if not self.base_url.endswith("/chat/completions") else self.base_url

        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }

        start_time = time.time()
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self.transport) as client:
                response = client.post(endpoint, json=payload, headers=headers)
                latency_ms = int((time.time() - start_time) * 1000)

                if response.status_code == 429:
                    raise LLMRateLimitError("Provider returned HTTP 429: Rate limit or quota exceeded.")

                if response.status_code in (401, 403):
                    msg = sanitize_secrets(response.text, self.api_key)
                    raise LLMUnavailableError(f"Authentication failed (HTTP {response.status_code}): {msg}")

                if response.status_code >= 500:
                    msg = sanitize_secrets(response.text, self.api_key)
                    raise LLMUnavailableError(f"Provider server error (HTTP {response.status_code}): {msg}")

                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                return {
                    "content": content,
                    "latency_ms": latency_ms,
                    "provider_model": self.model,
                }

        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(f"LLM request timed out after {self.timeout_seconds} seconds.") from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            clean_err = sanitize_secrets(str(exc), self.api_key)
            raise LLMUnavailableError(f"LLM network connection error: {clean_err}") from exc
        except Exception as exc:
            if isinstance(exc, LLMError):
                raise
            clean_err = sanitize_secrets(str(exc), self.api_key)
            raise LLMUnavailableError(f"Unexpected LLM communication error: {clean_err}") from exc
