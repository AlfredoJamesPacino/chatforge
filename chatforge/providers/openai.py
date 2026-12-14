"""OpenAI-compatible provider.

Uses only the Python standard library (``urllib``) so the core package has no
hard dependency on the ``openai`` SDK. Works with the official API and any
OpenAI-compatible endpoint (e.g. local vLLM / Ollama servers).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Union

from ..core.message import Message
from .base import BaseProvider, CompletionResponse, ProviderError


class OpenAIProvider(BaseProvider):
    """Provider for OpenAI / OpenAI-compatible chat completion APIs.

    Args:
        model: Model identifier, e.g. ``gpt-4o-mini``.
        api_key: API key. Falls back to the ``OPENAI_API_KEY`` environment
            variable when omitted.
        base_url: API root. Defaults to ``https://api.openai.com/v1``.
        timeout: Request timeout in seconds.

    Raises:
        ProviderError: If no API key is configured, or the request fails.

    Example:
        >>> # export OPENAI_API_KEY=...
        >>> provider = OpenAIProvider(model="gpt-4o-mini")
        >>> response = provider.complete([Message.user("Say hello")])
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        messages: Union[List[Message], List[Dict[str, Any]]],
        *,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Send a chat completion request and return the parsed response."""
        payload: Dict[str, Any] = {
            "model": kwargs.pop("model", self.model),
            "messages": self._normalize(messages),
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(kwargs)

        raw = self._request("chat/completions", payload)
        try:
            choice = raw["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover
            raise ProviderError(f"Malformed response from provider: {raw!r}") from exc

        return CompletionResponse(
            content=content,
            model=raw.get("model", self.model),
            usage=dict(raw.get("usage", {})),
            raw=raw,
        )

    def stream(
        self,
        messages: Union[List[Message], List[Dict[str, Any]]],
        *,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Yield content deltas from a Server-Sent Events streaming response."""
        payload: Dict[str, Any] = {
            "model": kwargs.pop("model", self.model),
            "messages": self._normalize(messages),
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(kwargs)

        request = self._build_request("chat/completions", payload)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for line in response:
                    decoded = line.decode("utf-8").strip()
                    if not decoded.startswith("data:"):
                        continue
                    data = decoded[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0]["delta"].get("content")
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                    if delta:
                        yield delta
        except urllib.error.URLError as exc:
            raise ProviderError(f"Stream request failed: {exc}") from exc

    # ---- internals ---------------------------------------------------------
    def _build_request(
        self, path: str, payload: Dict[str, Any]
    ) -> urllib.request.Request:
        if not self.api_key:
            raise ProviderError(
                "No API key configured. Pass api_key=... or set OPENAI_API_KEY."
            )
        url = f"{self.base_url}/{path.lstrip('/')}"
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

    def _request(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        request = self._build_request(path, payload)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(f"HTTP {exc.code} from provider: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"Request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Invalid JSON response: {exc}") from exc
