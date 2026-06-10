"""
src/agent/ollama_client.py
──────────────────────────────────────────────────────────────────────────────
Production-grade Ollama integration layer.

Responsibilities:
  • Manage HTTP session lifecycle with the local Ollama daemon.
  • Enforce typed, hierarchical error handling.
  • Support configurable LLM generation parameters (temperature, top_p, etc.)
  • Implement exponential-backoff retry on transient network failures.
  • Expose token-usage statistics for monitoring.
  • Validate model availability before inference.
  • Provide both synchronous (blocking) and streaming response modes.
"""

import json
import time
import logging
from dataclasses import dataclass, field
from typing import Generator, List, Dict, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ─────────────────────────────── Logging ────────────────────────────────────
logger = logging.getLogger(__name__)


# ─────────────────────────────── Exceptions ─────────────────────────────────
class OllamaError(Exception):
    """Base exception for all Ollama client errors."""

class OllamaConnectionError(OllamaError):
    """Raised when the Ollama daemon cannot be reached."""

class OllamaModelNotFoundError(OllamaError):
    """Raised when the requested model is not available locally."""

class OllamaResponseError(OllamaError):
    """Raised on unexpected HTTP status codes from the Ollama API."""

class OllamaTimeoutError(OllamaError):
    """Raised when a request to Ollama exceeds the configured timeout."""


# ─────────────────────────────── Data Classes ────────────────────────────────
@dataclass
class GenerationParams:
    """
    Tuneable inference parameters forwarded to Ollama's /api/chat.

    Attributes:
        temperature:  Sampling temperature. Lower → more focused. Range [0.0, 2.0].
        top_p:        Nucleus sampling threshold. Range (0.0, 1.0].
        top_k:        Limit sampling to top-k tokens. 0 = disabled.
        repeat_penalty: Penalty applied to repeated token sequences.
        num_predict:  Maximum number of tokens to generate. -1 = unlimited.
        num_ctx:      Context window size in tokens (must match model capability).
        stop:         List of stop sequences that terminate generation early.
    """
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    num_predict: int = -1
    num_ctx: int = 4096
    stop: List[str] = field(default_factory=list)

    def to_options_dict(self) -> Dict:
        """Serialises params into Ollama's 'options' payload format."""
        opts = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
        }
        if self.stop:
            opts["stop"] = self.stop
        return opts


@dataclass
class TokenUsage:
    """Tracks token consumption statistics for monitoring and debugging."""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __repr__(self) -> str:
        return (
            f"TokenUsage(prompt={self.prompt_tokens}, "
            f"completion={self.completion_tokens}, "
            f"total={self.total_tokens})"
        )


@dataclass
class ChatResponse:
    """Structured wrapper for a completed (non-streamed) inference response."""
    content: str
    model: str
    usage: TokenUsage
    done: bool = True


# ──────────────────────────── OllamaClient ────────────────────────────────────
class OllamaClient:
    """
    Production-grade client for the local Ollama LLM inference daemon.

    Usage:
        client = OllamaClient(default_model="llama3")
        response = client.chat(messages, system_prompt="You are helpful.")
        print(response.content)
    """

    # Maximum number of retry attempts on transient errors
    _MAX_RETRIES: int = 3
    # Initial backoff interval in seconds (doubles each attempt)
    _BACKOFF_BASE: float = 1.0

    def __init__(
        self,
        host: str = "http://localhost:11434",
        default_model: str = "llama3",
        generation_params: Optional[GenerationParams] = None,
        request_timeout: int = 60,
    ):
        """
        Args:
            host:              Full URL of the Ollama daemon.
            default_model:     Model tag used when no model is specified per-call.
            generation_params: Inference hyper-parameters. Defaults applied if None.
            request_timeout:   Seconds before a request is considered timed out.
        """
        self.host = host.rstrip("/")
        self.default_model = default_model
        self.params = generation_params or GenerationParams()
        self.timeout = request_timeout

        # Persistent HTTP session — reuses TCP connections across calls
        self._session = self._build_session()

        logger.info("OllamaClient initialised [host=%s, model=%s]", self.host, self.default_model)

    # ────────────────────── Session / Connectivity ───────────────────────────
    def _build_session(self) -> requests.Session:
        """Creates a requests.Session with transport-level retry on connection errors."""
        session = requests.Session()
        retry_policy = Retry(
            total=self._MAX_RETRIES,
            backoff_factor=self._BACKOFF_BASE,
            # Only retry on connection-level failures, NOT HTTP 4xx/5xx
            status_forcelist=[],
            allowed_methods=["GET", "POST"],
        )
        adapter = HTTPAdapter(max_retries=retry_policy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    def check_connection(self) -> bool:
        """
        Probes the Ollama health endpoint.

        Returns:
            True if reachable and healthy, False otherwise.
        """
        try:
            resp = self._session.get(f"{self.host}/api/tags", timeout=3)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def get_available_models(self) -> List[str]:
        """
        Fetches a list of all model tags pulled locally on the Ollama daemon.

        Returns:
            List of model name strings (e.g. ['llama3:latest', 'mistral:7b']).

        Raises:
            OllamaConnectionError: If the daemon is unreachable.
        """
        try:
            resp = self._session.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.host}. Is `ollama serve` running?"
            ) from exc
        except requests.RequestException as exc:
            raise OllamaConnectionError(f"Failed to fetch models: {exc}") from exc

    def assert_model_available(self, model: str) -> None:
        """
        Validates that `model` is pulled locally before sending inference requests.

        Raises:
            OllamaModelNotFoundError: If the model tag is not in the local registry.
            OllamaConnectionError:    If the daemon is unreachable.
        """
        available = self.get_available_models()
        # Ollama tags can be "llama3" or "llama3:latest" — check both forms
        base_names = [m.split(":")[0] for m in available]
        if model not in available and model not in base_names:
            raise OllamaModelNotFoundError(
                f"Model '{model}' is not available locally.\n"
                f"Pull it first with:  ollama pull {model}\n"
                f"Available: {available}"
            )

    # ─────────────────────── Internal Request Helper ─────────────────────────
    def _post_with_retry(self, endpoint: str, payload: Dict, stream: bool = False) -> requests.Response:
        """
        POSTs to an Ollama endpoint with exponential-backoff retries on
        transient network errors (timeouts, connection resets).

        Args:
            endpoint: Relative API path, e.g. '/api/chat'.
            payload:  JSON body dict.
            stream:   Whether to use HTTP streaming mode.

        Raises:
            OllamaConnectionError: After all retry attempts exhausted.
            OllamaTimeoutError:    If the request times out.
            OllamaResponseError:   On HTTP 4xx/5xx.
        """
        url = f"{self.host}{endpoint}"
        last_exc: Optional[Exception] = None

        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                resp = self._session.post(url, json=payload, stream=stream, timeout=self.timeout)
                if resp.status_code != 200:
                    raise OllamaResponseError(
                        f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                return resp

            except requests.Timeout as exc:
                last_exc = exc
                logger.warning("Ollama request timed out (attempt %d/%d).", attempt, self._MAX_RETRIES)

            except requests.ConnectionError as exc:
                last_exc = exc
                logger.warning(
                    "Connection error on attempt %d/%d: %s", attempt, self._MAX_RETRIES, exc
                )

            if attempt < self._MAX_RETRIES:
                sleep_s = self._BACKOFF_BASE * (2 ** (attempt - 1))
                logger.info("Backing off %.1fs before retry.", sleep_s)
                time.sleep(sleep_s)

        if isinstance(last_exc, requests.Timeout):
            raise OllamaTimeoutError(
                f"Ollama did not respond within {self.timeout}s after {self._MAX_RETRIES} attempts."
            ) from last_exc
        raise OllamaConnectionError(
            f"Failed to reach Ollama at {url} after {self._MAX_RETRIES} attempts."
        ) from last_exc

    # ──────────────────────── Payload Builder ────────────────────────────────
    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        model: str,
        system_prompt: Optional[str],
        stream: bool,
        params_override: Optional[GenerationParams] = None,
    ) -> Dict:
        """Assembles the full JSON payload for /api/chat."""
        effective_params = params_override or self.params

        final_messages = list(messages)
        if system_prompt:
            final_messages = [{"role": "system", "content": system_prompt}] + final_messages

        return {
            "model": model,
            "messages": final_messages,
            "stream": stream,
            "options": effective_params.to_options_dict(),
        }

    # ──────────────────────── Public Inference API ───────────────────────────
    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        params_override: Optional[GenerationParams] = None,
    ) -> ChatResponse:
        """
        Sends a blocking chat request and returns a fully parsed ChatResponse.

        Args:
            messages:        List of {'role': ..., 'content': ...} dicts.
            model:           Model tag. Falls back to self.default_model.
            system_prompt:   Prepended as a system-role message.
            params_override: Per-call generation parameters.

        Returns:
            ChatResponse with content, model tag, and token usage.

        Raises:
            OllamaConnectionError, OllamaModelNotFoundError,
            OllamaTimeoutError, OllamaResponseError
        """
        model = model or self.default_model
        payload = self._build_payload(messages, model, system_prompt, stream=False, params_override=params_override)

        logger.debug("Sending blocking chat request [model=%s, messages=%d].", model, len(messages))
        resp = self._post_with_retry("/api/chat", payload, stream=False)
        data = resp.json()

        content = data.get("message", {}).get("content", "")
        usage = TokenUsage(
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
        )
        logger.info("Chat complete. %s", usage)
        return ChatResponse(content=content, model=model, usage=usage)

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        params_override: Optional[GenerationParams] = None,
    ) -> Generator[str, None, None]:
        """
        Sends a streaming chat request and yields text chunks as they arrive.

        Args:
            messages:        List of {'role': ..., 'content': ...} dicts.
            model:           Model tag. Falls back to self.default_model.
            system_prompt:   Prepended as a system-role message.
            params_override: Per-call generation parameters.

        Yields:
            str — incremental text chunks from the model.

        Raises:
            OllamaConnectionError, OllamaModelNotFoundError,
            OllamaTimeoutError, OllamaResponseError
        """
        model = model or self.default_model
        payload = self._build_payload(messages, model, system_prompt, stream=True, params_override=params_override)

        logger.debug("Starting streaming chat [model=%s, messages=%d].", model, len(messages))
        resp = self._post_with_retry("/api/chat", payload, stream=True)

        prompt_tokens = 0
        completion_tokens = 0

        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            try:
                chunk = json.loads(raw_line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.warning("Failed to decode stream chunk: %s — %s", raw_line, exc)
                continue

            text = chunk.get("message", {}).get("content", "")
            if text:
                yield text

            # Accumulate usage stats from the final done-chunk
            if chunk.get("done"):
                prompt_tokens = chunk.get("prompt_eval_count", 0)
                completion_tokens = chunk.get("eval_count", 0)
                usage = TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
                logger.info("Stream complete. %s", usage)

    # ──────────────────── Backward-Compatible Shims ──────────────────────────
    # These retain the original method signatures used by Phase 1 components.

    def generate_chat_response(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Backward-compatible blocking call. Returns raw string content."""
        try:
            return self.chat(messages, model=model, system_prompt=system_prompt).content
        except OllamaError as exc:
            logger.error("OllamaClient error: %s", exc)
            return f"[Error] {exc}"

    def generate_chat_response_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Backward-compatible streaming call. Yields raw text chunks."""
        try:
            yield from self.chat_stream(messages, model=model, system_prompt=system_prompt)
        except OllamaError as exc:
            logger.error("OllamaClient stream error: %s", exc)
            yield f"[Error] {exc}"
