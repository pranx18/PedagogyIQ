"""Task-configured LLM adapters sharing one priority-aware local generation queue."""

from __future__ import annotations

import itertools
import json
import logging
import os
import queue
import re
import threading
from functools import lru_cache
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import quote

import requests


TASK_ENV = {
    "tutor": ("LLM_MODEL_TUTOR", "LLM_PROVIDER_TUTOR"),
    "quiz": ("LLM_MODEL_QUIZ", "LLM_PROVIDER_QUIZ"),
    "coding": ("LLM_MODEL_CODING", "LLM_PROVIDER_CODING"),
}
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_GEMINI_QUIZ_MODEL = "gemini-3.5-flash"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DRY_RUN_PROMPT_PATH = Path(__file__).resolve().with_name("dryrun_prompts.log")
TUTOR_NUM_CTX = 2048
TUTOR_NUM_PREDICT = 220
TUTOR_TEMPERATURE = 0.3
TUTOR_KEEP_ALIVE = "30m"


@lru_cache(maxsize=1)
def physical_cpu_count() -> int:
    """Return physical core count where available, with a safe portable fallback."""
    try:
        import psutil
        count = psutil.cpu_count(logical=False)
        if count:
            return max(1, int(count))
    except (ImportError, OSError):
        pass
    return max(1, (os.cpu_count() or 1) // 2)


def _redact_sensitive_text(value: str) -> str:
    """Remove credential-like strings before any dry-run or error text is emitted."""
    value = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", value)
    value = re.sub(r"(?i)(x-goog-api-key|authorization)\s*[:=]\s*[^\s,;]+", r"\1: [REDACTED]", value)
    value = re.sub(r"(?i)([?&]key=)[^&\s]+", r"\1[REDACTED]", value)
    value = re.sub(r"(?i)((?:api[_-]?key|apikey)\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", value)
    return value


def _record_dry_run_prompt(task: str, model: str, payload: Dict[str, Any]) -> None:
    """Append only the credential-free request body, never request headers or URL."""
    record = {"task": task, "model": model, "request_body": payload}
    safe_record = _redact_sensitive_text(json.dumps(record, ensure_ascii=False))
    with DRY_RUN_PROMPT_PATH.open("a", encoding="utf-8") as output:
        output.write(safe_record + "\n")


class OllamaProvider:
    """Ollama adapter for text and chat-completion requests."""

    name = "ollama"

    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url.rstrip("/")

    def generate(self, model: str, prompt: str, **kwargs) -> str:
        timeout = kwargs.pop("timeout", 300)
        payload = {
            "model": model, "prompt": prompt, "stream": False,
            "keep_alive": kwargs.pop("keep_alive", "10m"),
            "options": kwargs.pop("options", {}),
            **kwargs,
        }
        response = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=timeout)
        response.raise_for_status()
        return str(response.json().get("response", "")).strip()

    def generate_chat(self, model: str, messages: list[dict], **kwargs) -> str:
        timeout = kwargs.pop("timeout", 180)
        on_metrics = kwargs.pop("on_metrics", None)
        payload = {
            "model": model, "messages": messages, "stream": False,
            "keep_alive": kwargs.pop("keep_alive", "10m"),
            "options": kwargs.pop("options", {}),
            **kwargs,
        }
        response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=timeout)
        response.raise_for_status()
        result = response.json()
        if on_metrics:
            on_metrics(result)
        return str(result.get("message", {}).get("content", "")).strip()

    def generate_chat_stream(self, model: str, messages: list[dict], on_chunk, **kwargs) -> str:
        timeout = kwargs.pop("timeout", 180)
        on_metrics = kwargs.pop("on_metrics", None)
        payload = {
            "model": model, "messages": messages, "stream": True,
            "keep_alive": kwargs.pop("keep_alive", "30m"),
            "options": kwargs.pop("options", {}), **kwargs,
        }
        response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=timeout, stream=True)
        response.raise_for_status()
        pieces = []
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            event = json.loads(line)
            piece = str(event.get("message", {}).get("content", ""))
            if piece:
                pieces.append(piece)
                on_chunk(piece)
            if event.get("done"):
                if on_metrics:
                    on_metrics(event)
                break
        return "".join(pieces).strip()


class GeminiProvider:
    """Gemini REST adapter. Credentials travel only in x-goog-api-key headers."""

    name = "gemini"

    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        # Retained for the dry-run Ollama fallback; Gemini has a fixed HTTPS endpoint.
        self.ollama_base_url = base_url

    @staticmethod
    def _payload(model: str, messages: list[dict], options: Optional[Dict[str, Any]] = None,
                 json_mode: bool = False) -> Dict[str, Any]:
        system_parts = []
        contents = []
        for message in messages:
            text = str(message.get("content", ""))
            role = str(message.get("role", "user")).lower()
            if role == "system":
                system_parts.append(text)
            else:
                contents.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]})
        config = dict(options or {})
        generation_config = {
            "temperature": config.get("temperature", 0.3),
            "maxOutputTokens": config.get("num_predict", 300),
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        payload: Dict[str, Any] = {"contents": contents, "generationConfig": generation_config}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    def _generate(self, task: str, model: str, messages: list[dict], timeout: int,
                  payload: Dict[str, Any], ollama_fallback: Callable[[], str],
                  provider_callback: Optional[Callable[[str], None]] = None) -> str:
        def use_ollama(reason: str) -> str:
            result = ollama_fallback()
            logging.getLogger("uvicorn.error").info(
                "%s generation provider used: ollama (%s)", task.capitalize(), reason,
            )
            if provider_callback:
                provider_callback("ollama")
            return result

        if os.getenv("LLM_DRY_RUN", "").strip().casefold() in {"1", "true", "yes", "on"}:
            _record_dry_run_prompt(task, model, payload)
            return use_ollama("dry-run fallback")

        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            return use_ollama("Gemini key unavailable")
        url = f"{GEMINI_API_BASE}/{quote(model, safe='')}:generateContent"
        try:
            if provider_callback:
                provider_callback("gemini")
            response = requests.post(
                url, json=payload, headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                timeout=timeout,
            )
            response.raise_for_status()
            result = response.json()
            generated = "".join(part.get("text", "") for candidate in result.get("candidates", [])[:1]
                                for part in candidate.get("content", {}).get("parts", [])).strip()
            if not generated:
                raise ValueError("Gemini returned an empty response")
            logging.getLogger("uvicorn.error").info(
                "%s generation provider used: gemini (model=%s)", task.capitalize(), model,
            )
            return generated
        except (requests.RequestException, ValueError, KeyError, TypeError):
            logging.warning("Gemini %s request failed; falling back to Ollama. URL, headers, and credential details omitted.", task)
            return use_ollama("Gemini request failed")

    def generate(self, model: str, prompt: str, **kwargs) -> str:
        timeout = int(kwargs.pop("timeout", 180))
        task = str(kwargs.pop("task_name", "quiz"))
        system = kwargs.pop("system", None)
        options = kwargs.pop("options", {})
        format_schema = kwargs.pop("format", None)
        provider_callback = kwargs.pop("provider_callback", None)
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        payload = self._payload(model, messages, options, json_mode=bool(format_schema))
        fallback_model = os.getenv("LLM_MODEL_OLLAMA_FALLBACK", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        def fallback():
            fallback_kwargs = {"options": options, "timeout": timeout}
            if system:
                fallback_kwargs["system"] = system
            if format_schema:
                fallback_kwargs["format"] = format_schema
            return OllamaProvider(self.ollama_base_url).generate(fallback_model, prompt, **fallback_kwargs)
        return self._generate(task, model, messages, timeout, payload, fallback, provider_callback)

    def generate_chat(self, model: str, messages: list[dict], **kwargs) -> str:
        timeout = int(kwargs.pop("timeout", 180))
        options = kwargs.pop("options", {})
        format_schema = kwargs.pop("format", None)
        json_mode = bool(format_schema)
        task = str(kwargs.pop("task_name", "coding"))
        provider_callback = kwargs.pop("provider_callback", None)
        payload = self._payload(model, messages, options, json_mode=json_mode)
        fallback_model = os.getenv("LLM_MODEL_OLLAMA_FALLBACK", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        def fallback():
            fallback_kwargs = {"options": options, "timeout": timeout}
            if format_schema:
                fallback_kwargs["format"] = format_schema
            return OllamaProvider(self.ollama_base_url).generate_chat(fallback_model, messages, **fallback_kwargs)
        return self._generate(task, model, messages, timeout, payload, fallback, provider_callback)


class _PriorityCallQueue:
    """One Ollama call at a time; high-priority tutor turns jump queued low work."""

    def __init__(self):
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._sequence = itertools.count()
        self._thread = threading.Thread(target=self._run, name="pedagogyiq-llm-queue", daemon=True)
        self._thread.start()

    def submit(self, priority: int, call):
        future: Future = Future()
        self._queue.put((-priority, next(self._sequence), future, call))
        return future.result()

    def _run(self):
        while True:
            _, _, future, call = self._queue.get()
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(call())
                except BaseException as exc:
                    future.set_exception(exc)
            self._queue.task_done()


_CALL_QUEUE = _PriorityCallQueue()
_PROVIDERS = {"ollama": OllamaProvider, "gemini": GeminiProvider}
_warned_model_split = False


def task_config(task: str) -> tuple[str, str]:
    key = task.strip().lower()
    if key not in TASK_ENV:
        raise ValueError(f"Unknown LLM task {task!r}; use tutor, quiz, or coding.")
    model_env, provider_env = TASK_ENV[key]
    provider_default = "auto" if key == "quiz" else "ollama"
    configured_provider = os.getenv(provider_env, provider_default).strip().lower() or provider_default
    if key == "quiz" and configured_provider == "auto":
        provider = "gemini" if os.getenv("GEMINI_API_KEY", "").strip() else "ollama"
    else:
        provider = configured_provider
    model_default = DEFAULT_GEMINI_QUIZ_MODEL if key == "quiz" and provider == "gemini" else DEFAULT_MODEL
    model = os.getenv(model_env, model_default).strip() or model_default
    return model, provider


def _priority(task: str, explicit: Optional[str]) -> int:
    if explicit:
        return 10 if explicit.casefold() == "high" else 1
    return 10 if task.casefold() == "tutor" else 1


class LLMService:
    """Model gateway. Every task shares one serialized priority queue."""

    def __init__(self, model: Optional[str] = None, base_url: str = OLLAMA_BASE_URL, task: str = "quiz"):
        self.task = task
        self.model_override = model
        self.base_url = base_url

    @property
    def model(self) -> str:
        return self.model_override or task_config(self.task)[0]

    def _adapter(self, task: str):
        model, provider_name = task_config(task)
        if self.model_override and task == self.task:
            model = self.model_override
        provider_class = _PROVIDERS.get(provider_name)
        if provider_class is None:
            raise ValueError(f"LLM provider {provider_name!r} is not installed.")
        return model, provider_class(self.base_url)

    @staticmethod
    def _warn_if_local_model_switch(task: str, model: str, provider: str):
        global _warned_model_split
        if task != "quiz" or provider != "ollama" or _warned_model_split:
            return
        tutor_model, tutor_provider = task_config("tutor")
        if tutor_provider == "ollama" and tutor_model != model:
            logging.warning(
                "LLM_MODEL_QUIZ=%s differs from LLM_MODEL_TUTOR=%s. On CPU-only systems, switching local Ollama models can cause slow model reloads.",
                model, tutor_model,
            )
        _warned_model_split = True

    def generate(self, prompt: str, num_predict: int = 300,
                 format_schema: Optional[Dict[str, Any]] = None,
                 task: Optional[str] = None, priority: Optional[str] = None,
                 timeout: int = 300, options: Optional[Dict[str, Any]] = None,
                 system: Optional[str] = None,
                 keep_alive: str = "10m",
                 provider_callback: Optional[Callable[[str], None]] = None) -> str:
        task_name = (task or self.task).lower()
        model, adapter = self._adapter(task_name)
        provider_name = task_config(task_name)[1]
        self._warn_if_local_model_switch(task_name, model, provider_name)
        kwargs: Dict[str, Any] = {
            "timeout": timeout, "keep_alive": "30m" if task_name == "tutor" else keep_alive,
            "options": {"num_predict": num_predict, "num_ctx": 3072, "temperature": 0.3, **(options or {})},
        }
        if format_schema:
            kwargs["format"] = format_schema
        if system:
            kwargs["system"] = system
        if provider_name == "gemini":
            kwargs["task_name"] = task_name
            kwargs["provider_callback"] = provider_callback

        def call_provider():
            result = adapter.generate(model, prompt, **kwargs)
            if provider_name == "ollama":
                if task_name == "quiz":
                    logging.getLogger("uvicorn.error").info(
                        "Quiz generation provider used: ollama (model=%s)", model,
                    )
                if provider_callback:
                    provider_callback("ollama")
            return result

        return _CALL_QUEUE.submit(_priority(task_name, priority), call_provider)

    def generate_chat(self, messages: list[dict], task: Optional[str] = None,
                      priority: Optional[str] = None, num_predict: int = 300,
                      format_schema: Optional[Dict[str, Any]] = None,
                      timeout: int = 180, temperature: float = 0.3,
                      num_ctx: int = TUTOR_NUM_CTX, keep_alive: str = TUTOR_KEEP_ALIVE,
                      on_metrics: Optional[Callable[[Dict[str, Any]], None]] = None) -> str:
        task_name = (task or self.task).lower()
        model, adapter = self._adapter(task_name)
        provider_name = task_config(task_name)[1]
        self._warn_if_local_model_switch(task_name, model, provider_name)
        options = {"num_predict": num_predict, "num_ctx": num_ctx, "temperature": temperature}
        if task_name == "tutor":
            options["num_thread"] = physical_cpu_count()
        kwargs: Dict[str, Any] = {
            "timeout": timeout, "keep_alive": TUTOR_KEEP_ALIVE if task_name == "tutor" else keep_alive,
            "options": options,
        }
        if format_schema:
            kwargs["format"] = format_schema
        if provider_name == "gemini":
            kwargs["task_name"] = task_name
        elif on_metrics:
            kwargs["on_metrics"] = on_metrics
        return _CALL_QUEUE.submit(_priority(task_name, priority),
                                 lambda: adapter.generate_chat(model, messages, **kwargs))

    def generate_chat_stream(self, messages: list[dict], on_chunk: Callable[[str], None],
                             task: Optional[str] = None, priority: Optional[str] = None,
                             num_predict: int = 220, format_schema: Optional[Dict[str, Any]] = None,
                             timeout: int = 180, temperature: float = 0.3,
                             num_ctx: int = 2048, keep_alive: str = "30m",
                             on_metrics: Optional[Callable[[Dict[str, Any]], None]] = None) -> str:
        task_name = (task or self.task).lower()
        model, adapter = self._adapter(task_name)
        provider_name = task_config(task_name)[1]
        self._warn_if_local_model_switch(task_name, model, provider_name)
        options = {"num_predict": num_predict, "num_ctx": num_ctx, "temperature": temperature}
        if task_name == "tutor":
            options["num_thread"] = physical_cpu_count()
        kwargs = {"timeout": timeout, "keep_alive": keep_alive, "options": options}
        if format_schema:
            kwargs["format"] = format_schema

        def tracked_chunk(piece):
            on_chunk(piece)
        def capture_metrics(event):
            if on_metrics:
                on_metrics(event)
        def invoke():
            if provider_name == "ollama" and hasattr(adapter, "generate_chat_stream"):
                return adapter.generate_chat_stream(model, messages, tracked_chunk, on_metrics=capture_metrics, **kwargs)
            result = adapter.generate_chat(model, messages, **kwargs)
            if result:
                tracked_chunk(result)
            return result
        return _CALL_QUEUE.submit(_priority(task_name, priority), invoke)

    def warmup(self) -> bool:
        """Load the tutor with the same runtime options used by its first stepwise turn."""
        model, provider = task_config("tutor")
        if provider != "ollama":
            return False
        stats = {}
        self.generate_chat(
            [{"role": "user", "content": "Reply with the word READY."}],
            task="tutor", priority="high", num_predict=150, timeout=180,
            temperature=0.2, num_ctx=TUTOR_NUM_CTX, keep_alive=TUTOR_KEEP_ALIVE,
            on_metrics=stats.update,
        )
        logging.getLogger("uvicorn.error").info(
            "Warmed tutor model %s (num_ctx=%s, num_thread=%s, keep_alive=%s, load_duration=%.1fms).",
            model, TUTOR_NUM_CTX, physical_cpu_count(), TUTOR_KEEP_ALIVE,
            int(stats.get("load_duration", 0) or 0) / 1e6,
        )
        return True


llm_service = LLMService(task="quiz")
