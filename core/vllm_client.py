"""OpenAI-compatible async client for generation and embeddings (raises immediately on error)."""
import asyncio
import copy
import inspect
import json
import logging
from typing import Any, Optional

import httpx
import openai
import tiktoken
from openai import AsyncOpenAI

from .config import RAGConfig


class VLLMClient:
    _client_cache: dict[tuple[str, str, int], AsyncOpenAI] = {}

    def __init__(self, model_name: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        if not RAGConfig.VLLM_URL:
            raise ValueError("RAGConfig.VLLM_URL must be configured.")
        self.vllm_url = RAGConfig.VLLM_URL
        self.embed_url = RAGConfig.VLLM_EMBED_URL

        self.model_name = model_name or RAGConfig.DEFAULT_MODEL
        self.embed_model_name = RAGConfig.EMBEDDING_MODEL
        self.api_key = RAGConfig.VLLM_API_KEY
        self.embed_api_key = RAGConfig.VLLM_EMBED_API_KEY

        timeout_val = RAGConfig.LLM_REQUEST_TIMEOUT
        self._request_timeout = None if timeout_val == 0 else timeout_val
        self._embed_semaphore = asyncio.Semaphore(RAGConfig.MAX_CONCURRENT_LLM_CALLS)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(self, messages: list[dict[str, Any]]) -> int:
        total = 2
        for message in messages:
            total += 4 + len(self.tokenizer.encode(str(message.get("content", "") or "")))
        return total

    def _truncate_messages(
        self,
        messages: list[dict[str, Any]],
        max_tokens: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        limit = (max_tokens or RAGConfig.MAX_CONTEXT_LENGTH) - 1024
        if self._count_tokens(messages) <= limit:
            return messages

        system_msg = messages[0] if messages and messages[0].get("role") == "system" else None
        rest = messages[1:] if system_msg else messages
        used = self._count_tokens([system_msg]) if system_msg else 0
        kept: list[dict[str, Any]] = []
        for msg in reversed(rest):
            cost = self._count_tokens([msg])
            if used + cost <= limit:
                kept.insert(0, msg)
                used += cost
            else:
                if not kept and isinstance(msg.get("content"), str):
                    allowed = max(100, limit - used)
                    kept.insert(0, {**msg, "content": msg["content"][: allowed * 3] + "...(truncated)"})
                break
        if system_msg:
            kept.insert(0, system_msg)
        return kept

    def _truncate_text(self, text: str, max_tokens: Optional[int] = None) -> str:
        if not text:
            return ""
        limit = max_tokens or RAGConfig.MAX_EMBEDDING_LENGTH
        tokens = self.tokenizer.encode(text)
        return text if len(tokens) <= limit else self.tokenizer.decode(tokens[:limit])

    @staticmethod
    def _running_loop_id() -> int:
        try:
            return id(asyncio.get_running_loop())
        except RuntimeError:
            return 0

    def _get_cached_client(self, url: str, api_key: str) -> AsyncOpenAI:
        key = (url, api_key, self._running_loop_id())
        if key not in self._client_cache:
            timeout_cls = getattr(openai, "Timeout", httpx.Timeout)
            timeout = timeout_cls(self._request_timeout, connect=60.0)
            self._client_cache[key] = AsyncOpenAI(base_url=url, api_key=api_key, timeout=timeout)
        return self._client_cache[key]

    @property
    def client(self) -> AsyncOpenAI:
        return self._get_cached_client(self.vllm_url, self.api_key)

    @property
    def embed_client(self) -> AsyncOpenAI:
        return self._get_cached_client(self.embed_url, self.embed_api_key)

    @staticmethod
    def think_strip(message: Optional[str]) -> str:
        if not message:
            return ""
        if "</think>" in message:
            message = message.split("</think>")[-1]
        return message.replace("<end>", "").strip()

    @staticmethod
    def _prefers_max_completion_tokens(model: str) -> bool:
        name = str(model or "").strip().lower()
        return name.startswith(("gpt-5", "o1", "o3", "o4"))

    async def _retry_transient(self, coro_func, *args, **kwargs):
        retry_errors = (
            httpx.TimeoutException,
            httpx.ConnectError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.RateLimitError,
            openai.InternalServerError,
        )
        for attempt in range(RAGConfig.LLM_MAX_RETRIES):
            try:
                return await coro_func(*args, **kwargs)
            except retry_errors as exc:
                if attempt == RAGConfig.LLM_MAX_RETRIES - 1:
                    raise
                delay = RAGConfig.LLM_RETRY_DELAY * (2 ** attempt)
                self.logger.warning(
                    "Transient API error (%s), retrying in %.1fs (%d/%d)",
                    type(exc).__name__, delay, attempt + 1, RAGConfig.LLM_MAX_RETRIES,
                )
                await asyncio.sleep(delay)

    async def generate_response(
        self,
        messages: list[dict[str, Any]],
        temperature: Optional[float] = None,
        **kwargs,
    ) -> str:
        apply_default_sampling = bool(kwargs.pop("apply_default_sampling", True))
        truncated_messages = self._truncate_messages(messages)
        requested_max = kwargs.get("max_tokens", kwargs.get("max_completion_tokens"))
        token_limit = min(int(requested_max), RAGConfig.MAX_OUTPUT_TOKENS) if requested_max else RAGConfig.MAX_OUTPUT_TOKENS
        model_name = str(kwargs.get("model", self.model_name))
        token_field = "max_completion_tokens" if self._prefers_max_completion_tokens(model_name) else "max_tokens"

        params: dict[str, Any] = {
            "model": model_name,
            "messages": truncated_messages,
            "stream": False,
            token_field: token_limit,
        }
        if temperature is not None:
            params["temperature"] = temperature
        elif apply_default_sampling:
            params["temperature"] = RAGConfig.LLM_TEMPERATURE
        if RAGConfig.LLM_SEED is not None:
            params["seed"] = RAGConfig.LLM_SEED
        if kwargs.get("response_format"):
            params["response_format"] = kwargs["response_format"]
        if kwargs.get("extra_body") is not None:
            params["extra_body"] = kwargs["extra_body"]
        elif RAGConfig.ENABLE_THINKING_KWARGS:
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        response = await self._retry_transient(self.client.chat.completions.create, **params)
        msg = response.choices[0].message
        content = msg.content or getattr(msg, "reasoning_content", "") or ""
        return self.think_strip(content)

    async def generate_json(
        self,
        messages: list[dict[str, str]],
        max_retries: Optional[int] = None,
        **kwargs,
    ) -> dict[str, Any]:
        retries = max(1, max_retries or RAGConfig.RETRY_COUNT)
        hint = ""
        last_error: Optional[Exception] = None
        for attempt in range(retries):
            current = copy.deepcopy(messages)
            if hint:
                current.append({"role": "user", "content": f"SYSTEM: {hint}"})
            raw = await self.generate_response(current, response_format={"type": "json_object"}, **kwargs)
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
                last_error = ValueError(f"Expected JSON object, got {type(parsed).__name__}")
                hint = f"Invalid JSON type '{type(parsed).__name__}'. Output ONLY one JSON object."
            except json.JSONDecodeError as exc:
                last_error = exc
                self.logger.warning("generate_json parse failed (attempt %d/%d): %s", attempt + 1, retries, exc)
                hint = "Output ONLY one valid raw JSON object with double quotes, no markdown fences."
        raise ValueError(f"generate_json failed after {retries} attempts: {last_error}")

    def _is_qwen_embedding_model(self) -> bool:
        return "qwen3-embedding" in (self.embed_model_name or "").lower()

    def _format_query_for_embedding(self, query: str) -> str:
        return f"Instruct: {RAGConfig.EMBEDDING_QUERY_INSTRUCTION}\nQuery:{query}"

    async def _create_embedding_request(self, inputs: list[str]):
        req: dict[str, Any] = {"model": self.embed_model_name, "input": inputs}
        async with self._embed_semaphore:
            return await self._retry_transient(self.embed_client.embeddings.create, **req)

    async def get_embeddings(self, texts: list[str], encoding_type: str = "document") -> list[list[float]]:
        if not texts:
            return []
        max_tokens = max(256, RAGConfig.MAX_EMBEDDING_LENGTH)
        prepared: list[str] = []
        for text in texts:
            cand = self._truncate_text(text, max_tokens=max_tokens)
            if encoding_type == "query" and self._is_qwen_embedding_model():
                cand = self._format_query_for_embedding(cand)
            prepared.append(self._truncate_text(cand, max_tokens=max_tokens))

        embeddings: list[list[float]] = []
        for i in range(0, len(prepared), RAGConfig.EMBEDDING_BATCH_SIZE):
            batch = prepared[i : i + RAGConfig.EMBEDDING_BATCH_SIZE]
            resp = await self._create_embedding_request(batch)
            if len(resp.data) != len(batch):
                raise ValueError(f"Embedding response count mismatch: expected {len(batch)}, got {len(resp.data)}")
            embeddings.extend([item.embedding for item in resp.data])
        return embeddings

    async def get_embedding(self, text: str) -> list[float]:
        res = await self.get_embeddings([text], encoding_type="query")
        if not res or not res[0]:
            raise ValueError("Empty query embedding returned from embedding service.")
        return res[0]

    @classmethod
    async def global_close(cls):
        current_loop = cls._running_loop_id()
        for (_url, _api_key, loop_id), client in list(cls._client_cache.items()):
            if loop_id and current_loop and loop_id != current_loop:
                continue
            close_fn = getattr(client, "aclose", None) or getattr(client, "close", None)
            if callable(close_fn):
                res = close_fn()
                if inspect.isawaitable(res):
                    await res
        cls._client_cache.clear()


def get_llm_client(model_id: str = "local") -> VLLMClient:
    return VLLMClient(model_name=None if model_id == "local" else model_id)
