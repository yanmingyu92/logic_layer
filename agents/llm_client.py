"""
LLM Client — Unified interface for DeepSeek and GLM APIs
==========================================================
Both DeepSeek and GLM expose OpenAI-compatible endpoints, so we use
the openai Python SDK with custom base_url and api_key.

Configuration is loaded from .env file:
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    GLM_API_KEY, GLM_BASE_URL, GLM_MODEL

Usage:
    from agents.llm_client import get_llm_client, LLMProvider

    client = get_llm_client(LLMProvider.DEEPSEEK)
    response = client.chat("What is MMRM?", system="You are a biostatistician.")
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

# Load .env from project root
_env_path = Path(__file__).parent.parent / ".env"
load_dotenv(_env_path)

# Transient API failures that warrant retry with backoff. The OpenAI SDK only
# retries twice by default; during long uncapped runs a sustained connectivity
# or throttle window otherwise turns a single blip into a permanent 0.000
# record (see the v14 cascade where both arms mass-failed on 'Connection
# error.'/rate-limit). We widen both the SDK's own retries and add an outer
# exponential-backoff loop on top.
_RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)
_MAX_RETRIES = 6
_BACKOFF_BASE_SEC = 4.0
_BACKOFF_CAP_SEC = 120.0


def create_with_retries(client: OpenAI, kwargs: dict[str, Any]):
    """Call chat.completions.create, retrying transient failures with backoff.

    Sits on top of the SDK's own retries so a sustained connectivity/throttle
    window does not collapse into a permanent error record. Non-transient
    failures (auth, bad request) and exhausted retries re-raise unchanged.
    Shared by LLMClient (C4 path) and workflow_v2 (C1 path) so both conditions
    have identical resilience.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except _RETRYABLE_ERRORS as exc:
            last_exc = exc
            if attempt >= _MAX_RETRIES:
                break
            delay = min(_BACKOFF_CAP_SEC, _BACKOFF_BASE_SEC * (2 ** attempt))
            time.sleep(delay + random.uniform(0, delay * 0.25))
    raise last_exc


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    DEEPSEEK = "deepseek"
    GLM = "glm"
    OPENROUTER = "openrouter"


@dataclass
class LLMCallRecord:
    """Telemetry record for a single LLM API call."""
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    finish_reason: str
    tool_calls: list[dict] = field(default_factory=list)
    cost_usd: float = 0.0


# Pricing per 1M tokens (DeepSeek docs checked 2026-05-26; cache-hit discounts not modeled here)
PRICING = {
    "deepseek-v4-flash": {"input": 0.14, "output": 0.28},
    "deepseek-v4-pro": {"input": 0.435, "output": 0.87},      # promotional price through 2026-05-31
    "deepseek-chat": {"input": 0.14, "output": 0.28},         # legacy alias; deprecates 2026-07-24
    "deepseek-reasoner": {"input": 0.14, "output": 0.28},     # legacy alias; deprecates 2026-07-24
    "glm-5.1": {"input": 0.00, "output": 0.00},              # GLM free tier (update if paid)
    "glm-4-plus": {"input": 0.50, "output": 0.50},           # GLM-4-Plus estimate
    "openai/gpt-4.1": {"input": 2.00, "output": 8.00},       # via OpenRouter (listing 2026-06-13)
    "anthropic/claude-sonnet-4.5": {"input": 3.00, "output": 15.00},  # via OpenRouter (listing 2026-06-13)
}


def deepseek_chat_request_overrides(model: str, temperature: float) -> dict[str, Any]:
    """Return DeepSeek V4 request options, defaulting to non-thinking deterministic mode."""
    if not model.startswith("deepseek-v4-"):
        return {"temperature": temperature}
    thinking = os.getenv("DEEPSEEK_THINKING", "disabled").strip().lower()
    if thinking not in {"enabled", "disabled"}:
        thinking = "disabled"
    opts: dict[str, Any] = {"extra_body": {"thinking": {"type": thinking}}}
    if thinking == "enabled":
        effort = os.getenv("DEEPSEEK_REASONING_EFFORT", "high").strip().lower()
        opts["reasoning_effort"] = "max" if effort == "max" else "high"
    else:
        opts["temperature"] = temperature
    return opts


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate API cost in USD based on token counts and model pricing."""
    prices = PRICING.get(model, {"input": 0.0, "output": 0.0})
    cost = (prompt_tokens * prices["input"] + completion_tokens * prices["output"]) / 1_000_000
    return round(cost, 6)


class LLMClient:
    """
    Unified LLM client wrapping OpenAI-compatible APIs.
    Supports both DeepSeek and GLM with automatic telemetry collection.
    """

    def __init__(
        self,
        provider: LLMProvider,
        temperature: float = 0.0,
        max_tokens: int | None = 4096,
    ):
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.call_history: list[LLMCallRecord] = []

        if provider == LLMProvider.DEEPSEEK:
            self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
            self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
        elif provider == LLMProvider.GLM:
            self.api_key = os.getenv("GLM_API_KEY", "")
            self.base_url = os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
            self.model = os.getenv("GLM_MODEL", "glm-5.1")
        elif provider == LLMProvider.OPENROUTER:
            # OpenRouter aggregator (OpenAI-compatible). Key is stored as
            # `openrouter` in .env (also accept OPENROUTER_API_KEY). Default model
            # is a frontier, non-thinking model that honors temperature=0, for
            # regime parity with the DeepSeek-non-thinking / GLM arms.
            self.api_key = os.getenv("openrouter", "") or os.getenv("OPENROUTER_API_KEY", "")
            self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
            self.model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1")
        else:
            raise ValueError(f"Unknown provider: {provider}")

        if not self.api_key:
            raise ValueError(
                f"API key not found for {provider.value}. "
                f"Set {provider.value.upper()}_API_KEY in .env"
            )

        # max_retries widens the SDK's built-in backoff (default 2); timeout is
        # generous because heavy uncapped reasoning calls (e.g. GLM MMRM) can
        # legitimately run ~18 min before the first byte of the final answer.
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=4,
            timeout=1500.0,
        )

    def _create_with_retries(self, kwargs: dict[str, Any]):
        return create_with_retries(self._client, kwargs)

    def chat(
        self,
        user_message: str,
        system: str | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
        messages: list[dict] | None = None,
    ) -> dict[str, Any]:
        """
        Send a chat completion request.

        Args:
            user_message: The user's message
            system: Optional system prompt
            tools: Optional list of tool schemas for function calling
            tool_choice: Optional tool choice strategy ('auto', 'none', or specific)
            messages: Optional full message history (overrides user_message/system)

        Returns:
            {
                "content": str,           # The assistant's response text
                "tool_calls": list[dict],  # Any tool calls made
                "record": LLMCallRecord,   # Telemetry record
                "raw": dict,               # Raw API response
            }
        """
        if messages is None:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": user_message})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.provider == LLMProvider.DEEPSEEK:
            kwargs.update(deepseek_chat_request_overrides(self.model, self.temperature))
        else:
            kwargs["temperature"] = self.temperature

        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice

        start_time = time.time()
        response = self._create_with_retries(kwargs)
        latency = time.time() - start_time

        choice = response.choices[0]
        usage = response.usage

        # Extract tool calls if present
        tool_calls_data = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls_data.append({
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                })

        # Build telemetry record
        record = LLMCallRecord(
            provider=self.provider.value,
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            latency_seconds=round(latency, 3),
            finish_reason=choice.finish_reason or "unknown",
            tool_calls=tool_calls_data,
            cost_usd=_estimate_cost(
                self.model,
                usage.prompt_tokens if usage else 0,
                usage.completion_tokens if usage else 0,
            ),
        )
        self.call_history.append(record)

        return {
            "content": choice.message.content or "",
            "tool_calls": tool_calls_data,
            "record": record,
            "raw": response.model_dump(),
        }

    def multi_turn(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_rounds: int = 10,
        tool_executor: callable | None = None,
    ) -> dict[str, Any]:
        """
        Run a multi-turn conversation with tool use.
        The LLM calls tools, we execute them, feed results back, repeat.

        Args:
            messages: Initial message history
            tools: Tool schemas for function calling
            max_rounds: Max tool-use rounds before stopping
            tool_executor: Function that takes (tool_name, arguments) -> result

        Returns:
            {
                "final_content": str,
                "messages": list[dict],  # Full conversation history
                "records": list[LLMCallRecord],
                "total_tokens": int,
                "total_cost_usd": float,
            }
        """
        all_records = []
        conversation = list(messages)

        for round_num in range(max_rounds):
            result = self.chat(
                user_message="",  # ignored when messages is provided
                messages=conversation,
                tools=tools,
            )
            all_records.append(result["record"])

            assistant_msg = {"role": "assistant", "content": result["content"]}
            if result["tool_calls"]:
                assistant_msg["tool_calls"] = result["tool_calls"]
            conversation.append(assistant_msg)

            # If no tool calls, we're done
            if not result["tool_calls"]:
                break

            # Execute each tool call and feed results back
            if tool_executor is None:
                break

            for tc in result["tool_calls"]:
                import json
                tool_name = tc["function"]["name"]
                try:
                    tool_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    tool_args = {}

                tool_result = tool_executor(tool_name, tool_args)
                conversation.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(tool_result, default=str),
                })

        total_tokens = sum(r.total_tokens for r in all_records)
        total_cost = sum(r.cost_usd for r in all_records)

        return {
            "final_content": conversation[-1].get("content", "") if conversation else "",
            "messages": conversation,
            "records": all_records,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
        }

    @property
    def total_tokens(self) -> int:
        """Total tokens used across all calls."""
        return sum(r.total_tokens for r in self.call_history)

    @property
    def total_cost(self) -> float:
        """Total API cost in USD across all calls."""
        return sum(r.cost_usd for r in self.call_history)

    def __repr__(self) -> str:
        return f"LLMClient(provider={self.provider.value}, model={self.model})"


# =============================================================================
# Factory
# =============================================================================

def get_llm_client(
    provider: LLMProvider | str = LLMProvider.DEEPSEEK,
    temperature: float = 0.0,
    max_tokens: int | None = 4096,
) -> LLMClient:
    """
    Create an LLM client for the specified provider.

    Args:
        provider: 'deepseek' or 'glm'
        temperature: Sampling temperature (0.0 for deterministic)
        max_tokens: Maximum completion tokens; None omits the cap so the
            provider default applies (matches the uncapped C1 workflow path)

    Returns:
        LLMClient configured for the specified provider
    """
    if isinstance(provider, str):
        provider = LLMProvider(provider.lower())
    return LLMClient(provider=provider, temperature=temperature, max_tokens=max_tokens)
