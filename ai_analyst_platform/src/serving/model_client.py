"""
Model Serving Layer
-------------------
Wraps the Anthropic Claude API with:
- Streaming support
- Exponential backoff retry
- Token usage tracking
- Structured tool-use responses
"""

import os
import time
import logging
from typing import Generator, Optional
from dataclasses import dataclass, field

import anthropic

logger = logging.getLogger(__name__)


@dataclass
class ModelResponse:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list = field(default_factory=list)
    stop_reason: str = "end_turn"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ModelClient:
    """
    Claude API client with streaming, retry, and tool-use support.

    Usage:
        client = ModelClient()
        response = client.complete("Summarize this dataset: ...")
        for chunk in client.stream("What is the trend?"):
            print(chunk, end="", flush=True)
    """

    def __init__(
        self,
        model: Optional[str] = None,
        max_tokens: int = 4096,
        max_retries: int = 3,
        system_prompt: Optional[str] = None,
    ):
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model or os.environ.get("MODEL_NAME", "claude-sonnet-4-6")
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.system_prompt = system_prompt or (
            "You are a skilled data analyst assistant. "
            "Provide precise, evidence-based answers with clear reasoning."
        )
        self._total_tokens_used = 0

    # ------------------------------------------------------------------
    # Core completion
    # ------------------------------------------------------------------

    def complete(
        self,
        user_message: str,
        conversation_history: Optional[list] = None,
        tools: Optional[list] = None,
    ) -> ModelResponse:
        """Single-shot completion with optional tool definitions."""
        messages = list(conversation_history or [])
        messages.append({"role": "user", "content": user_message})

        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=messages,
        )
        if tools:
            kwargs["tools"] = tools

        for attempt in range(self.max_retries):
            try:
                response = self.client.messages.create(**kwargs)
                return self._parse_response(response)
            except anthropic.RateLimitError:
                wait = 2 ** attempt
                logger.warning(f"Rate limited. Retrying in {wait}s…")
                time.sleep(wait)
            except anthropic.APIStatusError as e:
                logger.error(f"API error (attempt {attempt+1}): {e}")
                if attempt == self.max_retries - 1:
                    raise

        raise RuntimeError("Max retries exceeded")

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def stream(
        self,
        user_message: str,
        conversation_history: Optional[list] = None,
    ) -> Generator[str, None, None]:
        """Yield text tokens as they stream from the API."""
        messages = list(conversation_history or [])
        messages.append({"role": "user", "content": user_message})

        with self.client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield text

            # Track usage after stream completes
            final = stream.get_final_message()
            self._total_tokens_used += (
                final.usage.input_tokens + final.usage.output_tokens
            )

    # ------------------------------------------------------------------
    # Tool-use (agentic)
    # ------------------------------------------------------------------

    def complete_with_tools(
        self,
        user_message: str,
        tools: list,
        conversation_history: Optional[list] = None,
    ) -> ModelResponse:
        """Complete a request that may invoke one or more tools."""
        return self.complete(user_message, conversation_history, tools=tools)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _parse_response(self, response) -> ModelResponse:
        text_parts = []
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    {"id": block.id, "name": block.name, "input": block.input}
                )

        content = "\n".join(text_parts)
        self._total_tokens_used += (
            response.usage.input_tokens + response.usage.output_tokens
        )

        return ModelResponse(
            content=content,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            tool_calls=tool_calls,
            stop_reason=response.stop_reason,
        )

    @property
    def total_tokens_used(self) -> int:
        return self._total_tokens_used

    def reset_token_counter(self):
        self._total_tokens_used = 0
