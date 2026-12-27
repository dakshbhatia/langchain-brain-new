"""Inject citations into model requests without adding them to thread history."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from brain import Brain
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage


@dataclass(frozen=True, slots=True, repr=False)
class MemoryTurn:
    """Ephemeral server-side context. Never accept it from the model or wire."""
    _owner: object
    _user: str
    _question: str
    _quotes: tuple[str, ...]


def _thinking(block: object, anthropic: bool) -> bool:
    if not isinstance(block, dict):
        return False
    # ChatAnthropic returns native blocks or LangChain v1 content blocks.
    if anthropic and block.get("type") == "reasoning":
        return True
    if anthropic and block.get("type") == "non_standard":
        block = block.get("value")
    return isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking")


def _finished_turns(history: list[AnyMessage]) -> list[AnyMessage]:
    """The graph omits the quotes Claude saw. Its earlier thinking cannot follow a new prefix."""
    result = []
    for message in history:
        if isinstance(message, AIMessage) and isinstance(message.content, list):
            anthropic = message.response_metadata.get("model_provider") == "anthropic"
            kept = [part for part in message.content if not _thinking(part, anthropic)]
            if len(kept) != len(message.content):
                if not kept and not message.tool_calls:
                    continue
                message = message.model_copy(update={"content": kept})
        result.append(message)
    return result


class BrainMemoryMiddleware(AgentMiddleware[AgentState, MemoryTurn]):
    """One store per project. Authorize each read and each model disclosure."""

    def __init__(
        self, store: Brain, *,
        authorize: Callable[[str, Literal["read", "send"]], bool],
    ) -> None:
        self._store = store
        self._authorize = authorize
        self._owner = object()

    def _check(self, user: str, action: Literal["read", "send"]) -> None:
        if self._authorize(user, action) is not True:
            raise PermissionError("Brain memory access denied")

    def prepare(self, *, user: str, question: str) -> tuple[MemoryTurn, tuple]:
        """Return a fresh context and separate handles for the authorized caller."""
        if not isinstance(user, str) or not user.strip() or not isinstance(question, str) or not question.strip():
            raise ValueError("Supply an authorized user and a nonempty question")
        self._check(user, "read")
        citations = tuple(self._store.recall(question, user=user).citations)
        turn = MemoryTurn(self._owner, user, question, tuple(c.text for c in citations))
        return turn, citations

    async def aprepare(self, *, user: str, question: str) -> tuple[MemoryTurn, tuple]:
        """Run the blocking local or hosted read outside the event loop."""
        return await asyncio.to_thread(self.prepare, user=user, question=question)

    def _request(self, request: ModelRequest[MemoryTurn]) -> ModelRequest[MemoryTurn]:
        turn = request.runtime.context
        if not isinstance(turn, MemoryTurn) or turn._owner is not self._owner:
            raise PermissionError("Prepare a fresh turn for this application")
        messages = request.messages
        latest = next((i for i in reversed(range(len(messages))) if isinstance(messages[i], HumanMessage)), None)
        if latest is None or messages[latest].content != turn._question:
            raise PermissionError("The current question differs from the prepared turn")
        self._check(turn._user, "send")
        # A quiet read can follow a turn with quotes. Keep the current turn,
        # including all its tool calls, exactly as the model produced it.
        if latest and getattr(request.model, "_llm_type", None) == "anthropic-chat":
            messages = _finished_turns(messages[:latest]) + messages[latest:]
        if turn._quotes:
            data = HumanMessage(content=json.dumps({"saved_quotes": turn._quotes}))
            messages = [data, *messages]
        return request if messages is request.messages else request.override(messages=messages)

    def wrap_model_call(self, request, handler):
        return handler(self._request(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._request(request))
