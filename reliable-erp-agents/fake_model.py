"""Scripted chat model so every example runs offline and deterministically."""

import json

from langchain.messages import AIMessage, AIMessageChunk, ToolCall
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from langchain_core.outputs import ChatGenerationChunk


class ScriptedModel(GenericFakeChatModel):
    """GenericFakeChatModel that works inside create_agent.

    create_agent calls bind_tools, which the base fake does not implement.
    The base _stream also drops tool_calls, so streamed runs (stream_events)
    would see an empty turn; here each scripted turn streams as one chunk.
    """

    def bind_tools(self, tools, **kwargs):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self._generate(messages, stop, run_manager, **kwargs)
        msg = msg.generations[0].message
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=msg.content,
                id=msg.id,
                tool_call_chunks=[
                    {
                        "name": tc["name"],
                        "args": json.dumps(tc["args"]),
                        "id": tc["id"],
                        "index": i,
                    }
                    for i, tc in enumerate(msg.tool_calls)
                ],
                chunk_position="last",
            )
        )


def script(*turns: AIMessage | str) -> ScriptedModel:
    return ScriptedModel(messages=iter(turns))


def call(tool_name: str, /, call_id: str = "call_1", **args) -> AIMessage:
    """An assistant turn that requests exactly one tool call."""
    return AIMessage(
        content="",
        tool_calls=[ToolCall(name=tool_name, args=args, id=call_id)],
    )
