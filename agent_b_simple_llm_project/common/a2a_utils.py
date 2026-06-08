"""Small helpers for A2A client/server messages."""

from __future__ import annotations

import json
from typing import Any

from python_a2a import A2AClient, Message, MessageRole, TextContent


def make_user_message(text: str) -> Message:
    return Message(content=TextContent(text=text), role=MessageRole.USER)


def text_from_message(message: Message) -> str:
    return getattr(message.content, "text", "")


def call_agent(agent_url: str, payload: dict[str, Any] | str) -> str:
    """Send a request to an A2A server and return response text."""
    client = A2AClient(agent_url)
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    response = client.send_message(make_user_message(text))
    return text_from_message(response)
