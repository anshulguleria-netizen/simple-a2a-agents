"""Agent A server: tiny LLM agent with small text tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from python_a2a import A2AServer, AgentCard, AgentSkill, Message, MessageRole, TextContent, run_server

from common.env_utils import getenv_int, getenv_str, load_env
from common.llm_utils import call_llm, extract_json_object
from common.logging_utils import setup_logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_env(PROJECT_ROOT / ".env")

LOGGER = setup_logger(
    name="agent_a_simple_llm",
    log_file=PROJECT_ROOT / "logs" / "agent_a_simple_llm.log",
    level=getenv_str("LOG_LEVEL", "INFO"),
)


def count_words(text: str) -> dict[str, int]:
    """Return simple text statistics."""
    words = [word for word in text.split() if word.strip()]
    return {"words": len(words), "characters": len(text)}


def reverse_text(text: str) -> str:
    """Return reversed text."""
    return text[::-1]


def get_agent_a_info() -> str:
    """Return a short description of Agent A."""
    return "Agent A is a small LLM agent. Tools: count_words, reverse_text, get_agent_a_info."


TOOLS = {
    "count_words": count_words,
    "reverse_text": reverse_text,
    "get_agent_a_info": get_agent_a_info,
}


class AgentA(A2AServer):
    """A2A server wrapping a simple LLM + text tools loop."""

    def __init__(self) -> None:
        host = getenv_str("A_HOST", "0.0.0.0")
        port = getenv_int("A_PORT", 5002)
        card = AgentCard(
            name="Agent A - Text Helper",
            description="A tiny LLM agent with simple text tools.",
            url=f"http://{host}:{port}",
            version="0.1.0",
            skills=[
                AgentSkill(
                    name="text_tools",
                    description="Can count words/chars or reverse text using tools, then explain the result.",
                    tags=["llm", "tools", "text"],
                    examples=["count words in hello world", "reverse Saksham"],
                )
            ],
        )
        super().__init__(agent_card=card)

    def handle_message(self, message: Message) -> Message:
        user_text = getattr(message.content, "text", "")
        LOGGER.info("Incoming user_text=%s", user_text)

        try:
            result = self.answer(user_text)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Agent A failed")
            result = f"Agent A error: {exc}"

        LOGGER.info("Outgoing result=%s", result[:1000])
        return Message(
            content=TextContent(text=result),
            role=MessageRole.AGENT,
            parent_message_id=message.message_id,
            conversation_id=message.conversation_id,
        )

    def answer(self, user_text: str) -> str:
        """Choose a tool using the LLM, execute it, then ask the LLM to explain."""
        tool_plan = self._select_tool(user_text)
        tool_name = tool_plan.get("tool_name", "get_agent_a_info")
        tool_args = tool_plan.get("tool_args", {})

        if tool_name not in TOOLS:
            tool_name = "get_agent_a_info"
            tool_args = {}

        tool_result = TOOLS[tool_name](**tool_args)
        LOGGER.info("Tool used=%s args=%s result=%s", tool_name, tool_args, tool_result)

        final_prompt = f"""
User asked: {user_text}
Tool used: {tool_name}
Tool result: {tool_result}

Give a short, clear final answer.
""".strip()
        return call_llm(
            system_prompt="You are Agent A, a concise text-helper LLM agent.",
            user_prompt=final_prompt,
            temperature=0.0,
        )

    def _select_tool(self, user_text: str) -> dict[str, Any]:
        """LLM tool selector with a simple fallback."""
        system_prompt = """
You are Agent A tool selector.
Choose exactly one tool.
Return ONLY JSON. No markdown.
Available tools:
1. count_words(text: string)
2. reverse_text(text: string)
3. get_agent_a_info()
Schema:
{"tool_name":"count_words|reverse_text|get_agent_a_info","tool_args":{}}
""".strip()
        try:
            raw = call_llm(system_prompt, user_text, temperature=0.0)
            return extract_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("LLM tool selection failed; using fallback. error=%s", exc)
            lower = user_text.lower()
            if "reverse" in lower:
                text = user_text.split("reverse", 1)[-1].strip() or user_text
                return {"tool_name": "reverse_text", "tool_args": {"text": text}}
            if "count" in lower or "word" in lower or "char" in lower:
                return {"tool_name": "count_words", "tool_args": {"text": user_text}}
            return {"tool_name": "get_agent_a_info", "tool_args": {}}


if __name__ == "__main__":
    host = getenv_str("A_HOST", "0.0.0.0")
    port = getenv_int("A_PORT", 5002)
    LOGGER.info("Starting Agent A on %s:%s", host, port)
    run_server(AgentA(), host=host, port=port, debug=False)
