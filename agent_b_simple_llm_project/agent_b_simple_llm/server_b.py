"""Agent B server: tiny LLM agent with small math tools."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from python_a2a import A2AServer, AgentCard, AgentSkill, Message, MessageRole, TextContent, run_server

from common.env_utils import getenv_int, getenv_str, load_env
from common.llm_utils import call_llm, extract_json_object
from common.logging_utils import setup_logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_env(PROJECT_ROOT / ".env")

LOGGER = setup_logger(
    name="agent_b_simple_llm",
    log_file=PROJECT_ROOT / "logs" / "agent_b_simple_llm.log",
    level=getenv_str("LOG_LEVEL", "INFO"),
)


def add_numbers(a: float, b: float) -> float:
    """Return a + b."""
    return a + b


def multiply_numbers(a: float, b: float) -> float:
    """Return a * b."""
    return a * b


def get_agent_b_info() -> str:
    """Return a short description of Agent B."""
    return "Agent B is a small LLM agent. Tools: add_numbers, multiply_numbers, get_agent_b_info."


TOOLS = {
    "add_numbers": add_numbers,
    "multiply_numbers": multiply_numbers,
    "get_agent_b_info": get_agent_b_info,
}


class AgentB(A2AServer):
    """A2A server wrapping a simple LLM + tools loop."""

    def __init__(self) -> None:
        host = getenv_str("B_HOST", "0.0.0.0")
        port = getenv_int("B_PORT", 5001)
        card = AgentCard(
            name="Agent B - Math Helper",
            description="A tiny LLM agent with simple math tools.",
            url=f"http://{host}:{port}",
            version="0.1.0",
            skills=[
                AgentSkill(
                    name="math_tools",
                    description="Can add and multiply numbers using tools, then explain the result.",
                    tags=["llm", "tools", "math"],
                    examples=["add 10 and 20", "multiply 7 and 8"],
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
            LOGGER.exception("Agent B failed")
            result = f"Agent B error: {exc}"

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
        tool_name = tool_plan.get("tool_name", "get_agent_b_info")
        tool_args = tool_plan.get("tool_args", {})

        if tool_name not in TOOLS:
            tool_name = "get_agent_b_info"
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
            system_prompt="You are Agent B, a concise math-helper LLM agent.",
            user_prompt=final_prompt,
            temperature=0.0,
        )

    def _select_tool(self, user_text: str) -> dict[str, Any]:
        """LLM tool selector with a deterministic regex fallback."""
        system_prompt = """
You are Agent B tool selector.
Choose exactly one tool.
Return ONLY JSON. No markdown.
Available tools:
1. add_numbers(a: number, b: number)
2. multiply_numbers(a: number, b: number)
3. get_agent_b_info()
Schema:
{"tool_name":"add_numbers|multiply_numbers|get_agent_b_info","tool_args":{}}
""".strip()
        try:
            raw = call_llm(system_prompt, user_text, temperature=0.0)
            return extract_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("LLM tool selection failed; using fallback. error=%s", exc)
            numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", user_text)]
            lower = user_text.lower()
            if len(numbers) >= 2 and any(word in lower for word in ["multiply", "product", "times", "*"]):
                return {"tool_name": "multiply_numbers", "tool_args": {"a": numbers[0], "b": numbers[1]}}
            if len(numbers) >= 2 and any(word in lower for word in ["add", "sum", "plus", "+"]):
                return {"tool_name": "add_numbers", "tool_args": {"a": numbers[0], "b": numbers[1]}}
            return {"tool_name": "get_agent_b_info", "tool_args": {}}


if __name__ == "__main__":
    host = getenv_str("B_HOST", "0.0.0.0")
    port = getenv_int("B_PORT", 5001)
    LOGGER.info("Starting Agent B on %s:%s", host, port)
    run_server(AgentB(), host=host, port=port, debug=False)
