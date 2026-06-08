"""General LLM client agent that can call Agent A and Agent B over A2A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common.a2a_utils import call_agent
from common.env_utils import getenv_str, load_env
from common.llm_utils import call_llm, extract_json_object
from common.logging_utils import setup_logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_env(PROJECT_ROOT / ".env")

LOGGER = setup_logger(
    name="simple_llm_a2a_client",
    log_file=PROJECT_ROOT / "logs" / "simple_llm_a2a_client.log",
    level=getenv_str("LOG_LEVEL", "INFO"),
)


def plan_route(user_question: str) -> dict[str, Any]:
    """Use the client LLM to decide which remote agent server to call."""
    system_prompt = """
You are the client/controller LLM agent.
You can call two remote A2A agents:

Agent A: text helper. Good for word count, character count, reversing text.
Agent B: math helper. Good for addition and multiplication.

Return ONLY JSON. No markdown.
Schema:
{
  "route": "agent_a" | "agent_b" | "both",
  "question_for_a": "message to Agent A, or empty string",
  "question_for_b": "message to Agent B, or empty string",
  "reason": "short reason"
}
""".strip()
    raw = call_llm(system_prompt=system_prompt, user_prompt=user_question, temperature=0.0)
    return extract_json_object(raw)


def fallback_route(user_question: str) -> dict[str, Any]:
    """Deterministic route if LLM planner fails."""
    lower = user_question.lower()
    math_words = ["add", "sum", "plus", "multiply", "product", "times", "*"]
    text_words = ["word", "count", "character", "reverse", "text"]
    needs_b = any(word in lower for word in math_words)
    needs_a = any(word in lower for word in text_words)

    if needs_a and needs_b:
        route = "both"
    elif needs_b:
        route = "agent_b"
    else:
        route = "agent_a"

    return {
        "route": route,
        "question_for_a": user_question if route in {"agent_a", "both"} else "",
        "question_for_b": user_question if route in {"agent_b", "both"} else "",
        "reason": "fallback keyword routing",
    }


def run_client_agent(user_question: str) -> str:
    """Plan, call remote A2A agents, and synthesize the final answer."""
    agent_a_url = getenv_str("AGENT_A_URL", "http://localhost:5002")
    agent_b_url = getenv_str("AGENT_B_URL", "http://localhost:5001")

    try:
        plan = plan_route(user_question)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("LLM route planning failed; using fallback. error=%s", exc)
        plan = fallback_route(user_question)

    LOGGER.info("Route plan=%s", json.dumps(plan, ensure_ascii=False))

    route = plan.get("route", "agent_a")
    responses: dict[str, str] = {}

    if route in {"agent_a", "both"}:
        question_for_a = plan.get("question_for_a") or user_question
        LOGGER.info("Calling Agent A at %s with %s", agent_a_url, question_for_a)
        responses["agent_a"] = call_agent(agent_a_url, question_for_a)

    if route in {"agent_b", "both"}:
        question_for_b = plan.get("question_for_b") or user_question
        LOGGER.info("Calling Agent B at %s with %s", agent_b_url, question_for_b)
        responses["agent_b"] = call_agent(agent_b_url, question_for_b)

    synth_prompt = f"""
Original user question:
{user_question}

Client route plan:
{json.dumps(plan, indent=2, ensure_ascii=False)}

Remote agent responses:
{json.dumps(responses, indent=2, ensure_ascii=False)}

Give the final answer to the user. Keep it short and clear.
""".strip()

    final_answer = call_llm(
        system_prompt="You are the final client LLM agent. Combine remote agent responses into one useful answer.",
        user_prompt=synth_prompt,
        temperature=0.0,
    )
    return final_answer


def main() -> None:
    parser = argparse.ArgumentParser(description="General LLM A2A client agent")
    parser.add_argument("question", nargs="*", help="User question")
    parser.add_argument("--send-a", help="Directly send a message to Agent A")
    parser.add_argument("--send-b", help="Directly send a message to Agent B")
    args = parser.parse_args()

    agent_a_url = getenv_str("AGENT_A_URL", "http://localhost:5002")
    agent_b_url = getenv_str("AGENT_B_URL", "http://localhost:5001")

    if args.send_a:
        print(call_agent(agent_a_url, args.send_a))
        return

    if args.send_b:
        print(call_agent(agent_b_url, args.send_b))
        return

    user_question = " ".join(args.question).strip()
    if not user_question:
        raise SystemExit("Please provide a question. Example: python -m client.llm_agent_client 'add 10 and 20'")

    print(run_client_agent(user_question))


if __name__ == "__main__":
    main()
