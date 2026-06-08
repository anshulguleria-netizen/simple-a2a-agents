# General LLM A2A Client

This client is also an LLM agent.

It decides:

- call Agent A for text tasks
- call Agent B for math tasks
- call both if needed

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env
python -m client.llm_agent_client "add 10 and 20"
```

## Direct server tests

```bash
python -m client.llm_agent_client --send-a "count words in hello world"
python -m client.llm_agent_client --send-b "multiply 7 and 8"
```

## Full LLM client flow

```bash
python -m client.llm_agent_client "reverse hello and multiply 5 and 6"
```
