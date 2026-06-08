# Agent B - Simple LLM Tool Agent

Agent B is a small A2A server with an LLM and simple tools:

- `add_numbers`
- `multiply_numbers`
- `get_agent_b_info`

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env with your Ollama Cloud details
python -m agent_b_simple_llm.server_b
```

Server runs on `B_PORT`, default `5001`.

## Expose if remote

```bash
ngrok http 5001
```

Use the ngrok URL as `AGENT_B_URL` in the client `.env`.
