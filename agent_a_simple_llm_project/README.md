# Agent A - Simple LLM Tool Agent

Agent A is a small A2A server with an LLM and simple tools:

- `count_words`
- `reverse_text`
- `get_agent_a_info`

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env with your Ollama Cloud details
python -m agent_a_simple_llm.server_a
```

Server runs on `A_PORT`, default `5002`.

## Expose if remote

```bash
ngrok http 5002
```

Use the ngrok URL as `AGENT_A_URL` in the client `.env`.
