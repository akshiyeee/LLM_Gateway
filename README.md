# LLM Gateway

One OpenAI-compatible endpoint in front of several LLM providers. Your app calls the gateway, and the gateway picks a provider, answers repeat requests from cache and switches to a backup when a provider fails.

Built with Python and FastAPI.

```mermaid
flowchart LR
    App -->|"/v1/chat/completions"| G[Gateway]
    G --> C{In cache?}
    C -->|yes| App
    C -->|no| R[Router]
    R --> A[Primary]
    R -.->|if it fails| B[Fallback]
```

## Features

- **Drop-in API:** works with any OpenAI client by changing the base URL, streaming included
- **Routing:** ask for `fast`, `smart` or `auto`, which picks by prompt length
- **Failover:** on a timeout, rate limit, auth error or server error, the next provider gets the request
- **Circuit breakers:** a provider that keeps failing is paused, then tested with a single request. `Retry-After` is respected
- **Caching:** identical non-streaming requests are answered from memory until they expire

## Run it

Needs Python 3.11 or newer.

```bash
git clone https://github.com/akshiyeee/LLM_Gateway.git
cd LLM_Gateway
pip install -r requirements.txt
cp .env.example .env        # add at least one provider key
uvicorn gateway.app:app --port 8000 --env-file .env
```

## Use it

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain circuit breakers in one line."}],
)
print(reply.choices[0].message.content)
```

If you set `GATEWAY_API_KEY`, pass it as `api_key`. Set it before exposing the gateway beyond your own machine.

| Model name | What happens |
|---|---|
| `auto` | `fast` for short prompts, `smart` for long ones |
| `fast`, `smart` | Tries that route's providers in order |
| `groq/openai/gpt-oss-20b` | Goes to that one provider, with no fallback |

Every chat response says who answered in `X-Served-By`. Non-streaming responses also have `X-Cache`. Send `Cache-Control: no-store` to skip the cache.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat, streaming or not |
| `GET /v1/models` | Available route names |
| `GET /stats` | Requests, cache hits, failovers and breaker states |
| `GET /health` | Liveness check |

## Configure it

Providers, routes, timeouts and cache settings are in [`gateway.toml`](gateway.toml). Any provider with an OpenAI-compatible API works. For a local model through Ollama, leave out the key:

```toml
[providers.ollama]
base_url = "http://localhost:11434/v1"
```

Then add `{ provider = "ollama", model = "your-model" }` to a route.

## Test it

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests run the full app against fake providers, so they need no keys or network.

## Limits

- Cache, stats and breaker states live in memory, so they reset on restart and aren't shared between workers
- Once a stream has started it can't switch provider. A drop is reported to the client as an error event
