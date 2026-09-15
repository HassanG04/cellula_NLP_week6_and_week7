# Context-Aware Ollama Assistant

A local Flask application with a finite tool-routing workflow: split context from a question,
judge its presence and relevance, retrieve a Wikipedia summary when needed, then generate an
answer from the resulting source. It is not an unbounded autonomous agent.

```mermaid
flowchart LR
    U[Validated request] --> S[Context splitter]
    S --> J[Presence and relevance checks]
    J -->|usable| G[Grounded generation]
    J -->|absent| W[Wikipedia summary]
    W -->|found| G
    W -->|empty or failed| A[Abstain]
    G --> R[Answer + source + tool trace]
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest ruff
ollama pull qwen3:4b
python app.py
```

Set the variables in `.env.example` in your environment. The adapter uses the documented
[Ollama generation API](https://docs.ollama.com/api/generate) and
[model-list readiness API](https://docs.ollama.com/api/tags). Ollama must run separately.
No model download or network request happens on module import.

Visit `/` or `/chat`. `POST /api/chat` accepts `{"input":"your question"}` and returns
the answer, source category, tool status/duration trace, total workflow latency, and the final
generation's returned token counts. `/health` is liveness; `/ready` verifies the configured
model is available. Invalid inputs return 400/415, model failures return a safe 503, and tool
failures are logged rather than silently disappearing. Request/source text is not logged.

## Test

```bash
pytest -q
ruff check app.py main.py agent tools tests
ruff format --check app.py main.py agent tools tests
```

Tests verify routing, invalid structured splitter output, empty retrieval, failed tools, and
API input/liveness/readiness using fake tools and a fake model. They do not establish real
answer correctness, hallucination resistance, or live Ollama performance.

The demo stores no users or conversations; a database and orchestrator are unnecessary.
No cloud or public deployment is claimed. The local development server has no authentication
or rate limiting and must not be exposed publicly without those controls. Wikipedia summaries
can be incomplete or ambiguous. Prompt instructions alone do not eliminate prompt injection.
