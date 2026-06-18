# Ren — a health-coaching AI agent

Ren is a warm, grounded wellness coach for a 14-day sleep & energy reset. It does
three things and remembers within a session:

1. **Onboards** — turns a free-text self-description into a structured profile.
2. **Runs adaptive daily check-ins** — questions change with the protocol day.
3. **Answers protocol questions, grounded** — replies are bounded to a reference
   document. If something isn't in the doc, Ren says so instead of guessing.

Inference runs on **Groq**. The agent is a hand-built router plus tool dispatch —
no LangChain, no vector DB, no embeddings. The whole codebase reads top to bottom.

---

## Quickstart (local)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set GROQ_API_KEY=...

uvicorn app.main:app --reload
```

Open <http://localhost:8000> for the chat UI, or hit the headline endpoint
directly in a browser:

```
http://localhost:8000/agent?query=I'm Maya, 29, want better afternoon energy&session=demo
```

`/` and `/health` boot even without a key; endpoints that call the model return a
clean `{"error": ...}` if the key is missing.

---

## API

All agent responses use one envelope:

```json
{
  "session_id": "demo",
  "intent": "protocol_qa",
  "reply": "...",
  "protocol_day": 1,
  "profile": { "...": "..." },
  "grounded": true,
  "sources": ["protocol - Caffeine Details"]
}
```

| Method | Path | Behavior |
|---|---|---|
| GET  | `/` | Serve the chat UI. |
| GET  | `/health` | `{"status","model","protocol"}`. Works without a key. |
| GET  | `/agent?query=&session=&day=` | **Headline endpoint.** Route and respond. `query` required; `session` preserves memory; `day` overrides the protocol day (for demos). |
| POST | `/agent` | Same, with JSON body `{query, session?, day?}`. Used by the UI. |
| POST | `/onboard` | Force onboarding from `{text, session?}`. |
| POST | `/ask` | Force grounded protocol Q&A from `{question, session?}`. |
| GET  | `/session/{id}` | Stored session (profile, check-ins, transcript); 404 if unknown. |
| POST | `/session/{id}/advance?to_day=` | Set the protocol day. |

The `day` parameter is what the UI's **Day dial** sends — flip Day 1 vs Day 5 and
watch the check-in questions change.

---

## Architecture

```
app/
  config.py        env-driven settings (model IDs, doc path, generation defaults)
  models.py        Pydantic v2 state: PatientProfile, Turn, CheckIn, Session, AgentReply
  groq_client.py   the ONLY module that talks to Groq (chat + JSON mode)
  knowledge.py     reference-doc loader + keyword retriever (the grounding layer)
  memory.py        thread-safe in-process session store (memory.store singleton)
  prompts.py       shared VOICE block + all prompt templates
  agent.py         orchestrator: intent routing + skill dispatch + memory updates
  skills/
    onboarding.py  free text -> structured profile + warm welcome
    checkin.py     day-aware check-in questions, with continuity
    protocol_qa.py grounded answer over the reference doc
data/protocol.md   the reference document
web/index.html     single-file chat UI with the Day dial
tests/test_agent.py integration tests against the real Groq API
```

Request flow: `main.py` → `agent.handle()` → deterministic onboarding guard or the
LLM router (`llama-3.1-8b-instant`, JSON mode) → a skill → `AgentReply`. Grounded
Q&A retrieves the top sections from `knowledge.py` and passes only those to
`llama-3.3-70b-versatile` at low temperature.

The retriever interface (`retrieve` / `context_block`) is isolated, so it could be
swapped for an embedding index later without touching callers.

---

## Swapping the protocol document

Point `PROTOCOL_DOC` at any `.md`, `.txt`, or `.pdf` file:

```bash
PROTOCOL_DOC=data/my_protocol.pdf uvicorn app.main:app
```

`.md`/`.txt` are read directly; `.pdf` is parsed via `pypdf`. The document is split
into sections by Markdown headings, so well-headed docs retrieve best.

---

## Tests

```bash
pytest                 # or: python tests/test_agent.py
```

The suite calls the **real Groq API**, so it needs `GROQ_API_KEY` set (it reads
`.env`). With no key the suite skips cleanly. Because model output is
non-deterministic, the tests assert on invariants (intent, grounding, populated
fields, day carried through) rather than exact wording.

---

## Deploy

**Render** — `render.yaml` defines a free web service. Create the service from the
repo, then set `GROQ_API_KEY` in the dashboard (it's marked `sync: false`, so it is
never committed). Build: `pip install -r requirements.txt`. Start:
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`.

**Docker** —

```bash
docker build -t ren .
docker run -p 8000:8000 -e GROQ_API_KEY=sk-... ren
```

**Railway / Heroku-style** — the `Procfile` runs the same uvicorn command on
`$PORT`. `runtime.txt` pins Python 3.11.9.

---

## Scope

In scope (MVP): onboarding, adaptive check-ins, grounded Q&A, intent routing,
in-session memory, the web UI, the query-param endpoint, tests, and deploy config.

Out of scope: auth, durable cross-session storage, multi-document corpora,
multi-user accounts, and any medical advice or diagnosis. Ren coaches wellness
habits and defers anything medical to a clinician.
