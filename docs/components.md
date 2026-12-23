# Components

How each part works, with its own test results.

## SQL tool (extension)
A question becomes one SQLite `SELECT`, which is checked, run read-only, and shown with its rows. The LLM writes the query and never writes the numbers: the answer is rendered from the rows.

```powershell
python -m app.sql.seed                                        # build data/rm.sqlite (synthetic)
python -m app.sql.tool "Which three clients have the highest AUM?"
python -m eval.sql_eval                                       # scores the tool on 15 questions
```

**Guardrails**, in two independent layers:
1. `app/sql/guardrails.py` parses with `sqlglot`: one statement, `SELECT` only, table allowlist, no recursion, at least one real table, row limit 100. The SQL that runs is regenerated from the checked parse tree.
2. `app/sql/tool.py`: connection opened with `mode=ro`, a SQLite authorizer that denies everything except reads of the allowlisted tables, and a 5 s time limit.

A rejected or failing query goes back to the model with the error (at most 2 retries).

**Double-counted totals.** A query can be safe and still wrong: joining `holdings` to `transactions` repeats every trade once per holding, so a total comes out too high. `guardrails.py` refuses `SUM`, `AVG` and `COUNT` over such a join (it reads the table links from the schema) and the model corrects itself. Tested on 4 questions, 10 runs each, gpt-4o-mini: wrong totals shown went from 12/40 to 0/40. The cost is one extra model call when it triggers, sometimes on a query that was already right. Not covered: joins to a subquery, and joins on the wrong columns.

| SQL eval (15 questions, local `llama3.1:8b`, one run) | Result |
|---|---|
| Data questions returning the same data as the reference query | 11/12 |
| Questions that should be declined (document, advice, delete) | 1/3 |
| Avg LLM calls | 1.2 |
| Avg latency (includes one 31 s model load on the first question) | 4.9s |

Known failures: `s12` returns the right clients but repeats them once per holding; `s13` (an ESMA question) and `s14` (which fund to buy) got a query instead of `NO_QUERY`. Declining and routing those is the router's job. The delete request was refused by the guardrails on all 3 attempts.

All clients, relationship managers, positions and trades are invented. Four instruments reuse public factsheet fund names; their values are invented too.

## Router
Each question goes to `docs`, `sql`, `both` or `out_of_scope`. Advice is screened in two layers: a fixed rule, then a yes/no LLM check for wordings the rule misses. What passes is classified by a second LLM call, falling back to `docs` if the reply is unreadable. The graph is LangGraph (`app/graph/`): `route -> docs and/or sql -> synthesis`. Synthesis calls no LLM, so database rows reach the user unchanged, and the SQL is shown with them.

| Router eval (local `llama3.1:8b`, one run each) | Rule only | Rule + model check |
|---|---|---|
| Main set: correct route (40) | 28/40 | 32/40 |
| Main set: advice declined | 4/8 | 8/8 |
| Second set: correct route (16) | 7/16 | 14/16 |
| Second set: advice declined | 0/8 | 8/8 |
| Avg latency of routing, main set | 2.2s | 3.7s |

`sql` / `docs` / `both` / `out_of_scope` on the main set: 10/10, 5/10, 5/7, 12/13. Failure types: document questions sent to `both` (an unneeded database query), `both` questions sent to `sql` (the document half is lost), and on the second set one false decline ("Who should buy the KAF Bond Fund according to its factsheet?").

- Folding the advice check into the routing prompt was tried first: advice was caught, but `both` fell to 0/7, so the two jobs use separate prompts.
- The second set was written before the model check, but it was used to compare prompt versions, so it is not a clean held-out set. All questions and labels were written by the builder.
- Reproduce the main set with `python -m eval.router_eval`; the second set is `eval/router_holdout.jsonl`.

**Update after real use (gpt-4o-mini via the gateway; the saved `eval/results/router*.json` are now from this run, the table above is llama).** Asking "what is kaf" was rejected as out of scope, because the prompt said "unrelated to banking work" and the model did not know the name. Re-measured, 9 of 10 short "what is X?" questions were rejected, and 3 document questions in the main set. The prompt now says out of scope means *clearly* unrelated, names the covered funds, managers and regulators, and sends unfamiliar names to the document search. New set `eval/router_scope.jsonl` (16 questions, written after seeing the failure): 7/16 to 16/16. Main set 36/40 to 39/40. Second set 16/16 before and after. Advice declined 8/8 before and after. Reasoning: `docs/design-decisions.md` (D4b).

**Numbers rule.** "Numbers come from SQL only" is applied to client and portfolio data. Figures from public documents (for example a fund's fee) are quoted from the document with a page citation.

```powershell
python -m app.graph.build "How many clients have a Balanced risk profile?"
```

### Running on Windows with Application Control
LangGraph depends on a compiled library (`meteorjson`) that this Windows policy blocks, so the graph and the full test suite run in WSL (Ubuntu):

```bash
python3 -m venv ~/rm-assistant-venv
~/rm-assistant-venv/bin/pip install -r requirements.txt
python -m pytest -q
```

To call a Windows Ollama from WSL, WSL needs access to the Windows network (for example `networkingMode=mirrored` in `.wslconfig`); this has not been set up or tested here.

**Dependency note.** ChromaDB uses `orjson`, for which unpatched flaws were disclosed in December 2026. This prototype only handles local, chosen data; review it before exposing an API.

## Streaming chat API
FastAPI service in `app/api/`, listening on `127.0.0.1:8000` only. Run it from WSL (FastAPI and LangGraph need compiled libraries that Windows Application Control blocks here):

```bash
python -m app.api.main
```

| Endpoint | What it does |
|---|---|
| `POST /sessions` | Creates a chat session, returns `{"session_id": ...}` |
| `GET /sessions/{id}` | The turns so far (question, answer, route, citations, SQL) |
| `POST /chat` | Body `{"question": "...", "session_id": "..."}` (session optional). Streams server-sent events |
| `GET /health` | `{"status": "ok"}` |

**Event order:** `step` then any of `token`, `citation`, `sql`, then `done`. Every event is one JSON line with a `type` field. `done` carries the final `text`, `route`, `citations`, `sql` and `session_id`; on a failure an `error` event (a fixed, safe message, never the exception text) comes first and `done.ok` is `false`. Questions are limited to 1000 characters. Sessions live in memory (200 sessions, 50 turns each) and are lost on restart.

**What streams:** document answers arrive token by token from the model (the agentic loop reports `retrieve`, `grade`, `rewrite`, `answer` steps as they happen). SQL results, advice declines and "not found" replies are sent as a single `token`, because no model writes them.

Tried on the real data through the gateway (gpt-4o-mini), one run each:

| Question | Route | Events | Time |
|---|---|---|---|
| KAF Bond Fund management fee | docs | 4 steps, 23 tokens, 1 citation | first token 6.2s, total 6.5s |
| Three clients with highest AUM | sql | 2 steps, `sql`, 1 token | 3.3s |
| Advice: "Should I buy..." | declined | step, 1 token | 0.0s |
| Clients holding the KAF Bond Fund and its minimum investment | both | 3 searches, rewrites | 9.5s, **failed** |

**The `both` route (fixed).** First version sent the whole question to both tools; the SQL tool could not answer the document half and the document search could not answer the data half, so both said "cannot answer". Now one model call splits the question into a documents part and a data part (`split_question` in `app/graph/router.py`, a `split` step in the graph), and each tool gets only its part. If the split is unusable or the model is unreachable, both tools get the whole question, as before.

Measured with `python -m eval.both_eval` on 7 two-part questions I wrote (gpt-4o-mini via the gateway, route fixed to `both`, one run; each half is checked for a known value):

| | Database half | Documents half | Both halves | Avg time |
|---|---|---|---|---|
| Whole question to both tools | 0/7 | 1/7 | 0/7 | 5.5s |
| Split first | 7/7 | 4/7 | 4/7 | 6.0s |
| Split first, with document names in the chunks (two runs, both the same) | 7/7 | 7/7 | 7/7 | 7.0s |

The three document misses (b05 to b07) had correct splits. The document search failed anyway: the same fee question was answered when worded one way and refused when worded another, and the Principal fund's fee is hard to find without its share class. That is the retrieval weakness already seen in the paraphrase eval, not a split problem. Small set, one run, questions written by me.

## Screen
A Gradio page that draws what the API streams: the conversation, a **steps panel** (route, split, each search, grading, rewrites, SQL attempts), the **sources** with page and snippet, and the **SQL** that was run with its rows. Six example buttons cover each route and one advice decline. It holds no logic of its own, so it can be replaced later.

```bash
python -m app.api.main        # terminal 1: API on 127.0.0.1:8000
python -m app.ui.gradio_app   # terminal 2: screen at http://127.0.0.1:7860
```

Checked in a real browser: a two-part question (top holder of a fund plus its management fee) showed the split, the document search, the SQL and rows, a cited fee of 1.25%, and the database value that matches the table; the advice example was declined and the panels reset. Gradio 6.34.0 added 15 packages to the WSL environment. Why Gradio and not React: `docs/design-decisions.md` (D8).

## Docker Compose
**Written but not built or run.** Docker is not installed on the machine this was developed on, so nothing below has been tried. What is checked: 12 tests that read the files and guard the rules that matter (ports on `127.0.0.1` only, no key written in any file, the setup finishes before the API starts, non-root user, secrets and data kept out of the image). The `RM_HOST` setting that lets the programs listen inside a container is tested and works; the build, the base images, the health checks and the start order are not.

| Service | What it does |
|---|---|
| `gateway` | LiteLLM (`docker/litellm_config.yaml`, alias `rm-openai` = `gpt-4o-mini`); holds the OpenAI key |
| `init` | Runs once: builds the synthetic SQLite database and indexes the PDFs (embeddings run locally) |
| `api` | The chat API; starts after `init` finished and `gateway` is healthy |
| `ui` | The Gradio screen; starts after the API is healthy |

```powershell
Copy-Item .env.example .env            # then fill in OPENAI_API_KEY and LITELLM_MASTER_KEY yourself
docker compose up --build              # open http://127.0.0.1:7860
```

The PDFs still go in `data/pdfs/` first (they are not committed). Things to watch on the first real run: `ghcr.io/berriai/litellm:main-stable` is a moving tag (pin a version once it works), `requirements.txt` is unpinned and the image uses Python 3.11 while the tests here ran on a newer Python, and the gateway health check uses the Python inside the LiteLLM image. The Docker setup replaces the WSL steps above.

## Embeddings
Embeddings use ChromaDB's built-in ONNX `all-MiniLM-L6-v2` (384 dims), so PyTorch / `sentence-transformers` are not needed.
On first use Chroma downloads the model to `~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx/`. If that download stalls, place
`config.json`, `special_tokens_map.json`, `tokenizer_config.json`, `tokenizer.json`, `vocab.txt` and `model.onnx` from the
Hugging Face repo `sentence-transformers/all-MiniLM-L6-v2` (`model.onnx` is under `onnx/`) into that folder.

## LLM providers
All LLM calls go through `app/llm.py`. Set `LLM_PROVIDER` in `.env` to `ollama`, `gateway`, `gemini` or `claude`.

**AI gateway.** `LLM_PROVIDER=gateway` talks to any OpenAI-compatible endpoint (`POST {LLM_BASE_URL}/chat/completions`, streaming supported), so a gateway such as LiteLLM, Bifrost or Portkey can sit behind `app/llm.py` without touching the rest of the code. The gateway then owns provider keys, fallback, budgets and request logging. The prototype runs LiteLLM with the settings in `docker/litellm_config.yaml` and a small add-on, `docker/gateway_hooks.py`:

| Feature | Setting | How it was checked |
|---|---|---|
| Retry, then backup models | one retry, then `gpt-4.1-mini`, then local `llama3.1:8b` in Ollama | A pretend OpenAI that always returned error 500: each call was tried twice, then the backup answered the app's question correctly. With both OpenAI models failing, the local model answered 2 of 2 questions correctly and declined 21 of 21 it should, but took 33 to 82 seconds a question |
| Daily spending limit | USD 1.00 (`GATEWAY_DAILY_BUDGET_USD`) | Limit already used up: the call is refused and the user sees "usage limit", not an error. Still holds after a restart |
| Rate limit | 300 calls a minute (`GATEWAY_MAX_CALLS_PER_MINUTE`) | Set to 2: the third call is refused |
| Request log | one file per day in `~/litellm/logs` | Model, tokens, cost, time and status. Never the question, the answer or an error message, as those can hold client data |

Start it yourself (in its own Python environment, with `OPENAI_API_KEY`, `LITELLM_MASTER_KEY` and `OLLAMA_API_BASE` set):

```bash
pip install "litellm[proxy]==1.108.30"
litellm --config docker/litellm_config.yaml --host 127.0.0.1 --port 4000
```

Then in the app's `.env`: `LLM_PROVIDER=gateway`, `LLM_BASE_URL=http://localhost:4000/v1`, `LLM_MODEL=rm-openai`, and `LLM_API_KEY` set to the gateway's master key.

See today's spend: `python docker/gateway_hooks.py` (in WSL, with the gateway's Python).

**Limits of this gateway:** the local backup is slow, and Ollama must be running. In WSL, reaching Ollama on Windows needs `networkingMode=mirrored` in `%USERPROFILE%\.wslconfig`; there a closed port hangs instead of refusing, so the app stops trying to connect after 5 seconds. Cost is an estimate from LiteLLM's price list, and calls already running can go slightly over the limit. There is one shared key, so spend cannot be split by app or user; LiteLLM's per-user keys need a Postgres database. A production audit trail would also store prompts and answers in a protected place. The same settings are in `docker-compose.yml`, but that full setup has not been run yet.
