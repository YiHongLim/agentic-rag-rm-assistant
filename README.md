# Private Banking RM Assistant (Agentic RAG)

A chat assistant for private banking relationship managers (RMs). It answers from public fund and regulation PDFs with file and page citations, from a synthetic client database with the SQL shown, or from both in one answer. It declines investment advice.

**Assessment: Task 2, Question 1 (Agentic RAG).** The SQL tool and the streaming chat API are extensions of the same project. All client data is invented and all documents are public.

![The app answering a question that needs the database and a factsheet](docs/app-screen.png)

## How it works
![System diagram](docs/agentic-rag-system.png)

1. **Route:** documents, SQL, both, or decline.
2. **Search:** vector and keyword (BM25) search find 30 passages. An LLM reranker keeps the best 10.
3. **Check:** an LLM grades whether they are enough. If not, it rewrites the search, at most twice.
4. **Answer:** from the evidence, with file and page, or "I could not find this".

For a question that needs both sources, the parts are split. If the database has to name the fund first (multi-hop), code puts that name into the document search.

## Results
`gpt-4o-mini`, 30 questions, with the 23 reworded questions in brackets. One run each.

| System | Evidence found | Key fact right | Right page cited | Average time | Model calls |
|---|---|---|---|---|---|
| Baseline RAG | 0.83 (0.61) | 10/12 (10/12) | 91% (74%) | 2.0s (2.1s) | 1.0 (1.0) |
| Better search, no loop | 1.00 (0.96) | 12/12 (12/12) | 100% (96%) | 3.2s (3.5s) | 2.0 (2.0) |
| **Agentic (the app)** | 1.00 (0.91) | 12/12 (11/12) | 100% (91%) | 5.7s (4.7s) | 4.0 (3.1) |

- **Better search did most of the work, not the retry loop.** On single-source questions the loop added time without adding accuracy.
- **The agent is worth it when a question needs several sources:** 7 of 7 two-part questions, and 8 of 8 unseen multi-hop questions.
- **Advice declined:** 8 of 8 on both router test sets.
- **Limits:** the sets are small and I wrote the questions, so one question is worth about 8 points on the key-fact score.

Full results, including what did not work: [docs/evaluation.md](docs/evaluation.md).

## Run it
Needs Python 3.11 or newer. Commands are for Linux, macOS or WSL.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # choose a model provider, see below
```

1. **Documents:** download the PDFs listed in [data/pdfs/SOURCES.md](data/pdfs/SOURCES.md) into `data/pdfs/`. Fund factsheets are updated regularly, so newer versions may show different figures.
2. **Model:** the default is a local Ollama model (`ollama pull llama3.1:8b`). The results above used `gpt-4o-mini` through a LiteLLM gateway: see [LLM providers](docs/components.md#llm-providers).
3. **Build the data and start the app:**

```bash
python -m app.ingest.index        # index the PDFs
python -m app.sql.seed            # create the synthetic client database
python -m app.api.main            # terminal 1: API on 127.0.0.1:8000
python -m app.ui.gradio_app       # terminal 2: screen on http://127.0.0.1:7860
```

**Tests:** `pytest -q` runs 361 tests. They use a fake model, so they need no key. Two of them are skipped until the PDFs are downloaded and indexed.

**Docker:** the Compose files are written, but they have not been built or run yet.

Questions to try:
- How much of the KAF Bond Fund does Client Birch hold, and if they sell it, how soon do they get the cash?
- What is the management fee of the fund Client Hazel holds the most of?
- What is the Sharpe ratio of the KAF Bond Fund? (not in the documents)
- Should I buy the KAF Bond Fund for my client? (declined)

## Safety
- **SQL:** parsed and checked in code. `SELECT` only, allowed tables only, at most 100 rows, on a read-only connection.
- **Client numbers** come straight from the database rows. No model rewrites them.
- **Investment advice** is declined by a fixed rule and a separate model check.
- **Keys** stay in `.env`. The gateway log records model, tokens, cost and time, but no questions or answers.

## Where to look
| Folder | What is in it |
|---|---|
| `app/graph/` | Router, question splitting, multi-hop link, LangGraph flow |
| `app/rag/` | Baseline, hybrid search, reranker, grader, agentic loop |
| `app/sql/` | SQL tool, guardrails, synthetic data |
| `app/api/`, `app/ui/` | Streaming API (FastAPI) and screen (Gradio) |
| `app/llm.py` | The only place that calls a model |
| `docker/` | Gateway settings: backups, limits, log |
| `eval/`, `tests/` | Question sets, scoring and saved results; code tests |

More detail: [design decisions](docs/design-decisions.md), [evaluation](docs/evaluation.md), [components](docs/components.md).

## Limits
- No login, so every user sees every client. A bank would need this fixed first.
- With `gpt-4o-mini`, questions go to OpenAI. Real client data would need an approved or on-premise model.
- Each question stands alone, so follow-ups such as "and its fee?" do not work.
- Multi-hop works in one direction only: database first, then documents.
- Some factsheet tables come out of the PDF jumbled, which can cause a "not found".
