# CLAUDE.md - Private Banking RM Assistant

## Goal
Assessment submission for **Question 1 (Agentic RAG)**, extended with a SQL tool (Q3 idea) and a streaming chat API with sessions (Q2 idea). State this explicitly in README and presentation to respect "choose ONE". Q1 is the primary question.

## What it is
Chat assistant for private banking relationship managers. It routes each question to: docs, sql, both, or out_of_scope. Answers are cited (file, page, snippet) and show the SQL used.

## Hard rules
- Synthetic data only. Never use anything from a real Avaloq or client environment.
- Numbers in answers come from SQL results only. Never from the LLM's memory or document text.
- No personalized investment advice. Decline politely and explain.
- SQL: SELECT-only, table allowlist, row limit, read-only SQLite connection (mode=ro), parse with sqlglot, self-correct on error (max 2 retries).
- Agentic RAG retry loop capped at 2.
- All LLM calls go through app/llm.py (providers: Claude, Gemini, Ollama). Never import a provider SDK elsewhere.
- Secrets in .env only, never committed. Do not name the variable ANTHROPIC_API_KEY (conflicts with Claude Code login); use LLM_API_KEY.
- Never cut: eval table, SQL guardrails. Cut order if behind: reranker, then Docker, then UI polish.

## Stack
Python 3.11, LangGraph, FastAPI (SSE), Gradio, SQLite, ChromaDB or FAISS, rank_bm25, sqlglot, pytest, Docker Compose.

## Layout
app/llm.py | app/ingest/ | app/rag/ (baseline.py, agentic.py, retrievers.py, grader.py) | app/sql/ (schema.py, guardrails.py, tool.py, seed.py) | app/graph/ (state.py, router.py, synthesis.py, build.py) | app/api/ (main.py, sessions.py) | app/ui/gradio_app.py | eval/ | tests/ | docker-compose.yml

## SSE event order
step -> (token | citation | sql)* -> done. Each event is JSON with a "type" field.

## Workflow
- One day's task per session. Write tests first, run them, fix until green.
- Commit daily. Tag each finished layer: v0-baseline, v1-agentic, v2-sql, v3-router, v4-api-ui, v5-final.
- Run `pytest -q` before every commit.
