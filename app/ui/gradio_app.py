"""Gradio screen for the RM Assistant. It only draws what the streaming API sends.

    1. Start the API:   python -m app.api.main
    2. Start the UI:    python -m app.ui.gradio_app        then open http://127.0.0.1:7860

The display logic (parse_sse, apply_event, ...) is plain Python with no Gradio import, so it is tested alone.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator

API_URL = os.environ.get("RM_API_URL", "http://127.0.0.1:8000")


def listen_host() -> str:
    """This machine only, unless RM_HOST says otherwise (the Docker image sets 0.0.0.0, and
    docker-compose.yml then publishes the port to 127.0.0.1 only)."""
    return os.environ.get("RM_HOST", "").strip() or "127.0.0.1"

# One example per route, and one the assistant must decline.
EXAMPLES = [
    "What is the annual management fee of the KAF Bond Fund?",
    "Which three clients have the highest AUM?",
    "Which client holds the most of the Amova Singapore Dividend Equity Fund, and what is the fund's management fee?",
    "What does ESMA say about reviewing a client's risk profile?",
    "Should I buy the KAF Bond Fund for my client?",
    "What is the weather in Zurich today?",
]


def parse_sse(lines: Iterable[str]) -> Iterator[dict]:
    """Turn server-sent-event lines ("data: {json}") into dicts. Anything that is not valid JSON is skipped."""
    for line in lines:
        if not line.startswith("data: "):
            continue
        try:
            event = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def new_state() -> dict:
    return {"steps": [], "answer": "", "citations": [], "sql": None, "route": None, "session_id": None,
            "done": False, "ok": None}


def describe_step(step: dict) -> str:
    """One plain-words line for a step event."""
    name = step.get("step", "")
    if name == "route":
        return f"Route: {step.get('route')} ({step.get('reason', '')})"
    if name == "split":
        docs_question = str(step.get("docs_question")).replace("<RESULT>", "(the database answer)")
        return f"Split the question. Documents: {docs_question} | Database: {step.get('sql_question')}"
    if name == "link":
        found, missing = ", ".join(step.get("values", [])), ", ".join(step.get("missing", []))
        text = f"Used the database answer to search the documents for: {found}" if found else "Nothing to search the documents for"
        return text + (f" (no document covers {missing})" if missing else "")
    if name == "retrieve":
        return f"Searched the documents (try {step.get('attempt', 0) + 1}): {step.get('query')}"
    if name == "rerank":
        return f"Sorted {step.get('candidates')} passages and kept the best {len(step.get('order', []))}"
    if name == "grade":
        return "Checked the sources: " + ("enough to answer" if step.get("sufficient") else "not enough")
    if name == "rewrite":
        return f"Rewrote the search query: {step.get('query')}"
    if name == "rewrite_repeated":
        return "The rewrite repeated an earlier query, so stopped retrying"
    if name == "answer":
        return "Declined to answer from weak sources" if step.get("refused") else "Writing the answer from the sources"
    if name == "sql":
        n = step.get("attempts", 1)
        return f"Ran a database query ({n} attempt{'s' if n != 1 else ''})"
    return name


def apply_event(state: dict, event: dict) -> dict:
    """Fold one event into the display state (changes it in place and returns it)."""
    kind = event.get("type")
    if kind == "step":
        state["steps"].append(describe_step(event))
    elif kind == "token":
        state["answer"] += event.get("text", "")
    elif kind == "citation":
        state["citations"].append({k: event.get(k) for k in ("file", "page", "snippet")})
    elif kind == "sql":
        state["sql"] = {"sql": event.get("sql"), "columns": event.get("columns", []), "rows": event.get("rows", [])}
    elif kind == "error":
        state["answer"] = event.get("message", "Something went wrong.")
    elif kind == "done":
        state["done"], state["ok"] = True, event.get("ok")
        state["session_id"], state["route"] = event.get("session_id"), event.get("route")
        if event.get("ok") and event.get("text"):
            state["answer"] = event["text"]  # the final text, e.g. database and document parts together
    return state


def format_sources(citations: list[dict]) -> str:
    if not citations:
        return ""
    return "\n\n".join(f"**[{i}] {c['file']}, page {c['page']}**  \n> {c['snippet']}" for i, c in enumerate(citations, 1))


def format_steps(steps: list[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) or "_Steps appear here while the assistant works._"


def stream_chat(question: str, session_id: str | None, api_url: str = API_URL) -> Iterator[dict]:
    """Send a question to the API and yield the display state after every event."""
    import httpx

    state = new_state()
    state["session_id"] = session_id
    body = {"question": question, **({"session_id": session_id} if session_id else {})}
    try:
        with httpx.stream("POST", f"{api_url}/chat", json=body, timeout=httpx.Timeout(180, connect=5)) as response:
            if response.status_code == 404 and session_id:  # the API restarted and forgot the session: start over
                yield from stream_chat(question, None, api_url)
                return
            if response.status_code != 200:
                state["answer"] = f"The API refused the question (HTTP {response.status_code})."
                state["done"] = True
                yield state
                return
            for event in parse_sse(response.iter_lines()):
                yield apply_event(state, event)
    except httpx.HTTPError:
        state["answer"] = f"Could not reach the API at {api_url}. Start it with: python -m app.api.main"
        state["done"] = True
        yield state


def build_ui():
    import gradio as gr

    def respond(question, history, session_id):
        question = (question or "").strip()
        if not question:
            yield history, gr.skip(), gr.skip(), gr.skip(), gr.skip(), session_id, ""
            return
        history = history + [{"role": "user", "content": question}, {"role": "assistant", "content": "…"}]
        for state in stream_chat(question, session_id):
            history[-1]["content"] = state["answer"] or "…"
            sql = state["sql"]
            rows = {"headers": sql["columns"], "data": sql["rows"]} if sql else {"headers": [], "data": []}
            yield (history, format_steps(state["steps"]), format_sources(state["citations"]),
                   sql["sql"] if sql else "", rows, state["session_id"], "")

    with gr.Blocks(title="RM Assistant") as demo:
        gr.Markdown(
            "# Private Banking RM Assistant\n"
            "Answers from documents (with page citations) and from a **synthetic** client database. "
            "It does not give personal investment advice."
        )
        session = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=430, label="Conversation")
                box = gr.Textbox(placeholder="Ask about a fund, a rule, or a client...", show_label=False, max_lines=3)
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    clear = gr.Button("New chat")
                gr.Markdown("**Try one:**")
                example_buttons = [gr.Button(q, size="sm") for q in EXAMPLES]
            with gr.Column(scale=2):
                with gr.Accordion("How it worked (steps)", open=True):
                    steps = gr.Markdown(format_steps([]))
                with gr.Accordion("Sources", open=True):
                    sources = gr.Markdown()
                with gr.Accordion("Database query", open=True):
                    sql_code = gr.Code(language="sql", interactive=False, label="SQL")
                    rows = gr.Dataframe(interactive=False, label="Rows")

        outputs = [chat, steps, sources, sql_code, rows, session, box]
        box.submit(respond, [box, chat, session], outputs)
        send.click(respond, [box, chat, session], outputs)
        clear.click(lambda: ([], format_steps([]), "", "", {"headers": [], "data": []}, None, ""), None, outputs)
        for button, question in zip(example_buttons, EXAMPLES):
            button.click(lambda q=question: q, None, box).then(respond, [box, chat, session], outputs)
    return demo


if __name__ == "__main__":
    build_ui().queue().launch(server_name=listen_host(), server_port=7860)
