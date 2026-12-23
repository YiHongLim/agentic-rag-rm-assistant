# Design decisions

Why the system is built the way it is. Each entry: the problem, the options, the evidence, what was chosen, and what it costs.
Numbers come from this repo's own evals
(`eval/results/`); every eval set was written by me, so treat the numbers as indicative, not as benchmarks.

## D1. Where does a number in an answer come from?
- **Problem:** a banking assistant that states a wrong balance or fee is worse than one that says nothing.
- **Options:** let the model write answers from query results; or print the query result as text.
- **Choice:** the model writes only the SQL. The answer text is built by code (`SqlResult.as_text()`), so the model never
  retypes a figure. Fund fees in documents are quoted with a page citation.
- **Two layers on SQL:** `sqlglot` checks the query (one SELECT, six allowed tables, row cap), and the database
  connection is read-only with a permission hook and a time limit. A gap in one is covered by the other.
- **Cost:** answers from the database are plain tables, not sentences.

## D2. Does the agentic loop earn its cost?
- **Problem:** retrieve, grade, rewrite and retry is more complex and slower than plain hybrid search.
- **Evidence (30 questions, one run each):** with llama3.1 8b the loop did **not** beat hybrid-only
  (evidence hit .74 vs .78). With gpt-4o-mini it led (evidence .83 vs .78, key fact 10/12 vs 9/12, cited 91% vs 83%)
  at about 2.5x the time. The gaps are one or two questions.
- **Choice:** keep the loop, capped at 2 retries, and say plainly that the gain is small and model-dependent.
- **Lesson:** hybrid search (keywords plus vectors) gave the biggest single jump; the loop adds a little on top.
- **Update, after the reranker:** search without the loop now matches it on key facts (12/12, and 12/12 against 11/12 on
  reworded questions) in less time (3.2s against 5.7s). The loop stays as a safety net that ends in "not found", and the
  agent earns its cost on questions that need several sources.

## D3. Advice detection: one prompt or two?
- **Problem:** the assistant must decline personal investment advice, including when it is worded unusually.
- **Tried:** advice as a fourth routing label. It cut `both` routing from 5/7 to 0/7, because the model pushed
  everything to one label. A yes/no advice prompt made llama *refuse* instead of classify.
- **Choice:** a fixed rule first (cannot be talked round), then a separate classifier prompt ("reply JSON only").
  Advice declined 4/8 with the rule alone, 8/8 with the model check; routing cost rose from 2.2s to 3.7s.
- **Limits:** I tuned prompts against my own question sets, so the second set is not truly held out, and one
  factual question was wrongly declined.

## D4. The `both` route
- **Problem:** a real run showed a question needing data and a document returned two refusals, because each tool got
  the whole question.
- **Options:** split the question first; or run each tool on the whole question and let the model merge.
- **Choice:** one model call splits it into a documents part and a data part, each tool gets only its part, and a
  broken split falls back to the whole question.
- **Evidence (7 questions):** both halves answered 0/7 before, 4/7 after (database half 0/7 to 7/7).
- **What it exposed:** the three remaining misses are document retrieval (D6), not the split.
- **Update:** putting the document name in every chunk fixed those three (7/7, in two runs).

## D4b. When is "out of scope" the right answer?
- **Problem (found by using it):** asking "what is kaf" got "That is outside what I can help with". The routing prompt
  said "out_of_scope: unrelated to banking work", and a model that has never heard of KAF reads an unknown name as unrelated.
  Re-measured with gpt-4o-mini: 9 of 10 short "what is X?" questions were rejected, and so were 3 document questions in the
  original set that my earlier llama runs had not flagged. The eval had no case with an unfamiliar name on its own, so
  nothing caught it.
- **Reasoning:** the two mistakes do not cost the same. A wrong rejection is a dead end for a real question. A junk
  question sent to the document search costs a few seconds and ends in "I could not find this". So the default should
  lean towards docs, and out of scope should mean *clearly* not about finance.
- **Choice:** the prompt now says what counts as clearly unrelated (weather, jokes, code, sport, cooking, trivia), names
  the funds, managers and regulators the system covers, and says never to reject a question only because a name is
  unfamiliar. A test fails if a fund in the database is missing from the prompt, so the prompt cannot silently drift.
- **Evidence:** new 16-question set (10 should reach docs, 6 should be rejected) 7/16 to 16/16. Original 40 questions
  36/40 to 39/40. Second set 16/16 before and after. Advice declined 8/8 before and after.
- **Limits:** the new set was written after seeing the failure, so it measures the fix, not luck. The fund list in the
  prompt is hand-maintained (the test guards the database side only). The remaining miss (r24) is a `both` question
  sent to `sql`.

## D5. One graph, two ways to run it
- **Problem:** streaming needs events as work happens; a second streaming code path would drift from the real one.
- **Choice:** the LangGraph nodes send events through the stream writer, and the API reads them. Calling
  `invoke()` ignores them, so tests and evals use the same graph.
- **What streams token by token:** document answers only. SQL tables and declines are written by code, so they arrive whole.
- **Safety:** errors reach the client as fixed messages (never exception text); questions are capped at 1000
  characters; the API listens on localhost only; sessions are bounded and kept in memory.

## D6. Why document search still misses some questions
Found by tracing where the right chunk ranks. Three separate causes, each with a different fix:
1. **Mixed-topic chunks** (g13p, g15p, g18p): the answer sentence sits at the end of a chunk about something else.
2. **Right chunk ranked 6 to 10** (g22p, g21p): other pages of the same report outrank it.
3. **Jumbled factsheet layout** (b05, b06): labels and values end up far apart in the extracted text.
- **What was done:** the search now returns 30 passages and a reranker keeps the best 10. The right passage is found for
  21 of 23 reworded questions, up from 16 without the reranker. Smaller chunks were tried and not kept.
- **Still open:** g13p and g15p are missed, and jumbled factsheet text still causes some "not found" replies.

## D7. Model gateway
- **Problem:** one place to switch models, hold the key and log calls.
- **Options:** LiteLLM proxy or Bifrost. Bifrost needed Node/Docker/Go that this machine lacks and had critical
  advisories; LiteLLM had two supply-chain compromises in 2026.
- **Choice:** LiteLLM, one inspected version pinned for the local setup, bound to localhost, master key required, no secrets in files.
  The app talks to any OpenAI-compatible endpoint, so the gateway is replaceable.

## D8. Screen: Gradio, not React with shadcn
- **Options:** Gradio (Python only); React + Vite + shadcn (better looking, needs a Node build, a second language
  and a second test setup); a static page.
- **Choice:** Gradio. UI polish is first on the cut list, and the screen only draws the API's events (steps,
  tokens, citations, SQL), so a React screen could replace it later without touching the backend.
- **What the screen is for:** making the reasoning visible: route, split, searches, grading, rewrites and the SQL
  actually run, next to the answer.
