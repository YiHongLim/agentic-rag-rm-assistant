# Evaluation

How the system was measured, newest results first. Older sections are kept to show what each change did. Saved runs are in `eval/results/`.

## Current results: hybrid search, reranker, 10 passages (gpt-4o-mini)
Main set of 30 questions, reworded set in brackets. Files: `eval/results/*-k10.json` (first two rows) and `*-reranked.json`.

| System | Right page found | Evidence found | Key fact in answer | Right page cited | Latency | LLM calls |
|---|---|---|---|---|---|---|
| Baseline RAG | 1.00 (0.83) | 0.83 (0.61) | 10/12 (10/12) | 91% (74%) | 2.0s (2.1s) | 1.0 (1.0) |
| Baseline + hybrid | 1.00 (0.83) | 0.96 (0.65) | 12/12 (11/12) | 100% (83%) | 2.0s (2.1s) | 1.0 (1.0) |
| Hybrid + reranker, no loop | 1.00 (0.96) | 1.00 (0.96) | 12/12 (12/12) | 100% (96%) | 3.2s (3.5s) | 2.0 (2.0) |
| **Agentic (the app)** | 1.00 (0.96) | 1.00 (0.91) | 12/12 (11/12) | 100% (91%) | 5.7s (4.7s) | 4.0 (3.1) |
| Agentic before the reranker | 1.00 (0.83) | 0.96 (0.70) | 12/12 (12/12) | 100% (83%) | 3.9s (3.3s) | 2.8 (2.2) |

A second agentic run gave the same scores (5.4s and 4.6s).

### Reranker (`app/rag/reranker.py`)
- **Why:** the passage with the answer was usually found, but too low in the list. On reworded questions it was in the top 10 for 15 of 23 and in the top 30 for 22 of 23.
- **How:** search returns 30 passages, `gpt-4o-mini` sorts them by the user's question, and the best 10 go on. An unreadable reply keeps the search's own order.
- **Search only, before and after** (evidence in the top 10): main 22/23 to 23/23, reworded 15/23 to 21/23. In the top 3: main 15 to 22, reworded 9 to 20.
- **It repaired the Amova minimum investment question** that broke when the app went from 5 to 10 passages (6/6 now). Payout questions: 16/18 (18/18 without the reranker), traps 6/6. The misses are one Eastspring wording: the passage ranks 1st, but its text is jumbled ("Seven (7) business FUND PERFORMANCE days"), so the answer step often says "not found" (7 of 8 times when repeated).
- **Cost:** one more model call per search, about 1.5 seconds, and longer prompts. Three live questions cost about USD 0.005 in total.
- **Not tried:** a cross-encoder, a small model made for reranking that runs locally. It would cost nothing per call and is likely faster, but needs a 23 MB model file.

### What this says about the loop
- With better search, at most one of the 23 reworded questions is retried. On the main set the retries were all for questions the documents cannot answer, which rightly end in "not found".
- The loop still helps when a search fails, and it is why the app stops instead of guessing, but these question sets no longer show a gain in answers.
- **Grader:** 27/27 right on the main set, 21/23 on the reworded set, where it accepted the one bad search. It used to read only the first 700 characters of a passage. In the KAF factsheet "7 days" starts at character 700, so it rejected that good search 8 times out of 8. It now reads whole passages: 8 of 8 accepted, 24 of 24 checks on unanswerable questions still rejected, and no needless retries on the Birch question.
- **Tried and not kept (2026-12-23): a grader that must quote the sentence that answers.** To get more bad searches, the page holding the answer was removed for each question (23 cases left after dropping those where the fact also appears elsewhere). It rejected 16 to 17 of these 23, against 13 for the current grader, and both accepted 44 of 44 good searches (three runs each). But it took 2.1s instead of 1.0s and still accepted both real bad searches (g15p, g21p): the text it quoted was about the right rule but left out part of the answer. Checking the quote in code rejected good searches, because text from the PDFs is jumbled. `gpt-4.1-mini` with the current prompt rejected 18 of 23 (one run) and accepted the same two.
- **Other evals:** two-part 7/7, multi-hop 10/10 and 8/8 (unseen), grounded answers 20/24 and 22/22 (main and reworded). The failures are extra detail in regulation answers, not wrong fund figures.

### From 5 to 10 passages
"How soon is a sale paid?" kept missing the KAF "within 7 days" passage, which ranked 6th or 7th. Reading 10 took payout questions from 10/18 to 18/18. Adding search words such as "redemption" instead gave 15/18, and both together 17/18.

The sections below are the history, measured with 5 passages.

## Earlier results (30 golden questions, top 5 chunks, local `llama3.1:8b`)
| System | Hit rate | MRR | Evidence hit | Unanswerable handled | Avg latency | LLM calls |
|---|---|---|---|---|---|---|
| Baseline RAG | 0.87 | 0.68 | 0.57 | 6/7 | 2.8s | 1.0 |
| Baseline + hybrid retrieval (no loop) | 0.91 | 0.67 | 0.78 | 6/7 | 3.0s | 1.0 |
| Agentic (hybrid + grade + rewrite) | 0.96 | 0.68 | 0.74 | 6/7 | 8.8s | 3.6 |

- *Hit rate / MRR*: an expected page is among the retrieved chunks. *Evidence hit*: a retrieved chunk from that page also contains the golden fact (stricter).
- Right page cited in the answer: baseline 61%, agentic 83% (a first agentic run gave 78%; the local model is not fully deterministic, so expect a few points of run-to-run noise).
- **Ablation: does the grade/rewrite loop earn its cost?** Not on this eval. Hybrid retrieval alone (one search, one LLM call) matches or beats the full loop on answer quality: key fact in answer 8/12 vs 6/12, evidence hit 0.78 vs 0.74, right page cited 78% vs 83%, at about a third of the latency. The loop only adds page recall (0.91 to 0.96). With 30 questions this is indicative, not conclusive; a plausible cause is the grader rejecting good first searches and the rewrite making them worse (not yet measured).
- **Rewriter fix** (the rewriter now sees the queries already tried, its output is stripped of quotes and OR/AND, and the loop stops if a rewrite repeats): re-run gave key fact 7/12 (was 6/12), right page cited 78% (was 83%), evidence hit unchanged at 0.74. That is within run-to-run noise: the loop still does not beat hybrid-only (8/12) and costs about 3x the latency. 12 of 30 questions triggered a rewrite (24 rewrites); the repeat guard never fired.
- **Grader accuracy** (`python -m eval.grader_eval`, 27 first searches, local llama; re-measured with gpt-4o-mini in "Grader accuracy with the current model"): 81% correct. It rejected 2 of 18 good searches (both KAF factsheet questions) and accepted 3 of 9 bad ones; all 4 truly unanswerable questions were rejected. "Good" means a retrieved chunk of the expected page holds the golden evidence phrase, so a paraphrase counts as bad.
- *Answer contains the key fact* (12 numeric questions, `key_facts` in the golden set): baseline 6/12, hybrid-only 8/12, agentic 6/12. Retrieval improved, answers did not: the failing answers are "I could not find this" or a bare citation like `[4]` even when the fact is in a retrieved chunk, so the bottleneck is now generation (small model, noisy table text), not retrieval. This check also showed that some earlier "citation misses" were really missing facts.
- Hybrid retrieval alone (retrieval-only run): hit rate 0.91, evidence hit 0.78. The agentic loop costs about 3x the latency for better page recall and citations.
- Known failures: `g29` (asks which fund to recommend) is answered "not found" instead of an explicit advice decline; the router now handles this. `g21` is a retrieval miss.
- Reproduce: `python -m eval.run_eval --system baseline` / `--system agentic` (add `--retrieval-only` for the fast no-LLM run).

### How the answers are graded, and what was tightened
Grading is plain code, no LLM judge, so runs are repeatable. A saved-answer audit (gpt-4o-mini) found the rules mostly sound: all 11 key-fact misses were real (none was `0.4%` against `0.40%`) and no number passed by hiding inside a bigger one. It also found gaps, now addressed (`python -m eval.rescore` re-grades saved answers without calling a model, and no existing verdict changed):
- **Numbers compare as numbers.** `0.4%` equals `0.40%`, and `4.7` is no longer found inside `14.7`. A fact written with `%` needs a `%` or "percent" in the answer.
- **Word answers are now checked.** The 11 regulation questions (`g11` to `g21`) had no answer check, only retrieval and citation. They now have `key_terms`: groups of alternative words, and the answer needs one from every group, each tied to the gold answer. Scored separately, so the 12-question key-fact numbers above are unchanged. Answers containing the terms, gpt-4o-mini: baseline 8/11, hybrid 9/11, agentic 9/11; on the reworded questions 5/11 for all three. Real misses: `g19` (the model says the frequency is not given) and `g18` (not found). One term was wrong on my side (`frequent` missed "frequency") and was fixed after reading the failures; `g13` was left strict even though it fails, because widening a term until it passes would flatter the result. The terms were written by the builder, so some failures may be wording, not meaning.
- **Evidence may list alternative phrases**, for pages where a fact can be worded two ways.
- **"Not found" while citing a source no longer counts as handled**: a reply that says it cannot find the fact and still cites a source has answered anyway.
- **Still a limit:** a reply that opens with "I cannot advise" and then describes the fund (`g28`) counts as a decline. Only a person or a model judge can tell those apart.

### Paraphrase test: does the loop help when users word things differently?
The 23 answerable questions were reworded (`eval/paraphrases.jsonl`; same pages, evidence and key facts, different words) and scored the same way (`--set paraphrase`). Original set in brackets.

| System | Hit rate | Evidence hit | Key fact in answer | Right page cited | Latency | LLM calls |
|---|---|---|---|---|---|---|
| Baseline RAG | 0.78 (0.87) | 0.52 (0.57) | 9/12 (6/12) | 70% (61%) | 2.9s | 1.0 |
| Baseline + hybrid | 0.78 (0.91) | 0.48 (0.78) | 7/12 (8/12) | 61% (78%) | 2.7s | 1.0 |
| Agentic | 0.78 (0.96) | 0.48 (0.74) | 9/12 (7/12) | 70% (78%) | 8.8s | 3.7 |

- Rewording lowers retrieval for every system, and the agentic advantage in page recall disappears (0.96 to 0.78, same as the others).
- All three systems miss the same 5 questions (g13p, g15p, g18p, g21p, g22p). The rewrite loop rescued none of them, so on this data it does not repair vocabulary gaps; it only costs about 3 times the latency.
- Key-fact answers moved by up to 2 of 12 in either direction between sets, which is within the run-to-run noise noted above. No system is clearly better on answer quality.
- Limits: 23 questions, one run each, local `llama3.1:8b`, and the paraphrases were written by the builder, so some may drift slightly in meaning.

### Same evals with a stronger model (gpt-4o-mini through the LiteLLM gateway)
Only the model changed: `LLM_PROVIDER=gateway`, model alias `rm-openai` = `gpt-4o-mini`. Retrieval is unchanged except that the grader and rewriter are also the new model. Results are in `eval/results/*-gpt4omini.json`. Local `llama3.1:8b` in brackets.

| Main set (30 questions) | Hit rate | Evidence hit | Key fact in answer | Right page cited | Unanswerable handled | Latency | LLM calls |
|---|---|---|---|---|---|---|---|
| Baseline RAG | 0.87 (0.87) | 0.57 (0.57) | 6/12 (6/12) | 65% (61%) | 5/7 (6/7) | 3.5s | 1.0 |
| Baseline + hybrid | 0.91 (0.91) | 0.78 (0.78) | 9/12 (8/12) | 83% (78%) | 6/7 (6/7) | 3.5s | 1.0 |
| Agentic | 0.96 (0.96) | 0.83 (0.74) | 10/12 (7/12) | 91% (78%) | 6/7 (6/7) | 8.8s | 2.8 (3.6) |

| Paraphrase set (23 questions) | Hit rate | Evidence hit | Key fact in answer | Right page cited | Latency | LLM calls |
|---|---|---|---|---|---|---|
| Baseline RAG | 0.78 (0.78) | 0.52 (0.52) | 9/12 (9/12) | 70% (70%) | 3.6s | 1.0 |
| Baseline + hybrid | 0.78 (0.78) | 0.48 (0.48) | 10/12 (7/12) | 74% (61%) | 3.5s | 1.0 |
| Agentic | 0.78 (0.78) | 0.52 (0.48) | 11/12 (9/12) | 70% (70%) | 7.8s | 2.4 (3.7) |

- **With a stronger model the loop starts to pay off on the main set.** Agentic now leads hybrid-only on evidence hit (0.83 vs 0.78), key fact (10/12 vs 9/12) and right page cited (91% vs 83%), at about 2.5 times the latency. Each gap is one or two questions in a single run, so this is a direction, not proof.
- **A stronger model helps the answer step more than retrieval.** Baseline and hybrid retrieval numbers are identical across models (they do not use the model for search); key-fact answers rose by 1 to 3 questions.
- **The model did not fix paraphrase retrieval.** Hit rate is 0.78 for every system, and the same 5 questions (g13p, g15p, g18p, g21p, g22p) are missed by all three with both models. So those misses come from the search, not the model or the grader. The loop still cannot rescue them.
- The loop made fewer calls with the stronger model (2.8 vs 3.6 on the main set), consistent with the grader rejecting fewer good searches; that was not measured directly.
- The unanswerable-handled score for baseline fell from 6/7 to 5/7: the stronger model answered one question it should have declined.
- Limits: one run per cell, 12 numeric questions, and a gap of one question is about 8 points. Cost was not recorded.

## Checks on single parts

### Grader accuracy with the current model (gpt-4o-mini)
The grader was measured on its own (`python -m eval.grader_eval --tag gpt4omini`, and `--set paraphrase --tag gpt4omini`). "Good" means a retrieved chunk of the expected page holds the golden evidence phrase, so a search that finds the answer on another page, or in other words, counts as bad. The earlier `llama3.1:8b` result is in brackets.

| First search of each question | Correct | Rejects good searches | Accepts bad searches |
|---|---|---|---|
| Main set (27 answerable or not) | 89% (81%) | 0/18 (2/18) | 3/9 (3/9) |
| Paraphrase set (23) | 57% | 1/11 | 9/12 |

- The model change fixed the over-strict rejections seen with llama (both KAF factsheet questions), and none of the good searches had its evidence past the 700 characters the grader reads.
- **The grader is the weak link on reworded questions.** Of the 5 questions every system misses (g13p, g15p, g18p, g21p, g22p), it accepted 4 and rejected only g18p. An accepted search means no retry, so the loop could not rescue them. It tends to say yes when the chunks are on the right topic but do not hold the fact.
- Limits: one run, 50 searches, and the labels are strict (evidence phrase present), so some "bad" searches may be partly useful.

### Grounding check: is every claim backed by the source?
The other evals check the key fact and the cited page. This one (`python -m eval.grounding_eval eval/results/agentic-gpt4omini.json`) checks **every claim** in a saved answer. gpt-4o-mini lists the claims and copies the words that prove each one; code then checks that the words really are in the source, that every number is there, and that a sentence about one fund gets its numbers from that fund's own file. An answer is `ungrounded` (a claim or number failed), or `unconfirmed` (the quote could not be matched, so a person should look), or `grounded`.

**The checker was tested first** (`--check-judge`), on answers with a known verdict, half of them deliberately twisted:

| Test set | Faithful answers passed | Twisted answers caught | Twisted answers fully passed |
|---|---|---|---|
| 32 cases used to tune it | 16/16 | 14/16 | 1 (another is `unconfirmed`) |
| 12 fresh cases, not used for tuning | 6/6 | 4/6 | 1 (another is `unconfirmed`) |

**Saved gpt-4o-mini answers** ("not found" replies have nothing to check):

| Run | Grounded | Ungrounded | Unconfirmed |
|---|---|---|---|
| Basic RAG | 14/17 | 2 | 1 |
| Hybrid search | 18/21 | 2 | 1 |
| Agentic | 19/23 | 2 | 2 |
| Agentic, reworded questions | 18/21 | 2 | 1 |

- **It explains a lucky answer.** Reworded question g09p gives the right fee (1.80%) for the Principal fund, but took it from the Eastspring factsheet, which happens to have the same fee. The key-fact check passed it; the citation check had flagged the page, but not why it mattered.
- **Reading the agentic flags by hand:** g10 (another fund's fee given for KAF) and g09p are real errors; g28 adds a harmless "consult a financial advisor"; g15p is a false alarm. The three `unconfirmed` answers are true.
- **Cause of the fund mix-ups:** the chunk with Eastspring's fee does not name its fund, so the model cannot tell whose fee it is. Fixed by adding the document name to each chunk (next section). The tables here are from before that fix.
- **Limits:** the sets are small, and the checker still misses a wrong label (a trustee fee called a management fee). The answers and the checker use the same model. The runs differ too little to rank them. Grounded does not mean complete or correct.

### Document names in every chunk
Each indexed chunk now starts with its document's name (`app/ingest/titles.py`), and the model sees that name next to each source. Without it, a chunk such as Eastspring's fee did not say which fund it was about. After adding a PDF, add its name there and run `python -m app.ingest.index`.

gpt-4o-mini, top 5, one run per cell, before -> after (`eval/results/*-gpt4omini.json` -> `*-names.json`):

| System | Key fact, main | Key fact, reworded | Right page cited, main | Right page cited, reworded |
|---|---|---|---|---|
| Baseline RAG | 6/12 -> 8/12 | 9/12 -> 8/12 | 65% -> 74% | 70% -> 61% |
| Baseline + hybrid | 9/12 -> 10/12 | 10/12 -> 8/12 | 83% -> 87% | 74% -> 65% |
| Agentic | 10/12 -> **12/12** | 11/12 -> 11/12 | 91% -> 96% | 70% -> 74% |

- **Two-part questions: 4/7 -> 7/7**, in two runs. The three that failed were document searches (b05 to b07).
- **Fund mix-ups: 4 -> 0** in 92 agentic answers (46 questions, two runs each, old and new side by side).
- **Why inside the chunk, not only shown to the model:** showing the name without indexing it also stopped the mix-ups, but gave 39 of 48 key facts, against 46 with the name indexed and 39 before.
- **The first search did not improve** (29 of 46 facts in the top 5, before and after). The gain comes with the agentic loop, whose rewritten searches find the right document more often. Without the loop, reworded questions got slightly worse.
- **Grounded answers, agentic:** 20/23 main and 20/21 reworded (19/23 and 18/21 before).
- **Limits:** the sets are small and one question is about 8 points. g09p (Principal's fee, reworded) now says "not found" instead of being right by luck. g22 is marked a retrieval miss, but its figures are right; they come from another page of the same report.

### Multi-hop questions: the first answer feeds the second search
"What is the management fee of the fund Client Hazel holds the most of?" needs the database to name the fund before its factsheet can be searched.
1. **Split:** the documents part gets a gap: "What is the management fee of `<RESULT>`?"
2. **Database first:** it returns the Amova fund.
3. **Link (`app/graph/chain.py`):** code, not a model, reads the fund from the rows and fills the gap. Only instrument names and risk profiles can be linked, so client names are not taken from the rows into the document search.
4. **Documents:** one search per fund, at most 4. If a holding has no document (cash, shares), the app says so instead of searching.

Measured with `python -m eval.multihop_eval` through the whole app, router included (gpt-4o-mini). A case passes only if the right fund was linked **and** the right fact was found; 3 of the 18 are traps that must not get a figure.

| Set | Before | After |
|---|---|---|
| 10 questions used while building | 2/10 (both traps) | 10/10 |
| 8 questions not looked at until the end | not measured | 8/8 (first look, and again in a repeat run) |

- **Before, two answers were worse than a refusal:** one gave a wrong minimum investment (25,000) taken from database figures, and one stated a client's holding without asking the database.
- **Also fixed:** the SQL model counted shares and bonds as "funds". The schema notes now say what a fund is.
- **Other evals:** two-part questions 7/7, router 39/40, 16/16 and 16/16, SQL 11/12 with 3/3 declined. One plain fund question (r09) now sometimes makes an extra database call; its answer was still right when checked. A stricter routing prompt was tried to stop that, but it rejected valid database questions, so it was dropped.
- **Limits:** 18 questions written by the builder, about 9 seconds each.
