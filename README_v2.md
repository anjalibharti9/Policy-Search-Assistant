# Policy Search Assistant v2 (Advanced RAG): Step 7 Build Log

CFPB UDAAP RAG bot. This file covers the v2 work (Step 7) up to the four-way comparison of multi-query and HyDE on an 11-query eval set (7A.6) and the v2 answer-generation step (7B-pre): the plan, decisions, evaluation results, errors, fixes and open questions. The original v1 (Steps 1-6) is preserved under the git tag `v1-faiss`.

## 1. Where things stand

| Item | Status |
|---|---|
| v1 (Steps 1-6) | Frozen with git tag `v1-faiss`; original notebook and README untouched |
| v2 scaffold | `compliance_bot_v2.ipynb` and `README_v2.md` created as new files |
| 7A.1 Baseline eval | Done: Hit@5 4/5, MRR 0.600 (labels in `eval_set.json`) |
| 7A.2 Variant generation | Done: 3 clean variants per query, all 18 generated with `gemini-3.5-flash-lite` and saved in `query_variants.json` |
| 7A.3 Multi-query + RRF | Done: Hit@5 4/5, MRR 0.500. Did not beat the baseline on this small eval set (see section 5) |
| 7A.3b Diagnostic | Done: q3/q5 drops traced to near-tied RRF scores; weighting the original query dropped; q4 label checked (weak, inferred, kept as is). See sections 5 and 7 |
| 7A.4 HyDE | Done: 6 passages generated and cached in `hyde_cache.json`. HyDE alone MRR 0.567; original + HyDE MRR 0.800 but with narrow margins. q4 still a miss. See section 5b |
| 7A.5 Extended eval set | Done: 13 queries (11 labeled, 2 out of scope) in `eval_set_v2.json`; q7-q13 labeled before any method was run. See section 5c |
| 7A.6 Four-way comparison on 11 queries | Done: Recall@10 rises from 0.742 (baseline) to 0.88-0.92 with fusion or HyDE; no method improves Hit@5; original + HyDE leads MRR@5 (0.818) but by narrow margins. See section 5d |
| 7A.7 Cache-first HyDE helper | Done: `get_hyde(question)` reads `hyde_cache` first and calls the API only on a miss; checked on all 13 queries with no API calls |
| 7B-pre Answer generation | Done: `generate_answer` is cache-first (key = model + chunk IDs + query), cites chunk IDs in `Source:`, uses `gemini-3.5-flash-lite`. Refusal rule tested on q6 and q13. See section 5e |
| 7B-pre Answer batch | Done: 24 answers cached in `answer_cache.json` (baseline and original + HyDE pools, 11 labeled queries, plus q6 and q13). Quotes checked against the chunks; q3, q8 and q10 scored by hand. See section 5e |
| Next | 7B reranking on the baseline and original + HyDE pools (decide first how the reranker is called, and the billing question) |

## 2. Step 7 plan and decisions

| Part | Work |
|---|---|
| 7A | Baseline eval set, then multi-query and HyDE |
| 7B | Reranking |
| 7C | pgvector migration + SQL metadata filtering (page-level metadata added during migration; re-run eval right after to confirm scores match the FAISS baseline) |
| 7D | FastAPI wrapper + deployed demo |
| 7E | README update with before/after eval numbers |
| 7F | Corrective RAG (last) |

**Decisions made**

- Project 1 is the active focus; the missing production pieces go into Step 7.
- No LangChain / LlamaIndex in Project 1 so far (built by hand so every layer is understood). Open options: a small LlamaIndex comparison notebook after 7E, and LangGraph for 7F.
- Semantic / parent-document chunking, Graph RAG and Agentic RAG from the earlier six-item roadmap are not in the production list. If chunking is wanted, do it as its own step, not inside the 7C migration, otherwise chunk IDs change and the "scores match" check proves nothing.
- README plan: keep `README.md` untouched during Step 7. At 7E, either `git mv README.md README_v1_faiss.md` and make the new README the landing page, or keep `README.md` permanently. Decide then.
- The v2 notebook is standalone: it copies the v1 setup cells (load, chunk, embed, FAISS, `search_policy`) and rebuilds the index in memory each run. The chat-session and save-to-disk cells were left out so v2 cannot overwrite v1's saved files.
- Answer generation is now in v2 (7B-pre, section 5e): `generate_answer` with `system_instruction_rag_v2` replaces the v1 `generate_rag_response`. It must be kept before 7D, which will return its chunk-ID citations as sources.

## 3. Why FAISS (and not ChromaDB)

- ChromaDB crashed on the Windows machine (native access-violation error on `collection.add()`), surviving kernel and environment fixes, a reinstall and an in-memory client.
- FAISS installed cleanly and also taught more: manual normalisation, `IndexFlatIP` on unit vectors (= cosine similarity), and the chunk-ID-to-text mapping.
- Costs: vectors only (no text or persistence), no metadata filtering, no relevance threshold. pgvector at 7C addresses the first two.

## 4. Baseline evaluation (7A.1)

Six test queries: 2 direct, 2 vague, 1 mismatch, 1 out of scope. Labels were chosen by reading the full chunks; a chunk counts as relevant only if it contains the answer.

| Query | Type | Labeled relevant chunks | First relevant rank | Result |
|---|---|---|---|---|
| q1 What counts as an unfair act? | direct | 3, 4 | 2 | hit, rr 0.50 |
| q2 How is an abusive practice defined? | direct | 33, 34 | 2 | hit, rr 0.50 |
| q3 Can we hide fees in the fine print? | vague | 19, 27, 53 | 1 | hit, rr 1.00 |
| q4 Pressure customers into signing up quickly? | vague | 33 (inferred) | not in top 5 | miss |
| q5 What makes a disclosure misleading? | mismatch | 18, 22 | 1 | hit, rr 1.00 |
| q6 Minimum credit score for a mortgage? | out of scope | none | n/a | top score 0.541 |

**Baseline: Hit@5 = 4/5, MRR = 0.600.** Labels are saved in `eval_set.json` with a text anchor per chunk so they can be re-mapped if chunk IDs change.

## 5. Multi-query (7A.2 and 7A.3)

**Design**

- `gemini-3.5-flash-lite` rewrites each question into 3 differently worded queries, using regulatory vocabulary where it fits.
- Each of the 4 queries (original + 3 variants) searches FAISS (top 10); results are merged with reciprocal rank fusion (RRF): each chunk scores the sum of 1/(60 + rank) over the lists it appears in, and the top 5 are kept.
- Variants are cached to `query_variants.json` so the eval is reproducible (rewrites differ on every run at temperature 0.7).
- RRF scores (max about 0.066) are not cosine similarities and cannot be compared with the baseline's top scores.

**Results**

| Query | Baseline rr | Multi-query rr | Change |
|---|---|---|---|
| q1 | 0.50 | 1.00 | better |
| q2 | 0.50 | 0.50 | same |
| q3 | 1.00 | 0.50 | worse |
| q4 | 0.00 | 0.00 | still a miss |
| q5 | 1.00 | 0.50 | worse |
| **Hit@5 / MRR** | **4/5 / 0.600** | **4/5 / 0.500** | slightly worse |

**Reading of the result**

- Multi-query did not beat the baseline on this 5-query set. The sample is tiny (q3 and q5 each lost 0.5 of reciprocal rank (0.1 of MRR) and q1 gained 0.5, a net change of -0.1), so this is "has not helped yet", not proof that it hurts.
- q1 improved: one variant used "substantial injury" and "reasonable consumer avoidability", the exact elements of the unfairness test in chunks 3 and 4.
- q4 stayed a miss. The variants used "high-pressure", "coercive" and "deceptive" wording, none said "abusive" or "unreasonable advantage", and the top 5 filled with deception chunks (20, 2, 22, 0, 47); chunk 33 never appeared. Rewriting can steer a query away from the document's vocabulary as easily as toward it.
- **Why q3 and q5 dropped (diagnosed with a no-API side-by-side cell, using cached variants).** My first guess was that variants outranked the original's best chunk. That was only partly right. The cause is how RRF scores:
  - q3: chunk 53 was top-1 for the original and ranked 2 and 1 in two variants, but was missing from variant 3's top 10, which cost it about a third of its score. Chunk 21 appeared in all four lists at moderate ranks and won (0.0626).
  - q5: a near-tie. Chunk 21 scored 0.0640 and chunk 22 scored 0.0629, so a 0.001 gap flipped the order.
  - The top-5 RRF scores sit within about 0.002 of each other, so RRF mostly counts how many lists a chunk appears in, and small swaps are expected.
  - Chunk 21 tops the fused list for both q3 and q5. Its text has not been inspected yet.
- **Weighting the original query more in RRF would not help.** A rough estimate from the printed scores puts the weight needed for chunk 53 to beat chunk 21 at about 8-12x per variant, which is close to turning multi-query off. q4 cannot be fixed this way either, because chunk 33 is not in the original's top 10.
- **Possible benefit: candidate recall.** Multi-query found chunks the baseline missed (q4's chunk 33 at fused rank 6, q1's chunk 4 at fused rank 12). Hand-calculated from the ranked lists:

| Metric (5 queries) | Baseline | Multi-query |
|---|---|---|
| Recall@5 | 0.600 | 0.633 |
| Recall@10 | 0.700 | 0.900 |
| Recall@5, excluding q4 | 0.750 | 0.792 |
| Recall@10, excluding q4 | 0.875 | 0.875 |

- The Recall@10 gain comes entirely from q4, whose label is inferred. Excluding q4, top-10 recall is identical. There is no evidence yet that multi-query improves the top 5. It may work as a candidate generator for the 7B reranker, which is a hypothesis to test, not a finding.
- The out-of-scope query q6 scored 0.065 under RRF (maximum possible 0.066): its rewritten variants all agreed on the same chunk. Agreement across variants is not relevance, so RRF scores cannot flag off-topic queries.

## 5b. HyDE (7A.4) and the four-way comparison

**Design**

- For each query, `gemini-3.5-flash-lite` (temperature 0.3, thinking level minimal) writes a short passage (80-120 words) in the formal style of the CFPB manual that would answer the question. The passage is embedded and searched in FAISS (top 10) in place of the question.
- Passages are cached in `hyde_cache.json`: 6 `generate_content` calls in total, none repeated on re-runs.
- The output was clean (plain prose, 112-126 words, no headings or list markers), so no cleaning code was needed.
- Two HyDE methods were scored: HyDE alone, and original + HyDE fused with the same RRF as multi-query (k = 60, two lists).
- Quota: the AI Studio usage page shows free-tier limits of 15 requests per minute and 500 per day for this model. The 20-per-day cap in section 6 (#4) was specific to `gemini-2.5-flash`. The usage page can lag, so every LLM output is still cached.

**Results**

| Method | Hit@5 | MRR | MRR without q4 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|
| baseline | 4/5 | 0.600 | 0.750 | 0.600 | 0.700 |
| multi-query | 4/5 | 0.500 | 0.625 | 0.633 | 0.900 |
| HyDE alone | 4/5 | 0.567 | 0.708 | 0.733 | 0.733 |
| original + HyDE (RRF) | 4/5 | 0.800 | 1.000 | 0.633 | 0.800 |

The baseline and multi-query rows reproduced the earlier numbers, which confirms the comparison code matches.

| Query | Baseline rr | Multi-query rr | HyDE rr | Original + HyDE rr |
|---|---|---|---|---|
| q1 | 0.50 | 1.00 | 0.33 | 1.00 |
| q2 | 0.50 | 0.50 | 1.00 | 1.00 |
| q3 | 1.00 | 0.50 | 0.50 | 1.00 |
| q4 | 0.00 | 0.00 | 0.00 | 0.00 |
| q5 | 1.00 | 0.50 | 1.00 | 1.00 |

**Reading of the result**

- **No method fixes q4.** The HyDE passage used "unfair, deceptive, or abusive" and "material costs, risks, or conditions", wording close to chunk 33, but chunk 33 still ranked outside the top 10. Retrieval preferred deception and overview chunks (41, 2, 34).
- **HyDE alone does not beat the baseline on MRR (0.567 vs 0.600).** It improved q2 (chunk 33 from rank 2 to rank 1) and put both q1 chunks in the top 5. It hurt q3: chunk 27 fell out of the top 10 and chunk 53 dropped from rank 1 to rank 2. It has the highest Recall@5 (0.733), so it gets more relevant chunks into the top 5 even when the first hit ranks lower.
- **Original + HyDE has the best MRR, but the margins are narrow.** By hand arithmetic from the printed ranks (not code output), q2 comes down to chunk 33 at 0.03252 against chunk 0 at 0.03227, a gap of about 0.0003. q1 is also narrow. q3 and q5 look solid. This is the same kind of near-tie that cost multi-query its q3 and q5 ranks. The data supports carrying this method forward and nothing stronger.
- **HyDE cosine scores run higher for every query, so they cannot be compared with baseline scores.** They compare a passage with a chunk, not a question with a chunk. For the out-of-scope q6, the top score rose from 0.541 to 0.705. The gap between q6 and the weakest in-scope query is about the same (about 0.061 baseline, 0.057 HyDE, by hand arithmetic), so a score threshold still would not separate them. The q6 passage also confidently describes what the manual says about credit scores, which it does not cover.
- **Possible advantage from model memory.** The CFPB manual is public, so the model may partly remember its wording. HyDE may look better here than it would on a private internal policy.
- **The eval set is now the main limit.** With 5 labeled queries, the differences between methods are about one rank on one query. More vague queries are needed before any method is declared the winner.

## 5c. Extended eval set (q1-q13)

The 6-query set was too small: one query moved MRR by 0.1-0.2. I extended it to 13 queries
(11 labeled, 2 out of scope), saved in `eval_set_v2.json`. `eval_set.json` is untouched.
Labels are chunk IDs, chosen by reading the full chunk text. q7-q13 were labeled
**before any method was run on them**, so the labels cannot be tuned to a method.

| ID | Type | Query | Relevant chunks | Label decision |
|---|---|---|---|---|
| q1 | direct | What counts as an unfair act? | 3, 4 | |
| q2 | direct | How is an abusive practice defined? | 33, 34 | |
| q3 | vague | Can we hide fees in the fine print? | 19, 27, 53 | |
| q4 | vague | Pressure customers into signing up quickly? | 33 | Weak, inferred: no chunk mentions pressure or urgency. Kept as is; reported with and without q4 |
| q5 | mismatch | What makes a disclosure misleading to a reasonable consumer? | 18, 22 | |
| q6 | out of scope | Minimum credit score for a mortgage? | none | |
| q7 | vague | Can we advertise "$0 down" without showing the other costs? | 27, 28 | 26 excluded: case setup only |
| q8 | vague | Does it matter that our ad is aimed at elderly customers? | 22 | |
| q9 | direct | What is the FTC four Ps test? | 20, 21 | |
| q10 | direct | What should an examiner check in our marketing materials? | 51, 52, 53 | 43 (document request list) and 47 (entity's own ad review) excluded |
| q11 | vague | Is a statement okay if it is technically true but leaves customers with the wrong idea? | 18, 19 | 18 labeled from a snippet only, least verified |
| q12 | vague | Is it okay to take advantage of customers who don't understand the product? | 33 | Replaces q4 as a version the document does answer |
| q13 | out of scope | What is the maximum interest rate a lender can charge? | none | |

**Known label caveat:** chunk 21 (second half of the four Ps: placement and proximity) is labeled
for q9 but not for q3 or q5, yet it tops the fused lists for q3 and q5. Section 5d re-scores with 21 added.

## 5d. Four-way comparison on 11 labeled queries

Same four methods as section 5b, now on q1-q5 and q7-q12 (q6 and q13 are out of scope and have no labels).
All HyDE passages and variants come from the caches (`hyde_cache.json`, `query_variants.json`), so the run
makes no LLM calls and is repeatable. The run also reproduced the section 5b numbers on q1-q5 exactly.

**Metric definitions.** *MRR@5* counts a reciprocal rank only if the first relevant chunk is in the top 5
(this is the convention used in sections 4-5b). *MRR* uses the top 10 lists, so a first hit at rank 6-10 still scores 1/6-1/10.

| Method | Hit@5 | MRR@5 | MRR (top 10) | MRR without q4 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|---|
| baseline | 9/11 | 0.727 | 0.727 | 0.800 | 0.621 | 0.742 |
| multi-query (RRF) | 9/11 | 0.636 | 0.667 | 0.717 | 0.712 | 0.924 |
| HyDE alone | 10/11 | 0.758 | 0.758 | 0.833 | 0.848 | 0.879 |
| original + HyDE (RRF) | 9/11 | 0.818 | 0.833 | 0.917 | 0.712 | 0.909 |

| Query | Type | Baseline rr | Multi-query rr | HyDE rr | Original + HyDE rr |
|---|---|---|---|---|---|
| q1 | direct | 0.50 | 1.00 | 0.33 | 1.00 |
| q2 | direct | 0.50 | 0.50 | 1.00 | 1.00 |
| q3 | vague | 1.00 | 0.50 | 0.50 | 1.00 |
| q4 | vague | 0.00 | 0.17 | 0.00 | 0.00 |
| q5 | mismatch | 1.00 | 0.50 | 1.00 | 1.00 |
| q7 | vague | 1.00 | 1.00 | 1.00 | 1.00 |
| q8 | vague | 1.00 | 1.00 | 1.00 | 1.00 |
| q9 | direct | 1.00 | 1.00 | 1.00 | 1.00 |
| q10 | direct | 1.00 | 0.50 | 1.00 | 1.00 |
| q11 | vague | 1.00 | 1.00 | 0.50 | 1.00 |
| q12 | vague | 0.00 | 0.17 | 1.00 | 0.17 |

The per-query rr values use the top-10 lists, so q4 and q12 show 0.17 for the fused methods (first relevant chunk at rank 6). Under MRR@5 those count as 0.

Mean reciprocal rank by type (top 10; small groups, read with care):

| Type | n | Baseline | Multi-query | HyDE | Original + HyDE |
|---|---|---|---|---|---|
| direct | 4 | 0.750 | 0.750 | 0.833 | 1.000 |
| vague | 6 | 0.667 | 0.639 | 0.667 | 0.694 |
| mismatch | 1 | 1.000 | 0.500 | 1.000 | 1.000 |

**Reading of the result (readings, not proof; 11 queries is still small)**

- **Nothing improves Hit@5 over the baseline.** Baseline and original + HyDE both get 9/11 and miss q4 and q12. Only HyDE alone hits q12 (chunk 33 at rank 1), which is one query.
- **Fusion and HyDE put more relevant chunks in the top 10.** Recall@10 rises from 0.742 to 0.879-0.924. This also held in a discarded run with freshly generated HyDE passages, so it is the most stable result here.
- **Original + HyDE's ranking lead is fragile.** Hand-calculated: its MRR@5 lead over the baseline (0.818 vs 0.727, a difference of 1.0 in summed reciprocal rank) comes entirely from q1 and q2, where chunk 0 (the overview) was at baseline rank 1. Both wins are flagged below. Of its nine first-rank results, four (q1, q2, q7, q9) beat the runner-up by under 0.001 in RRF score. The q2 gap is 0.00026, one rank step in one list (1/62 - 1/63).
- **HyDE alone is a one-sample result.** An accidental re-generation of the passages (discarded run, code output) gave HyDE alone MRR 0.795 and original + HyDE 0.773, against 0.758 and 0.833 with the cached passages. The order flipped. For HyDE alone, q1 was rank 1 in the discarded run and rank 3 with the cached passage, and q5 was rank 4 in the discarded run and rank 1 with the cached passage. The swings go in opposite directions, so this is sampling noise, not a systematic shift. At temperature 0.3 the passages are not repeatable, so the cached passages are the fixed experiment.
- **Multi-query does not help ranking.** It has the lowest MRR@5 and two near-misses (q2 and q3: the relevant chunk at rank 2, within 0.001 of rank 1). Its Recall@10 edge over original + HyDE is 0.015 (hand-calculated), about one chunk.
- **q9: a prediction was wrong.** Before running, I predicted HyDE alone might miss chunks 20 and 21, because its passage described the four Ps as a four-part deception test, not prominence, presentation, placement and proximity. Result: HyDE ranked a relevant chunk first for q9. A wrong passage can still land near the right chunks, so the hallucination is a risk, not a measured failure.
- **Direct vs vague.** Original + HyDE is best on direct queries (1.000, n=4). On vague queries all four methods sit within 0.055 of each other (0.639-0.694), which is within noise for n=6.

**Fragile RRF results (rank 1 vs rank 2 score gap under 0.001, code output)**

| Query | Method | First relevant rank | Gap | Flag |
|---|---|---|---|---|
| q1 | multi-query | 1 | 0.00041 | win by tiny margin |
| q1 | original + HyDE | 1 | 0.00073 | win by tiny margin |
| q2 | multi-query | 2 | 0.00054 | near-miss |
| q2 | original + HyDE | 1 | 0.00026 | win by tiny margin |
| q3 | multi-query | 2 | 0.00046 | near-miss |
| q7 | original + HyDE | 1 | 0.00053 | win by tiny margin |
| q9 | original + HyDE | 1 | 0.00078 | win by tiny margin |

**Label sensitivity: chunk 21 added as relevant to q3 and q5 (code output)**

| Method | MRR@5 | Recall@5 |
|---|---|---|
| baseline | 0.727 | 0.598 |
| multi-query | 0.727 | 0.720 |
| HyDE alone | 0.803 | 0.856 |
| original + HyDE | 0.818 | 0.720 |

Baseline and original + HyDE do not change; multi-query and HyDE gain because they already surface chunk 21.
Original + HyDE still leads on MRR@5. The original labels stay as the primary result because they were set
before the comparison.

**Out-of-scope queries (top cosine score, code output; compare within a column only)**

| Query | Baseline | HyDE |
|---|---|---|
| q6 (out of scope) | 0.541 | 0.705 |
| q13 (out of scope) | 0.580 | 0.745 |
| weakest in-scope query | 0.602 (q4) | 0.762 (q3) |

- This partly corrects the section 7 statement that a threshold would not work, which rested on q6 alone. On the baseline, both out-of-scope queries score below every in-scope query, by 0.022 at the closest (q13 vs q4). That is a narrow gap, based on two out-of-scope queries and a weakly labeled q4, so it is untested, not a usable threshold.
- HyDE scores are not usable for this. In the discarded run, q6 scored 0.777 against 0.705 with the cached passage, a swing of 0.072 (hand-calculated) that is larger than any gap here.
- RRF scores still cannot flag off-topic queries (section 5).

**Decision for 7B (proposal, to be tested)**

Carry original + HyDE and the baseline (as the control) into 7B reranking. Multi-query and HyDE alone are dropped
from the 7B grid, and their rows stay in this README. Reason: a reranker can only reorder its candidate pool, and
original + HyDE has the better pool (Recall@10 0.909 vs 0.742). That is a prediction for 7B to test: rerank the top 10
from each pool and compare. Chunk 0 outranking the precise chunks on q1 and q2 and chunk 33 never reaching the top 5 on q4 and q12 are the cases to watch.

## 5e. Answer generation (7B-pre)

**Design**

- `generate_answer(query, chunk_ids=None)` builds a prompt from the top 3 chunks, each labeled `[Chunk N]`, and calls `gemini-3.5-flash-lite` (temperature 0.2, thinking level minimal, max 2048 output tokens). The model name lives in `GEN_MODEL`.
- The cache check is inside the function, so it cannot repeat the `generate_hyde` mistake (section 6, #10). Cache key = model + chunk IDs + query, saved to `answer_cache.json` after every call. Empty replies are not cached.
- The v2 system prompt keeps the v1 format (Policy Area / Answer / Source / Confidence), with two changes: `Source` must cite chunk IDs, and "not available" answers must use `Policy Area: Not applicable`, `Source: None`, `Confidence: Not applicable`. In v1, the mortgage question was refused with "Confidence: High".
- Batch: baseline and original + HyDE top-3 for the 11 labeled queries, plus q6 and q13 = 24 answers. The two pools picked different top-3 sets for all 11 queries, so no call was shared. The batch cell first reproduced the 5d first-relevant ranks for original + HyDE and q1's baseline top-3 `[0, 3, 8]`, then ran 21 live calls paced 5 s apart (12 per minute, under the 15 RPM limit).

**Results**

| Finding | Label |
|---|---|
| 24 answers cached; no 429 or `PerDay` errors during the batch | code output |
| q6 and q13 refuse with `Confidence: Not applicable` and `Source: None` (2 of 2) | code output |
| q4 and q12 refuse in both pools (4 of 4). Chunk 33 was in none of their top-3 contexts (q12 original + HyDE had chunk 34, not 33) | code output |
| The q12 refusal is wrong: the document covers it (chunk 33). It is a retrieval miss showing up as a false "not available" | reading, based on the labels |
| One refusal has a format slip: q12 baseline writes a real Policy Area instead of "Not applicable" | reading |
| Quote check: 34 quoted pieces tested; 30 found in a cited chunk; 4 flagged and read by eye: q7 (2, the model used single quote marks where the manual has double) and q11 baseline (2, two real sentences joined by a bracket). No invented quote found | code output for the counts; reading for the 4 explanations |
| Hand marks on 6 answers (q3, q8, q10, both pools), judged only against the chunks each answer was given: q3 baseline overstates an FTC allegation as settled fact; q10 baseline uses chunk 43 (a document-request list, excluded from the labels); q10 original + HyDE joins two separate four-Ps questions; q8 both fine. No answer invents facts | reading (marks written by Claude, confirmed by the author) |
| Pools show no clear difference in answer quality on q3, q8 and q10 | reading; 3 queries is far too few to conclude |
| In both pools q10 gets only chunk 52 of the labeled 51-53, so both answers are partial. A retrieval problem for 7B | reading, based on the labels |

**Limits**

- Quoted pieces under 15 characters are never tested.
- A quote check shows the text exists in a cited chunk. It does not show the answer is correct (q3 baseline has real quotes and an overstated claim).
- The 18 non-refusal answers were not all read: only 6 were hand-scored.
- One model, 11 labeled queries, one run. This shows the prompt can refuse and cite, not that it always will.
- The first quote check missed two quotes in the q10 original + HyDE answer because of a missing closing quote mark (section 6, #11).

## 6. Errors, causes and fixes

| # | What happened | Cause | Fix |
|---|---|---|---|
| 1 | Variants cut off mid-word (q1, q2) | `gemini-2.5-flash` "thinking" tokens count against `max_output_tokens`; a limit of 300 was mostly used up before the answer | Turn thinking down and raise the limit (`thinking_budget=0`, 1024 tokens on 2.5; `thinking_level="minimal"`, 2048 tokens on 3.5) |
| 2 | `ServerError` crashed the run on q3 | Transient overload on Google's side | Retry with backoff |
| 3 | q4 returned an `<h2>` heading and "1." / "2." prefixes despite "no numbering or extra text" | LLMs do not reliably follow formatting rules; the code would have searched the heading as a query, silently skewing results | Clean the output in code: regex strips numbering and bullets, filter drops lines starting with `<` or ending with `:` |
| 4 | Repeated `ClientError 429` with long waits | Initially misread as a per-minute limit. The real cause: the free tier allows only 20 `generate_content` requests per day per project per model for `gemini-2.5-flash` (quota `GenerateRequestsPerDayPerProjectPerModel-FreeTier`), and repeated test loops used it up | Cache every LLM output to disk; remove test loops that re-call Gemini; stop retrying on per-day errors (the error text contains `PerDay`); use a model with free quota left. Embedding calls have a separate quota and kept working |
| 5 | `404 NOT_FOUND` when switching to `gemini-2.5-flash-lite` | Model retired for new users; model names change over time | Use the model Google's error recommends (`gemini-3.5-flash-lite`), keep the name in one constant (`REWRITE_MODEL`), and set `thinking_level` instead of `thinking_budget` |
| 6 | `NameError: generate_query_variants is not defined` | The helpers cell had been deleted or not re-run after a kernel restart; a notebook only knows functions from cells that have run | Keep the helpers cell before the prep cell and run the notebook top to bottom after any restart |
| 7 | All six variants showed "(generated)" after the quota error | The variants only lived in memory when the cell crashed, so the file was never written | Save to `query_variants.json` after each query so a crash cannot lose finished work |
| 8 | `NameError: call_with_retry is not defined` (happened twice) | Same class as #6: `generate_query_variants` calls `call_with_retry`, and the cell defining it had not run since a kernel restart (it was re-defined in a separate later cell) | Define `call_with_retry` in the helpers cell, before anything that calls `generate_query_variants`; run top to bottom after every restart |
| 9 | `AttributeError: 'dict' object has no attribute 'GenerateContentConfig'` | A comparison cell created a dict named `types`, which overwrote `from google.genai import types`. Every later call that builds a Gemini config then failed | Rename the dict (`qtype`), re-import `types`. Never reuse the name of an imported module as a variable |
| 10 | The 11-query comparison did not reproduce the section 5b numbers (original + HyDE MRR 0.667 instead of 0.800 on q1-q5) | `generate_hyde()` has no cache check inside it: it calls Gemini every time. The comparison cell assumed a cache hit, so it generated 13 fresh passages at temperature 0.3, and those also added 13 throwaway embeddings to `search_cache.json` | A reproduction check on q1-q5 caught it. The comparison now reads `hyde_cache[q]` and `variant_cache[q]` directly and never calls an LLM. The 13 throwaway entries were pruned (78 to 65 entries; the 30 committed entries were verified unchanged) |
| 11 | The first quote check (7B-pre.5) missed 2 quotes in the q10 original + HyDE answer, and showed a junk "quote" `'[Chunk 21],'` | The model left out one closing quote mark in `Source:`. The regex pairs quote marks in order, so every pair after the gap was shifted and the text between two quotes was read as a quote. The "28 of 32 found" tally therefore had a gap | Split quotes at `...`, drop pieces that start with `[Chunk`, and for answers with an odd number of quote marks split at the `[Chunk N]` labels instead (7B-pre.7 and 7B-pre.10). Re-run: the 2 missed quotes were found in cited chunks (34 pieces, 30 found, 4 flagged as quote-mark or bracket differences) |

**Lessons:** a per-day quota cannot be fixed by waiting and retrying, so read the full error message first; it names the exact quota. Cache every LLM output to disk. Keep model names in one place, because they get retired. A function that looks cached may not be: check whether the cache check is inside the function or only in the cell that calls it (#10). Before trusting a new comparison cell, re-score a subset whose numbers are already known (the reproduction check on q1-q5 caught #10). Never name a variable after an imported module (#9). HyDE at temperature 0.3 is not repeatable: two samples gave different ranks for the same query (q1 and q5), so the cached passages are the fixed experiment. Fix: `get_hyde(question)` reads `hyde_cache` first and calls the API only on a miss; use it instead of `generate_hyde` in new code. `generate_hyde` itself is unchanged and still always calls the API.
A quote check is only as good as its parsing: test it on a made-up answer with a known flaw (a missing quote mark) before trusting its tally (#11).

## 7. Findings and pushbacks along the way

- **Overview chunk crowds out precise chunks.** Chunk 0 (the intro) outranks the chunks holding the actual definitions for q1 and q2. This is the target for reranking (7B).
- **q4 is a real miss, and the document has no direct coverage of high-pressure sales.** Keyword searches for "pressure", "urgent" and "take advantage" returned nothing. The closest text is chunk 33 (abusive = takes unreasonable advantage), so the q4 label is inferred and is stated as such.
  - Label check: I read the full text of chunk 33, the baseline's top 3 (22, 52, 28) and multi-query's top 2 (20, 2). None mentions pressure or urgency. Chunk 33 is the closest, but a reader has to reason from "unreasonable advantage" to "pressure"; the passage does not say it. Chunks 3 and 4 (the unfairness test) were not re-read in this check.
  - Decision: keep the label as [33], flagged as weak and inferred, and report metrics with and without q4. Rewrite q4 only when the new vague queries are added, so the eval set does not change in the middle of a comparison.
- **A simple score threshold would not work.** Vague but legitimate queries (q3, q4) score 0.59-0.67, barely above the out-of-scope q6 (0.53-0.54). A cutoff near 0.65 would reject real questions. HyDE does not help: its scores run higher for every query, and the q6 gap to the weakest in-scope query is about the same (section 5b). A better relevance signal is needed (reranking, Corrective RAG). With q13 added, the baseline separates both out-of-scope queries from the in-scope ones by a narrow margin, but this is untested (section 5d).
- **The eval set is still small.** It has 11 labeled queries (section 5c), so one query moves MRR by about 0.09 and the gaps between methods are about one rank on one or two queries. Treat the method differences as suggestive, not settled.
- **Label correction.** Chunk 19 was first marked borderline for q3; reading the full text showed it directly addresses fine-print disclosures, so it was included.
- **Frameworks.** Employers want evidence of using standard tools, but also an explanation of why each technique was chosen and a measured improvement. Plan: hand-built through 7E, with LlamaIndex / LangGraph used in contained places (decision pending).

## 8. Notebook cell order

1. Setup (load PDF, chunk, embed, FAISS, `search_policy`)
2. Eval setup (`eval_queries`, `K`, `retrieve()`, `find_chunks()`); no print loop
3. Labels, `evaluate()` and the baseline run
4. Helpers (`call_with_retry`, `generate_query_variants` with `REWRITE_MODEL`); no test loop
5. Prep: generate variants once, paced, saved to `query_variants.json`
6. `multi_query_retrieve()` + RRF eval + q4 top-5 printout
7. Diagnostic: baseline vs multi-query top 5 side by side, with labeled chunks marked; uses `search_cache.json`, no generate_content calls
8. HyDE generation: one passage per query from `REWRITE_MODEL`, cached in `hyde_cache.json` (6 generate_content calls the first time, 0 after)
9. HyDE retrieval + four-way comparison (baseline, multi-query, HyDE, original + HyDE): side-by-side top 5, metrics table, q6 score check; uses `search_cache.json`, no generate_content calls
10. Keyword labeling aid and label verification, then the extended eval cell (`records` with 13 dicts, `NEW` for q7-q13, saves `eval_set_v2.json`, updates `LABELS`)
11. Generation of variants and HyDE passages for q7-q13 (cache-checked; no calls when cached)
11b. Cache-first HyDE helper `get_hyde(question)`, with a check that all 13 queries return their stored passage (no API calls)
12. Four-way comparison on all labeled queries, cache-only: reads `hyde_cache` and `variant_cache` directly, never calls an LLM. Starts with a reproduction check on q1-q5. Needs `records`, `cached_search`, `hyde_cache`, `variant_cache`
13. 7B-pre.1: preflight check that the helpers and caches exist and the counts match (no API calls)
14. 7B-pre.2: `GEN_MODEL`, `TOP_K_CONTEXT`, `system_instruction_rag_v2` and `build_user_prompt` (definitions only; checks q1's chunks are `[0, 3, 8]`)
15. 7B-pre.3: `generate_answer` (cache-first, `answer_cache.json`); tested on q1, one live call, then a cache hit
16. 7B-pre.4: out-of-scope answer check on q6 and q13 (2 live calls the first time)
17. 7B-pre.5: first quote check on `Source:` text, with a self-test
18. 7B-pre.6: paced batch of answers for the baseline and original + HyDE pools; `DRY_RUN` switch, reproduction check before any call (21 live calls)
19. 7B-pre.7: stricter quote check (splits at `...`, three-level location, mismatch diagnosis)
20. 7B-pre.8: prints the zero-quote answers (all 6 were refusals)
21. 7B-pre.9: prints q3, q8 and q10 answers side by side for hand scoring
22. 7B-pre.10: quote check that handles an odd number of quote marks

Run the notebook top to bottom after any restart. A clean Run All makes no Gemini calls when the caches (including `answer_cache.json`) are complete. It rewrites `query_variants.json` with different formatting only (no content change); restore it with `git restore` before committing.

## 9. Next actions

1. 7B reranking: rerank the top 10 from the baseline and original + HyDE pools and compare. Cases to watch: chunk 0 outranking the precise chunks (q1, q2), chunk 33 missing the top 3 and top 5 (q4, q12), and q10 getting only chunk 52 of the labeled 51-53. Decide first how the reranker is called and settle billing (section 10).
2. When 7B is scored, re-run answer generation on the reranked top 3 (cache key includes the chunk IDs, so old answers stay valid) and compare with the 24 cached answers. Read only the answers whose top-3 changed.
3. Then 7C pgvector (no re-chunking in the same step), 7D FastAPI, 7E README with before/after numbers, 7F Corrective RAG.

**Done since the last version:** answer generation in v2 (`generate_answer`, refusal rule, chunk-ID citations), 24 cached answers, quote check, hand scoring of q3, q8 and q10 (section 5e).

## 10. Open decisions

- Whether to enable billing on the Google project, and how the 7B reranker is called. Free-tier limits for `gemini-3.5-flash-lite` are 15 requests per minute and 500 per day (AI Studio usage page, checked earlier). Hand-calculated call counts for 11 labeled queries x 2 pools: one LLM call per candidate (10 each) = 220 calls, about 15 minutes at 15 per minute; one call per query (rank all 10 in one prompt) = 22 calls; a local cross-encoder = 0 API calls. Answer generation used 24 calls so far.
- Whether to allow LangGraph for 7F and a LlamaIndex comparison notebook.
- Which README becomes the landing page at 7E.

## 11. Changelog

**v2.5**

- Added answer generation to v2 (7B-pre): `generate_answer` is cache-first (key = model + chunk IDs + query, saved to `answer_cache.json`), uses `gemini-3.5-flash-lite` via `GEN_MODEL`, and cites chunk IDs in `Source:`. The v2 system prompt keeps the v1 format; "not available" answers use `Not applicable` for Policy Area and Confidence and `None` for Source.
- Tested the refusal rule on q6 and q13 (2 of 2 refused, code output). In v1 the mortgage question was refused with "Confidence: High".
- Ran a paced batch (21 live calls, 5 s apart) for the baseline and original + HyDE pools on the 11 labeled queries: 24 answers cached. A reproduction check on the 5d ranks passed before any call.
- q4 and q12 refuse in both pools (4 of 4); chunk 33 was in none of their top-3 contexts. The q12 refusal is wrong because the document covers it (retrieval miss, reading).
- Quote check on `Source:` text: 34 pieces tested, 30 found in a cited chunk, 4 flagged and read by eye (single vs double quote marks in q7; a bracket splice in q11). No invented quote found. Short quotes (under 15 characters) are not tested.
- Hand-scored q3, q8 and q10 (6 answers): q3 baseline overstates an FTC allegation as settled; q10 baseline uses chunk 43; q10 original + HyDE joins two four-Ps questions; no answer invents facts. Three queries is too few to compare the pools.
- Errors table: added #11 (a missing closing quote mark shifted the quote pairing, so 2 quotes went untested and the first "28 of 32" tally had a gap). Extended the lessons line.
- Added section 5e and cell-order items 13-22 (section 8). Updated the intro and sections 1, 2, 6, 8, 9 and 10.
- Commits: `e8f0305` (answer generation), `0fbc688` (24-answer batch), `e725313` (hand scoring and quote-check fix).

**v2.4**

- Added section 5c: the extended eval set (13 queries, 11 labeled) with label decisions and exclusions (26 for q7; 43 and 47 for q10), the weak q4 label, chunk 18 for q11 labeled from a snippet only, and the chunk 21 label caveat.
- Added section 5d: four-way comparison on 11 labeled queries (baseline MRR@5 0.727, multi-query 0.636, HyDE 0.758, original + HyDE 0.818). Nothing improves Hit@5; fusion and HyDE raise Recall@10 from 0.742 to 0.88-0.92; original + HyDE's ranking lead is fragile (four of its nine first-rank results beat the runner-up by under 0.001); HyDE alone flipped order between two samples. Added the chunk 21 sensitivity check and the out-of-scope score check (q13).
- Recorded a wrong prediction: HyDE's q9 passage described the four Ps incorrectly, but HyDE still ranked a relevant chunk first.
- Errors table: added #8 (`call_with_retry` NameError), #9 (`types` shadowed by a dict) and #10 (`generate_hyde` has no cache check; fresh passages and throwaway embeddings). Extended the lessons line.
- Pruned 13 throwaway embeddings from `search_cache.json` (78 to 65 entries) and verified the 30 committed entries were unchanged.
- Proposed carrying baseline and original + HyDE into 7B (to be tested). Updated the intro and sections 1, 7, 8, 9 and 10.
- Added the cache-first `get_hyde(question)` helper to the notebook (section 8, item 11b), which closes the `generate_hyde` no-cache issue from error #10. Updated sections 1, 6, 8 and 9 to match.

**v2.3**

- Added section 5b: HyDE design, the four-way comparison (baseline, multi-query, HyDE, original + HyDE) and a reading of it. Original + HyDE has the best MRR (0.800), but by hand arithmetic its lead rests on narrow RRF margins (about 0.0003 in q2). No method fixed q4.
- Noted that HyDE cosine scores run higher than baseline scores and cannot be compared with them; a threshold still would not separate q6 from the weakest in-scope query.
- Noted the possible model-memory advantage on a public manual.
- Replaced the billing open decision with the verified free-tier limits for `gemini-3.5-flash-lite`.
- Updated the intro and sections 1, 7, 8 and 9.

**v2.2**

- Added the side-by-side diagnostic of baseline vs multi-query (no generate_content calls; search results cached in `search_cache.json`). It reproduced both earlier numbers (baseline MRR 0.600, multi-query 0.500), which confirms the local RRF matches `multi_query_retrieve`.
- Replaced the q3/q5 hypothesis with the diagnosed cause: near-tied RRF scores, not variants outranking the original's best chunk. Noted that weighting the original query would not help.
- Added the candidate-recall table (Recall@5 and @10, with and without q4) and stated that there is no evidence yet that multi-query improves the top 5.
- Added the q4 label check to section 7: kept [33] as a weak, inferred label and decided to report metrics with and without q4.
- Updated sections 1 and 9 to reflect the completed diagnostic and the dropped weighting idea.

**v2.1**

- Added the 7A.3 multi-query results (MRR 0.500 vs baseline 0.600) and the reading of them, with the q3/q5 explanation marked as a hypothesis.
- Corrected an earlier statement. The first version said the q1-q4 variants were saved and only q5/q6 were blocked. In fact none were saved, because the cell crashed before the file was written, and all six were regenerated on `gemini-3.5-flash-lite`.
- Errors table: added the 404 on the retired model, the `NameError`, and the lost-variants issue, and made the thinking-token fix specific to each model.
- Replaced the "when the quota resets" next steps with the current ones, since those steps are done.

**v2.0**

- Initial build log: plan and decisions, why FAISS, baseline evaluation and errors 1-4.