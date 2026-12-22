# Hamilton City Assistant

## Testing, Evaluation, and Engineering Results

**Project:** Hamilton City Assistant  
**Purpose:** A retrieval-augmented assistant that answers questions using official City of Hamilton website content.  
**Technology:** Python, FastAPI, PostgreSQL, pgvector, OpenAI-compatible model integration, Pydantic, pytest, Ruff, `uv`, Git.  
**Report date:** December 20, 2026

---

## 1. Executive summary

The Hamilton City Assistant was developed as a source-grounded city-information assistant. The project work progressed from API and structured-output fundamentals into retrieval, hybrid search, answer generation, citation handling, and evaluation.

The most useful measured outcomes so far are:

- **Hybrid retrieval baseline:** On a 10-query benchmark, Hit Rate was **1.000**, Recall@5 was **0.660**, and MRR was **0.778**.
- **Metadata-filtering comparison:** Hit Rate remained **1.000**; Recall@5 changed from **0.660 to 0.610**; MRR changed from **0.778 to 0.795**. Filtering did not improve overall retrieval quality, so filters were retained as optional controls rather than made mandatory.
- **Four-way retrieval strategy benchmark:** Compared semantic-only, keyword-only, hybrid RRF, and hybrid RRF with metadata filtering using the same 10 queries and top-five cutoff. Semantic-only performed best across all four reported metrics: Precision@5 **0.420**, Hit Rate **1.000**, Recall@5 **0.793**, and MRR **0.883**. This is a benchmark result, not yet a production architecture change.
- **Generated-answer citation review:** Irrelevant citations decreased from **8 of 10 (80%)** with the original prompt to **1 of 3 (33.3%)** with the updated prompt and current evaluation annotations.
- **Updated-prompt aggregate evaluation:** Citation validity **1.000**, citation coverage **0.833**, groundedness **0.778**, completeness **0.778**, and abstention accuracy **1.000** across three reviewed cases.
- **Automated test suite:** A project checkpoint reported **549 passing tests**, with Ruff lint and formatting checks passing. This is a historical checkpoint, not a claim that the current working tree has just been rerun.
- **Focused Module 5.9 tests:** The generated-review schema suite passed **12 tests** and the generated-answer evaluation-runner suite passed **6 tests**.
- **Four-way benchmark cost:** The 10-query comparison used an estimated 148 embedding tokens, with an estimated embedding cost of **$0.00000296 USD**.

These results show both improvements and trade-offs. The prompt update reduced irrelevant citations, but the new answers were less complete against the current reference annotations. The retrieval comparison also showed that semantic-only retrieval outperformed hybrid RRF on this small dataset. The evaluation exposed a URL-matching issue and a limitation in how empty-claim abstention cases are scored. Those are useful engineering findings, not results to hide.

## 2. Project scope and quality goals

The assistant is intended to answer questions about City of Hamilton services using official City of Hamilton website content, not unrestricted general-web knowledge.

The quality goals developed during the project include:

1. Retrieve relevant official source material.
2. Keep retrieved context within a defined token budget.
3. Generate answers grounded in retrieved evidence.
4. Cite only sources that support the answer.
5. Avoid inventing facts or citations.
6. Abstain when the available official information cannot verify an answer.
7. Measure retrieval and answer quality with repeatable datasets and automated tests.
8. Keep ordinary development and regression tests offline or simulated where possible, limiting paid live-model calls to intentional checkpoints.

## 3. Retrieval evaluation: baseline, metadata filtering, and strategy comparison

### 3.1 Hybrid retrieval baseline

A 10-query benchmark was used to assess retrieval quality.

| Metric | Baseline result | Meaning |
|---|---:|---|
| Hit Rate | **1.000** | At least one relevant result was retrieved for every benchmark query. |
| Recall@5 | **0.660** | On average, 66% of the relevant items were found within the top five results. |
| MRR | **0.778** | The first relevant result generally appeared near the top of the ranking. |

The retrieval implementation combined semantic and keyword search using Reciprocal Rank Fusion (RRF). A GIN index was added through a database migration to support keyword retrieval.

**Why this change was made:** Semantic search is useful for meaning-based matches, while keyword search can catch exact service names, phrases, and terminology. Combining their rankings aims to reduce the weaknesses of relying on either retrieval method alone.

**How it helped:** It established a measurable retrieval baseline and provided a repeatable way to assess later retrieval changes. The reported metrics are benchmark-specific; they should not be presented as universal accuracy.

### 3.2 Metadata-filtering experiment

Optional metadata filters were evaluated against the same retrieval baseline.

| Metric | Hybrid baseline | With metadata filtering | Change |
|---|---:|---:|---:|
| Hit Rate | 1.000 | 1.000 | No change |
| Recall@5 | 0.660 | 0.610 | -0.050 |
| MRR | 0.778 | 0.795 | +0.017 |

**Why this change was tested:** Filters such as content category or source URL can narrow the search space and potentially improve relevance for constrained questions.

**What the results showed:** Filtering did not improve every metric. Hit Rate stayed the same, Recall@5 declined, and MRR improved slightly.

**Engineering decision:** Keep metadata filters optional. Do not force them on every query when the benchmark does not show a consistent improvement. This is an example of using measured results rather than assuming a more complex retrieval pipeline is automatically better.

### 3.3 Four-way retrieval strategy comparison

After establishing the hybrid retrieval baseline and evaluating optional metadata filtering, a broader experiment compared four retrieval strategies:

1. Semantic-only retrieval.
2. Keyword-only retrieval.
3. Hybrid retrieval using Reciprocal Rank Fusion (RRF).
4. Hybrid RRF with category-based metadata filtering.

#### Benchmark design

The experiment used the same 10 manually evaluated questions and ground-truth relevant chunk IDs from the existing retrieval evaluation dataset.

All strategies used:

- The same PostgreSQL document and embedding data.
- The same top-five evaluation cutoff.
- A candidate limit of 20 for retrieval.
- The same relevance judgments for each question.

One embedding was generated per question and reused for semantic-only and both hybrid strategies. Keyword-only retrieval did not require an embedding.

The benchmark used `text-embedding-3-small`. It generated 10 embeddings using approximately 148 estimated tokens, with an estimated embedding cost of **$0.00000296 USD**. The benchmark performed read-only retrieval queries and did not modify database records.

#### Overall results

| Strategy | Precision@5 | Hit Rate | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| Semantic-only | **0.420** | **1.000** | **0.793** | **0.883** |
| Keyword-only | 0.220 | 0.900 | 0.457 | 0.558 |
| Hybrid RRF | 0.300 | 1.000 | 0.660 | 0.778 |
| Hybrid RRF + metadata filters | 0.280 | 1.000 | 0.610 | 0.795 |

#### Interpretation

**Semantic-only retrieval performed best across all four reported metrics in this 10-query dataset.**

- **Precision@5:** Semantic-only achieved 0.420, indicating that it returned a greater proportion of relevant results in its top-five rankings.
- **Hit Rate:** Semantic-only and both hybrid approaches achieved 1.000, meaning every benchmark question returned at least one relevant result. Keyword-only achieved 0.900.
- **Recall@5:** Semantic-only achieved 0.793, compared with 0.660 for hybrid RRF and 0.610 for filtered hybrid retrieval.
- **MRR:** Semantic-only achieved 0.883, indicating that relevant results generally appeared earlier in its rankings.

Keyword-only retrieval performed worst overall. Although exact-term matching can be useful, it did not retrieve as many relevant chunks as semantic search in this dataset.

#### Individual query observations

The per-question results provided additional insight:

- **Water billing:** Semantic-only retrieved all five relevant chunks, while hybrid RRF retrieved one.
- **Property taxes:** Semantic-only retrieved all three relevant chunks, while hybrid RRF retrieved two.
- **Affordable housing:** Semantic-only retrieved three of five relevant chunks, compared with two for hybrid RRF.
- **Pet adoption:** Semantic-only retrieved both relevant chunks, while filtered hybrid retrieved one.
- **Recreation memberships:** Semantic-only retrieved the relevant chunk, while keyword-only failed to retrieve it.
- **Garbage collection and building permits:** All strategies had incomplete recall, identifying opportunities for further retrieval investigation.

#### Why semantic-only outperformed hybrid retrieval

The results suggest that adding keyword rankings through RRF did not consistently improve the semantic ranking. In several questions, semantic-only retrieved more relevant chunks than the fused ranking.

One possible explanation is that keyword retrieval introduced candidates that displaced relevant semantic results within the limited top-five result window.

This is a hypothesis to investigate, not a confirmed explanation. The RRF implementation and its ranking behavior should be reviewed before changing weights or retrieval architecture.

#### Engineering decision

The experiment demonstrated that the more complex hybrid approach was not automatically the strongest performer on this evaluation dataset.

The current decisions are:

1. Keep hybrid RRF as the existing production retrieval implementation while investigating the performance difference.
2. Keep semantic-only and keyword-only as benchmark strategies rather than introducing them as production modes.
3. Retain metadata filters as optional controls because they did not consistently improve retrieval quality.
4. Use the semantic-only result as a benchmark reference for future retrieval improvements.
5. Expand the evaluation dataset before making a production architecture change.

**Important limitation:** The comparison used only 10 questions. The results are useful for identifying retrieval behavior and guiding engineering decisions, but they do not establish that semantic-only retrieval will outperform hybrid retrieval across every type of Hamilton City question.

## 4. Answer-generation pipeline and automated checks

The answer-generation work added and tested the components needed to turn retrieved evidence into a controlled response:

- Formatting retrieved evidence with source labels.
- Managing the context window with a token budget.
- Generating answers from the supplied evidence.
- Returning source citations with API responses.
- Supporting streaming responses.
- Returning a no-evidence response when the retrieved material cannot support an answer.
- Testing citation selection and context-budget behavior.

A citation-selection helper was added so that the API returns only source labels actually cited by the generated answer, rather than every source that happened to be retrieved.

**Why this change was made:** Returning all retrieved sources can make an answer look well-supported even when some sources do not support the answer. Separating retrieved evidence from cited evidence makes the citation list more meaningful.

**Important distinction:** Filtering the returned citation list does not, by itself, prove that each citation supports the sentence beside it. That requires answer-level evaluation, which was added later.

A context-budget regression test also verified that evidence excluded by the context budget was not returned as a citation. The test used a deliberately constrained budget to exercise the exclusion path.

## 5. Answer-quality evaluation

The answer-quality evaluator introduced deterministic checks for:

| Evaluation dimension | What it checks |
|---|---|
| Groundedness | Whether reviewed answer claims are supported by the reference evidence. |
| Citation validity | Whether citations point to allowed official Hamilton sources. |
| Citation coverage | Whether supported claims have supporting citations. |
| Completeness | Whether the answer covers the expected claims. |
| Abstention correctness | Whether the assistant abstains when the question cannot be answered from available evidence. |

The initial Module 5.8 evaluator was tested against manually reviewed reference answers. It did **not** yet evaluate answers freshly generated by the model. Module 5.9 extended the workflow to capture generated answers and evaluate them separately.

This distinction matters in an interview: a deterministic evaluator can reliably score a reviewed answer set, but that does not automatically establish the quality of every newly generated model response.

## 6. End-to-end generated-answer evaluation

### 6.1 Test design

Three generated-answer cases were reviewed:

1. Garbage and recycling curb-placement timing.
2. Contact information for missed recycling collection.
3. A question asking for Hamilton's exact population on January 1, 2050, where the expected behavior was to abstain because the information could not be verified.

The generated answers, status, citations, and review annotations were stored in JSON so that the evaluation could be repeated without making another model call.

The first generated-answer run used the original prompt. A later run used updated prompt templates with explicit citation rules. The updated-prompt run was intentionally limited to three live calls. Routine tests remained simulated or offline.

### 6.2 Original prompt: generated-answer evaluation

| Case | Groundedness | Citation validity | Citation coverage | Completeness | Irrelevant citations |
|---|---:|---:|---:|---:|---:|
| Garbage timing | 1.000 | 1.000 | 0.500 | 1.000 | 0/1 |
| Missed recycling | 1.000 | 1.000 | 1.000 | 1.000 | 3/4 |
| Population in 2050 | 1.000* | 1.000 | 1.000* | 1.000* | 5/5 |
| **Aggregate** | **1.000** | **1.000** | **0.833** | **1.000** | **8/10** |

Abstention accuracy was **1.000** in the original aggregate report.

\* The population case had no expected claims. The evaluator's 1.000 scores for claim-based metrics are vacuous results for an empty claim set; they should not be interpreted as evidence that the answer demonstrated perfect groundedness or completeness.

**What the original run exposed:**

- The garbage answer was factually supported, but only one of its two expected claims was covered by a citation.
- The missed-recycling answer included four citations, but three were irrelevant to the contact question.
- The population answer correctly said the exact future population could not be verified, but it attached five irrelevant citations.
- Official-domain validity alone was not enough: a citation can be on the official City website and still be irrelevant to the answer.

### 6.3 Prompt change: explicit citation instructions

The prompt templates were updated to instruct the model to:

- Cite factual statements using the exact source labels supplied in retrieved evidence.
- Place citations immediately after the sentence they support.
- Cite only sources that directly support the statement.
- Never invent, modify, or guess a source label.
- Avoid attaching irrelevant citations when no source supports the answer.

The answer-generation code was also changed to return only the source labels actually cited in the answer.

**Why this change was made:** The first generated-answer review showed that the model could return multiple official sources that were not relevant to the question. The goal was to improve citation precision and make source attribution more trustworthy.

### 6.4 Updated prompt: generated-answer evaluation

| Case | Groundedness | Citation validity | Citation coverage | Completeness | Irrelevant citations |
|---|---:|---:|---:|---:|---:|
| Garbage timing | 1.000 | 1.000 | 0.500 | 1.000 | 1/2 |
| Missed recycling | 0.333 | 1.000 | 1.000 | 0.333 | 0/1 |
| Population in 2050 | 1.000* | 1.000 | 1.000* | 1.000* | 0/0 |
| **Aggregate** | **0.778** | **1.000** | **0.833** | **0.778** | **1/3** |

Abstention accuracy was **1.000** in the updated-prompt aggregate report.

\* The population case again had no expected claims. The 1.000 claim-based scores are not meaningful for that case.

### 6.5 Before-and-after comparison

| Metric | Original prompt | Updated prompt | Interpretation |
|---|---:|---:|---|
| Groundedness | 1.000 | 0.778 | Lower under the current annotation scheme; review the missing expected recycling claims and empty-claim scoring. |
| Citation validity | 1.000 | 1.000 | All returned citations passed the official-domain validity check. |
| Citation coverage | 0.833 | 0.833 | No aggregate change. |
| Completeness | 1.000 | 0.778 | The updated recycling answer omitted two claims expected by the current review dataset. |
| Abstention accuracy | 1.000 | 1.000 | Both runs were judged correct on abstention. |
| Irrelevant citations | **8/10 (80%)** | **1/3 (33.3%)** | A reduction of 46.7 percentage points in the observed irrelevant-citation rate. |

**Main measured improvement:** Irrelevant citations fell from 8 of 10 to 1 of 3. That is a meaningful improvement in this small reviewed sample.

**Trade-off:** The updated recycling answer gave the phone number but omitted the provider-management and email details represented in the expected-claim annotations. The completeness score therefore fell. The question wording and the scope of the expected claims should be reviewed before concluding that every omitted detail was necessary to answer the user's question.

**Citation issue still requiring attention:** In the updated garbage answer, the evaluator reports 1 irrelevant citation out of 2 and citation coverage of 0.500. The answer cited two sources, but the current review/evaluator matching does not recognize both expected claim-to-source relationships. One possible cause is URL identity: the reviewed expected source uses `https://www.hamilton.ca/home-neighbourhood/garbage-recycling/garbage`, while the generated citation uses `https://www.hamilton.ca/home-neighbourhood/garbage-recycling/garbage-bulk-items/garbage`. Verify the actual source content and URL equivalence before changing the annotations. Do not simply mark the citation relevant to make the score improve.

### 6.6 Evaluation limitations and next fixes

The three-case evaluation is a small diagnostic sample, not a statistically conclusive benchmark. The original and updated runs also produced different answers, so the aggregate comparison should be treated as directional evidence.

The current evaluator has two known limitations to address:

1. **Empty expected-claim sets:** It currently reports 1.000 for some metrics when a case has no expected claims. The report should show N/A for claim-based metrics in that case and exclude N/A values from those aggregate averages.
2. **Citation relevance and URL matching:** The garbage case shows that source identity and claim-level relevance need careful handling. URL variants should only be treated as equivalent when the source content or canonical URL has been verified.

A further evaluation improvement is to distinguish claims required to answer the question from optional supplementary details. This will make completeness scores more representative of the user's actual request.

## 7. Automated test coverage and quality gates

The following test results are explicitly recorded in the project work history:

| Test area | Recorded result | What it verifies |
|---|---:|---|
| Retry behavior | **4/4 passed** | Retry logic, including handling of `Retry-After`. |
| Generated-answer review schema | **12/12 passed** | JSON loading, Pydantic validation, unique IDs, annotation consistency, and citation-label validation. |
| Generated-answer evaluation runner | **6/6 passed** | Per-case evaluation, dataset evaluation, empty-dataset rejection, and report output. |
| Full project test suite checkpoint | **549 passed** | Broad project regression suite at the recorded checkpoint. |
| Ruff lint check | **Passed** | Static lint checks at the recorded checkpoint. |
| Ruff format check | **Passed** | Formatting checks at the recorded checkpoint. |
| Four-way retrieval strategy benchmark tests | **20/20 passed** | Strategy evaluation, embedding reuse, filter behavior, validation, and comparison report output. |

The 549-test result was recorded after the answer-generation and citation-selection changes. The focused 12-test and 6-test suites and the 20-test retrieval benchmark suite were added and run later. Do not add these focused counts to 549 unless a fresh full-suite run confirms the current total; they may already be included in a later full-suite count.

Other recorded test work includes:

- Pydantic structured-output schema validation.
- API error and timeout handling.
- Interactive conversation history.
- Tool-calling and simulated City website search behavior.
- Context-budget and evidence-exclusion behavior.
- API response and streaming citation behavior.
- Retrieval and metadata-filtering benchmark runs.
- Four-way retrieval strategy comparison.
- Answer-evaluation dataset loading and scoring.
- End-to-end generated-answer run serialization and reporting.

Exact historical test counts for every earlier module were not available in the project notes used to prepare this report. They are intentionally not invented.

## 8. Engineering decisions and lessons

### Measure before adding complexity

The metadata-filtering experiment did not produce a consistent improvement. Keeping filters optional avoided adding complexity without evidence of a general benefit.

### Compare retrieval strategies rather than assuming complexity improves quality

The four-way retrieval experiment showed that semantic-only retrieval outperformed hybrid RRF on the current 10-query dataset. This reinforced the importance of evaluating additional retrieval components rather than assuming that combining more techniques will always improve results.

The production implementation was not changed immediately because the benchmark is relatively small. The result was documented as a baseline for future optimization.

### Separate retrieval from answer quality

A retriever can find relevant documents while the model still produces an incomplete answer or attaches irrelevant citations. Retrieval metrics and answer-quality metrics therefore need separate evaluation.

### Separate official-domain validity from relevance

A citation can point to a legitimate Hamilton.ca page and still fail to support the claim. Citation validity and citation relevance are different checks.

### Evaluate abstention explicitly

The population question tested whether the assistant would avoid inventing a precise future figure. Correctly communicating that the information could not be verified is a desired behavior, not a failed answer.

### Make evaluation repeatable and cost-aware

Generated answers and human review annotations were saved to JSON. The evaluator can rerun against those saved results without spending additional model tokens. Live calls were limited to intentional checkpoints; ordinary tests use simulated providers.

### Treat evaluation failures as engineering work

The updated prompt improved citation precision in the observed sample but exposed a completeness trade-off and a URL-matching issue. The next step is to improve the evaluator and review criteria, not to tune the prompt solely to maximize a score.

## 9. Resume-ready statements

Use only the statements that match the final, verified state of the repository. These are defensible formulations based on the recorded results.

### Project description

**Hamilton City Assistant | Python, FastAPI, PostgreSQL, pgvector, RAG**

Built a retrieval-augmented assistant for City of Hamilton information using official municipal website content, combining semantic and keyword retrieval, evidence-grounded answer generation, source citations, and automated quality evaluation.

### Achievement bullets

- Implemented hybrid semantic and keyword retrieval with Reciprocal Rank Fusion; established a 10-query benchmark achieving **1.00 Hit Rate, 0.66 Recall@5, and 0.778 MRR**.
- Compared four retrieval strategies on a shared 10-query benchmark; semantic-only achieved **0.793 Recall@5 and 0.883 MRR**, outperforming hybrid RRF on this dataset.
- Evaluated metadata-based retrieval filters against a measured baseline and retained them as optional controls after results showed no consistent improvement across retrieval metrics.
- Developed a grounded answer-generation pipeline with token-budgeted context, official-source citations, streaming/API support, and no-evidence handling.
- Built an automated answer-quality evaluation framework measuring groundedness, citation validity, citation coverage, completeness, and abstention correctness.
- Improved citation precision in a three-case generated-answer review: irrelevant citations decreased from **8/10 to 1/3** after adding explicit source-selection and citation instructions to the prompt.
- Added schema and evaluation-runner regression tests, including **12 review-schema tests and 6 generated-answer evaluation tests**; a recorded project checkpoint passed **549 tests** with Ruff checks passing.

### Shorter version for a one-page resume

- Built a Python/FastAPI RAG assistant over official City of Hamilton content using PostgreSQL/pgvector and hybrid semantic-keyword retrieval; achieved **1.00 Hit Rate and 0.778 MRR** on a 10-query benchmark.
- Compared semantic, keyword, and hybrid retrieval strategies; semantic-only achieved **0.793 Recall@5 and 0.883 MRR** on the same 10-query dataset.
- Implemented grounded answer generation, token-budget controls, source citations, abstention handling, and automated evaluation; reduced irrelevant citations from **80% to 33.3%** in a three-case prompt comparison.
- Added repeatable pytest coverage for retrieval, API behavior, citation validation, and answer-quality evaluation; recorded **549 passing tests** at a project checkpoint.

**Resume accuracy note:** The retrieval comparison is based on 10 queries and should be described as a benchmark result, not a production-wide performance claim. The citation reduction is based on only three reviewed generated-answer cases and should be described as a small evaluation sample, not a production-wide improvement. The 549 count is a recorded checkpoint, not necessarily the current test count. Re-run the complete suite before publishing a final resume or portfolio claim.

## 10. Interview explanation

### "What problem were you solving?"

The assistant needed to answer City of Hamilton questions using official municipal information. Returning a plausible answer was not enough. It also needed to retrieve the right source, avoid unsupported claims, cite the source that actually supported the answer, and abstain when the information was unavailable.

### "Why did you implement hybrid retrieval?"

Semantic retrieval handles questions phrased differently from the source content, while keyword retrieval helps with exact terms and service names. I combined the two with Reciprocal Rank Fusion and measured the result on a 10-query benchmark. The baseline achieved a 1.00 Hit Rate, 0.66 Recall@5, and 0.778 MRR.

### "Why did semantic-only outperform your hybrid retrieval implementation?"

I compared semantic-only, keyword-only, hybrid RRF, and hybrid RRF with metadata filtering using the same 10 evaluation questions.

Semantic-only achieved 0.793 Recall@5 and 0.883 MRR, compared with 0.660 Recall@5 and 0.778 MRR for hybrid RRF.

The results suggested that keyword candidates sometimes displaced relevant semantic results during fusion. I kept hybrid retrieval as the production implementation while investigating the ranking behavior. I did not change the architecture based on only 10 questions.

### "Why didn't you make metadata filtering mandatory?"

I tested it rather than assuming it would help. Hit Rate stayed at 1.00, but Recall@5 fell from 0.66 to 0.61 while MRR improved slightly from 0.778 to 0.795. Since the results were mixed, I kept filtering optional.

### "How did you improve citations?"

My first generated-answer review showed that the model sometimes attached several official City links even when they did not support the answer. I updated the prompt to require exact source labels, sentence-level citations, and citations only for directly supporting sources. I also filtered the API citation list to sources actually cited in the answer. In the small three-case review, irrelevant citations decreased from 8/10 to 1/3.

### "Did the prompt change solve everything?"

No. The updated recycling answer was more selective but omitted details expected by the review annotations, so completeness fell. The garbage case also exposed a source-URL matching issue. I treat those as evaluation findings and follow-up work rather than claiming the prompt is perfect.

### "How did you test abstention?"

I included a question asking for an exact future population figure that could not be verified from the available City content. The assistant responded that the exact figure could not be verified and did not invent a number. I recorded a human-reviewed abstention label because the generated runner's original exact-string abstention flag did not recognize every valid abstention phrasing.

### "How do you know the evaluation is reliable?"

I use deterministic review datasets and automated tests, but I also recognize their limitations. Human-reviewed claim annotations are needed to assess whether statements are supported. Official-domain validation alone is not enough to establish citation relevance. I also identified that empty-claim cases should be reported as N/A instead of receiving perfect-looking scores.

## 11. Next steps before calling Module 5.9 complete

- Update the evaluator to report N/A for claim-based metrics when there are no expected claims and exclude those cases from aggregate averages.
- Verify the garbage source URL variant and correct claim-to-citation matching only after checking the source content.
- Review the missed-recycling expected claims so completeness reflects what the question actually requires.
- Inspect the RRF implementation to understand why fusion underperformed semantic-only retrieval in the current benchmark.
- Expand the retrieval evaluation dataset with additional representative City of Hamilton questions.
- Re-evaluate retrieval strategies before making production architecture changes.
- Run the full pytest suite and Ruff lint/format checks again.
- Run the offline regression benchmark against the reviewed datasets.
- Record the final test count and final evaluation results in this report.
- Commit the completed Module 5.9 work. The project plan is to wait until Module 5.9 is complete before pushing.

---

## 12. Metrics glossary

- **Hit Rate:** Fraction of queries for which at least one relevant document was retrieved.
- **Precision@5:** Fraction of the top five retrieved results that are relevant, averaged across benchmark queries.
- **Recall@5:** Fraction of all known relevant documents retrieved within the top five results.
- **MRR (Mean Reciprocal Rank):** Average reciprocal rank of the first relevant result; higher means relevant results tend to appear earlier.
- **Groundedness:** Fraction of reviewed answer claims judged supported by evidence.
- **Citation validity:** Fraction of citations passing the allowed official-domain validation.
- **Citation coverage:** Fraction of supported claims that have an associated supporting citation.
- **Completeness:** Fraction of expected claims covered by the answer.
- **Abstention accuracy:** Whether the assistant correctly abstains when the reviewed case requires abstention.
- **Irrelevant citation rate:** Citations judged irrelevant divided by all generated citations in the reviewed cases.

**Reporting principle:** Always state the benchmark size and evaluation scope beside a metric. A small reviewed sample is useful for debugging and comparing iterations, but it is not a substitute for a larger representative evaluation.


##  LangChain Chunking Comparison

**Experiment:** Custom Chunker vs. LangChain RecursiveCharacterTextSplitter  
**Date:** December 20, 2026  
**Dataset:** 120 processed City of Hamilton website documents  
**Purpose:** Evaluate whether LangChain's recursive text-splitting implementation offers measurable advantages over the existing custom chunker.

### 1. Experiment Configuration

Both implementations processed the same 120 locally stored documents.

| Configuration | Value |
|---|---|
| Source documents | 120 |
| Maximum chunk size | 1,200 characters |
| Configured overlap | 150 characters |
| Custom implementation | `hamilton_assistant.ingestion.chunker.chunk_text` |
| LangChain implementation | `RecursiveCharacterTextSplitter` |
| LangChain package | `langchain-text-splitters==1.2.0` |
| Length function | Python `len()` |
| LangChain start index | Enabled |
| Processing input | Local processed corpus |
| External API calls | None |
| Database writes | None |

LangChain separator priority:

1. Paragraph boundary (`\n\n`)
2. Line boundary (`\n`)
3. Sentence boundary (`. `)
4. Word boundary (` `)
5. Character boundary (`""`)

The existing custom implementation uses paragraph, sentence, whitespace, and hard-split boundary selection. It also adjusts subsequent chunk positions to maintain overlap near the configured target.

### 2. Quantitative Results

Both implementations successfully processed all 120 source documents.

| Metric | Custom Chunker | LangChain |
|---|---:|---:|
| Source documents | 120 | 120 |
| Total chunks generated | 756 | 743 |
| Average chunks per source | 6.30 | 6.19 |
| Minimum chunk size | 210 | 33 |
| Average chunk size | 1,048.32 | 1,000.95 |
| Median chunk size | 1,122 | 1,113 |
| Maximum chunk size | 1,199 | 1,200 |
| Average actual overlap | 145.74 | 69.41 |
| Maximum actual overlap | 149 | 150 |
| Processing time | 0.0120 seconds | 0.0207 seconds |

### 3. Key Observations

**Chunk generation**

The custom implementation generated 756 chunks, while LangChain generated 743. LangChain produced 13 fewer chunks, approximately 1.72% fewer than the custom implementation.

**Chunk size distribution**

The custom chunker produced an average chunk size of 1,048.32 characters, compared with 1,000.95 characters for LangChain.

The smallest custom chunk contained 210 characters, while LangChain generated a minimum chunk of 33 characters. This indicates that the recursive splitting strategy can produce substantially smaller fragments depending on separator boundaries.

**Overlap consistency**

Although both implementations were configured with 150 characters of overlap, their measured average overlap differed.

- Custom chunker: 145.74 characters.
- LangChain: 69.41 characters.

The custom implementation maintained overlap much closer to its configured target. LangChain's recursive separator-based splitting resulted in lower actual overlap.

**Processing performance**

The custom implementation completed in 0.0120 seconds, while LangChain completed in 0.0207 seconds.

The custom implementation was faster in this execution. However, both execution times were extremely low, and this small single-run experiment is insufficient to establish a general performance advantage.

### 4. Automated Test Coverage

The following automated tests were implemented for the LangChain splitter:

| Test | Expected behaviour | Result |
|---|---|---|
| Long document splitting | Splits documents into chunks within configured size | Passed |
| Source metadata preservation | Retains source ID, URL, title, and category | Passed |
| Chunk indexing | Adds sequential chunk index and total chunk count | Passed |
| Start index metadata | Records the original character position | Passed |
| Short document handling | Keeps short documents as one chunk | Passed |
| Empty document list | Returns an empty list | Passed |
| Invalid chunk size | Rejects zero and negative values | Passed |
| Invalid overlap | Rejects negative overlap and overlap greater than or equal to chunk size | Passed |
| Full corpus processing | Successfully splits all 120 source documents | Passed |
| Chunk size validation | Ensures every generated chunk is at most 1,200 characters | Passed |
| Source coverage | Ensures all source IDs remain represented | Passed |

**Automated test result:** All 11 test cases passed, including parameterized configuration validation.

The document loader tests also passed, confirming that the LangChain implementation receives the complete local corpus with the required source metadata.

### 5. Implementation and Isolation

The experiment was implemented separately from the existing production ingestion code.

Files added:

- `src/hamilton_assistant/backends/langchain/document_splitter.py`
- `tests/backends/langchain/test_document_splitter.py`
- `experiments/langchain/ingestion/compare_chunkers.py`

The comparison reused:

- Existing local processed documents.
- Existing custom chunking implementation.
- New LangChain document splitter.

No production chunker code was modified. No external website crawling, embedding API requests, or database writes were performed.

The experiment used a separate Python 3.13.7 environment to avoid changing the main project's Python 3.15 environment.

### 6. Conclusion

The existing custom chunker performed better against the measured characteristics in this experiment.

It produced more consistent overlap, larger average chunks, and fewer extremely small fragments. Its measured execution time was also lower.

LangChain's `RecursiveCharacterTextSplitter` remains a viable alternative, but the current measurements do not demonstrate a practical advantage over the existing implementation.

**Decision:** Retain the custom chunker as the production baseline. Keep the LangChain splitter as an experimental alternative for subsequent retrieval and answer-quality evaluation.

Importantly, this experiment evaluates chunk generation characteristics only. It does not establish which implementation produces better retrieval relevance, answer accuracy, or overall RAG performance. Those questions require downstream retrieval and answer evaluation using comparable datasets and metrics.

## LangChain Embedding Integration

### Objective

Evaluate LangChain's OpenAI embedding integration while preserving compatibility with the existing Hamilton City Assistant embedding interface.

### Implementation

Created `src/hamilton_assistant/backends/langchain/embeddings.py` with a `LangChainEmbeddingProvider` implementation.

The adapter uses:
- LangChain `OpenAIEmbeddings`.
- `text-embedding-3-small` as the default model.
- 1536-dimensional vectors by default.
- Configurable batch processing.
- The existing project's `EmbeddingResult` data structure.
- The existing `EmbeddingCostEstimator` and `tiktoken` tokenizer.

### Compatibility

The original application expects embedding providers to return `EmbeddingResult` objects rather than raw vectors.

The LangChain adapter converts its returned vectors into `EmbeddingResult` instances. This preserves compatibility with the existing provider contract without modifying production ingestion, retrieval, or repository implementations.

Token counts are calculated locally using `tiktoken` and represent estimates, not provider-reported API usage.

### Testing

The LangChain embedding test suite passed.

Coverage includes:
- Configuration validation.
- API client initialization.
- Mocked embedding generation.
- Empty input and invalid text handling.
- Configurable batching.
- Vector dimension validation.
- Response count validation.
- `EmbeddingResult` compatibility.
- Token-count estimation.
- Unsupported model handling.

The existing production embedding test suite also passed.

No live OpenAI API requests were made.

### Architectural Decision

The existing custom embedding provider remains the production baseline.

The LangChain implementation is isolated under `backends/langchain/`. It does not write to the production embedding repository or database.

The shared embedding result contract provides a potential integration path for future backend selection without coupling the application to LangChain-specific return types.

### Limitations

This step validates adapter behavior and interface compatibility. It does not establish that LangChain produces identical vectors, better retrieval quality, lower latency, or lower actual API costs.

Those comparisons require separate controlled evaluation.

## LangChain vs. Custom Retrieval Evaluation

### 1. Objective

The objective of this experiment was to compare the existing custom hybrid retrieval implementation with LangChain's vector-only retrieval implementation using the same City of Hamilton knowledge base and evaluation queries.

The comparison was conducted independently of the production application. The existing custom retrieval pipeline remained unchanged.

### 2. Evaluation Environment

| Component | Configuration |
|---|---|
| Custom retrieval | Semantic + keyword search + Reciprocal Rank Fusion |
| LangChain retrieval | Vector similarity search |
| Embedding model | `text-embedding-3-small` |
| Embedding dimensions | 1536 |
| Source documents | 120 |
| LangChain chunks | 743 |
| Evaluation queries | 10 |
| Unique relevant source documents | 18 |
| Candidate chunks per retriever | Up to 20 |
| Evaluation cutoff | Top 5 unique sources |
| Vector database | PostgreSQL 17 + pgvector |
| LangChain database | `hamilton_langchain_experiment` |
| Production database modified | No |

Both retrieval systems received identical query embeddings. This ensured that differences in embedding generation did not influence the comparison.

Each system retrieved up to 20 candidate chunks. Results were deduplicated by source document before calculating metrics against the top five unique sources.

### 3. Evaluation Results

| Metric | Custom Hybrid Retrieval | LangChain Vector Retrieval |
|---|---:|---:|
| Queries evaluated | 10 | 10 |
| Hit Rate | 1.0000 | 1.0000 |
| Precision@5 | 0.3600 | 0.3600 |
| Recall@5 | 1.0000 | 1.0000 |
| Mean Reciprocal Rank (MRR) | 1.0000 | 1.0000 |

### 4. Results Interpretation

Both implementations achieved identical aggregate retrieval metrics across all ten evaluation queries.

**Hit Rate: 1.0000**

Both systems retrieved at least one relevant source for every evaluation query.

**Recall@5: 1.0000**

Both systems successfully retrieved all known relevant sources within the top five unique source results for every query.

**Precision@5: 0.3600**

On average, 36% of the top-five unique source positions were relevant to the corresponding query. This indicates that both systems also returned non-relevant sources.

**Mean Reciprocal Rank: 1.0000**

The first retrieved unique source was relevant for every evaluation query.

### 5. API Usage and Cost

The benchmark generated all ten query embeddings in a single OpenAI API request.

| Item | Result |
|---|---:|
| Embedding model | `text-embedding-3-small` |
| Queries embedded | 10 |
| API requests | 1 |
| Actual reported input tokens | 148 |
| Estimated cost | $0.00000296 USD |

No chat completion or generation API calls were made during this experiment.

### 6. Architectural and Operational Findings

- The custom hybrid retrieval implementation and LangChain vector retrieval achieved identical results on the current evaluation dataset.
- LangChain provides an alternative vector-store integration using PostgreSQL and pgvector.
- The existing custom implementation retains hybrid semantic and keyword retrieval with Reciprocal Rank Fusion.
- The LangChain experiment was isolated from the production database and application services.
- Both retrieval systems used the same embedding model, dimensions, query vectors, and source-level evaluation methodology.
- The experiment did not require re-crawling the City of Hamilton website or modifying production ingestion data.
- Automated tests for the LangChain backend and experiment components passed.

### 7. Limitations

The results should be interpreted within the scope of this experiment.

- The evaluation dataset contains only ten queries.
- Relevant sources were derived from the existing retrieval evaluation dataset and mapped to source-document identities.
- The evaluation measures retrieval relevance, not generated answer accuracy.
- Latency, throughput, concurrency, operational complexity, and scalability were not benchmarked.
- The results do not establish that the two retrieval approaches are equivalent across all possible queries.
- Precision@5 indicates room for improvement in filtering irrelevant retrieved sources.

### 8. Conclusion and Recommendation

The experiment demonstrated that LangChain vector retrieval can achieve the same measured retrieval performance as the existing custom hybrid retrieval implementation on the current evaluation dataset.

However, it did not demonstrate a measurable retrieval-quality improvement over the custom implementation.

**Recommendation:** Retain the custom hybrid retrieval implementation as the production baseline.

LangChain remains a useful experimental alternative for vector-store integration and future development. Replacing the existing custom retrieval architecture is not justified by the current evaluation results.

The experiment was completed without modifying the production retrieval pipeline or production database.

**Final status: PASSED.**

Official City of Hamilton website

120 configured sources

Ingestion pipeline

Fetcher → Extractor → Storage → Chunker → Embeddings

PostgreSQL + pgvector

Documents, chunks, embeddings, keyword indexes

Retrieval

Semantic search + keyword search + hybrid ranking + metadata filtering

Answer generation

Context construction → Prompt registry → LLM → Citations

FastAPI application

Chat, streaming, persistence, quotas


# Hamilton City Assistant: Expanded Knowledge Base and Ingestion Report

**Report date:** December 22, 2026  
**Project:** Hamilton City Assistant (The Hammer)  
**Source scope:** Official City of Hamilton website (`hamilton.ca`)

## 1. Executive Summary

The Hamilton City Assistant knowledge base was significantly expanded through a controlled sitemap-based source discovery and ingestion process.

The original source inventory contained 835 URLs. An additional 693 URLs were reviewed, approved, categorized, and added to the ingestion configuration.

The resulting inventory contains **1,528 configured sources**, of which **1,514 were successfully ingested and are active**.

All 13,464 document chunks now have corresponding vector embeddings generated using OpenAI's `text-embedding-3-small` model.

The expanded knowledge base covers 25 municipal service categories, providing broader coverage of City information, including planning, public health, transportation, government, recreation, housing, business, and community services.

## 2. Source Discovery and Ingestion

| Metric | Result |
|---|---:|
| Original source inventory | 835 |
| Newly reviewed and approved sources | 693 |
| Total configured source URLs | 1,528 |
| Successfully ingested original sources | 832 |
| Successfully ingested new sources | 682 |
| Total active documents | **1,514** |
| Total unsuccessful sources | 14 |
| Active source categories | 25 |

### Ingestion breakdown

**Original inventory**
- 835 sources were configured.
- 832 were successfully ingested.
- 3 failed because of HTTP request timeouts.

**Expanded inventory**
- 693 additional sources were approved.
- 682 were successfully ingested.
- 11 failed with HTTP 403 Forbidden responses.

The unsuccessful sources were not retried. This avoided unnecessary repeated requests to pages that were inaccessible during ingestion.

The ingestion process used the existing application ingestion pipeline rather than introducing a separate crawler or ingestion implementation.

## 3. Source Discovery Methodology

The expansion followed a controlled discovery process:

1. Retrieved the official City of Hamilton sitemap.
2. Identified 5,119 unique sitemap URLs across three sitemap pages.
3. Compared the sitemap inventory against the existing 835 configured sources.
4. Identified 4,284 URLs not present in the original inventory.
5. Excluded 3,535 URLs that were outside the intended scope.
6. Reviewed the remaining 749 candidates.
7. Approved 693 additional sources and excluded 56.
8. Assigned categories and metadata before adding the approved sources to the existing configuration.

The project continued to prioritize official City of Hamilton website content. Broad crawling and unrelated third-party sources were not introduced.

## 4. Knowledge Base Category Distribution

The active knowledge base contains 1,514 documents distributed across 25 categories.

| Category | Documents | Chunks |
|---|---:|---:|
| Planning | 186 | 1,495 |
| Public health | 159 | 1,421 |
| Getting around | 130 | 691 |
| City government | 126 | 2,233 |
| Recreation | 94 | 913 |
| Business | 87 | 691 |
| Parks | 67 | 296 |
| Home and property | 64 | 500 |
| Water and wastewater | 62 | 506 |
| Housing | 57 | 485 |
| Emergency services | 46 | 300 |
| Environment | 45 | 568 |
| Events | 40 | 139 |
| Arts and culture | 39 | 421 |
| Transit | 38 | 336 |
| CityHousing | 35 | 241 |
| Waste and recycling | 35 | 183 |
| Animals and pets | 33 | 194 |
| Construction permits | 29 | 357 |
| Community services | 28 | 213 |
| Property taxes | 28 | 257 |
| Early years | 26 | 349 |
| Financial supports | 26 | 469 |
| Cemetery services | 23 | 141 |
| Accessibility and inclusion | 11 | 65 |
| **Total** | **1,514** | **13,464** |

Category information is maintained in the `source_metadata` JSONB field of the `source_documents` table.

The distribution demonstrates that the knowledge base extends beyond the original core service areas into broader municipal information.

## 5. Document Processing and Vector Embeddings

The ingestion pipeline converts source documents into smaller document chunks suitable for retrieval.

| Metric | Result |
|---|---:|
| Active source documents | 1,514 |
| Total document chunks | 13,464 |
| Total vector embeddings | 13,464 |
| Missing embeddings | **0** |
| Embedding model | `text-embedding-3-small` |
| Embedding dimensions | 1,536 |

### Embedding generation results

The original knowledge base already contained 6,579 embeddings.

After the expanded ingestion, 6,885 additional chunks required embeddings.

The embedding generation process completed successfully.

| Metric | Result |
|---|---:|
| Newly processed chunks | 6,885 |
| Batches processed | 689 |
| Tokens processed | 1,029,119 |
| Estimated actual API cost | $0.02058238 USD |

A final database verification confirmed:

- 13,464 total document chunks.
- 13,464 total embeddings.
- Zero chunks missing embeddings.

This confirms that the expanded knowledge base is fully embedded and ready for retrieval evaluation.

## 6. Database and Retrieval Infrastructure

The project continues to use its existing PostgreSQL database with the pgvector extension.

The database includes:

- `source_documents` for source document content and metadata.
- `document_chunks` for processed document segments.
- `document_chunk_embeddings` for vector representations.

The embedding model produces 1,536-dimensional vectors.

The existing retrieval architecture supports semantic search, keyword search, and Reciprocal Rank Fusion (RRF) to combine results.

The existing tenant isolation and database access controls remain part of the application architecture.

No separate vector database or parallel ingestion system was introduced.

## 7. Ingestion Failures and Limitations

A total of 14 configured URLs did not result in active documents.

| Failure type | Count | Handling |
|---|---:|---|
| HTTP request timeouts | 3 | Not retried |
| HTTP 403 Forbidden | 11 | Not retried |
| **Total** | **14** | |

The 403 responses indicate that the affected pages were inaccessible to the ingestion process at the time of collection.

These failures were retained as known limitations rather than attempting to bypass access restrictions.

The 1,514 active documents represent the successfully ingested portion of the configured inventory.

## 8. Cost and Resource Considerations

The expanded embedding operation processed more than one million tokens.

Despite the increase in knowledge base size, the reported embedding API cost was approximately **$0.021 USD**.

This demonstrates that the expanded corpus can be embedded at relatively low API cost using the selected embedding model.

The project continues to use a controlled ingestion and embedding workflow to avoid unnecessary API usage.

## 9. Current Project Status

| Component | Status |
|---|---|
| Official sitemap discovery | Completed |
| Existing source inventory preservation | Completed |
| Additional source review | Completed |
| Category assignment | Completed |
| Expanded source configuration | Completed |
| Expanded document ingestion | Completed |
| Failed-source review | Completed |
| Document chunking | Completed |
| Embedding generation | Completed |
| Embedding completeness verification | Completed |
| Category distribution verification | Completed |
| Expanded-corpus retrieval evaluation | Pending |
| Generated-answer evaluation against expanded corpus | Pending |

## 10. Next Steps

The next development phase will focus on validating retrieval quality against the expanded knowledge base.

Planned work:

1. Review and expand the retrieval evaluation dataset to cover the newly introduced categories.
2. Run retrieval benchmarks against the 1,514-document knowledge base.
3. Compare semantic-only, keyword-only, and hybrid retrieval performance.
4. Evaluate retrieval quality across both large and small categories.
5. Review generated answers for grounding, citation accuracy, completeness, and appropriate abstention.
6. Document performance changes compared with the earlier 120-document and 832-document evaluation baselines.

The primary objective is to ensure that increasing the knowledge base size improves the assistant's ability to find relevant City information without reducing answer quality or citation reliability.

---

**Overall result:** The Hamilton City Assistant has expanded from its original 835-source inventory to 1,514 successfully ingested active documents, organized into 25 categories, with 13,464 fully embedded document chunks. The knowledge base expansion and embedding phase are complete. Retrieval and answer-quality evaluation against the expanded corpus are the next priorities.


# Flat Chunking vs. Parent-Child Chunking: Comparative Evaluation Report

**Experiment date:** December 21–22, 2026  
**Project:** Hamilton City Assistant  
**Experiment scope:** Retrieval and answer-context comparison  
**Embedding model:** `text-embedding-3-small`  
**Generation model:** `gpt-6-luna`

## 1. Objective

The objective was to compare two document chunking and retrieval strategies for the Hamilton City Assistant.

The experiment investigated whether parent-child chunking could improve the quality and completeness of retrieved context compared with conventional flat chunking.

The comparison focused on:

- Retrieval of relevant information.
- Amount of supporting evidence retained.
- Preservation of document structure and context.
- Quality of context supplied to the answer-generation model.
- Potential impact on answer completeness and citation quality.

The existing flat chunking implementation was retained as the baseline. Parent-child chunking was implemented as an alternative for controlled experimentation, rather than immediately replacing the existing approach.

## 2. Chunking Strategies

### 2.1 Flat chunking

Flat chunking divides document text into smaller, relatively uniform chunks.

Each chunk is independently embedded and stored. During retrieval, the system searches these chunks and directly supplies the selected results to the answer-generation model.

**Characteristics:**
- Each chunk is independently searchable.
- Retrieval and answer context use the same chunk.
- Simple implementation and retrieval pipeline.
- Smaller text segments can provide focused evidence.
- Context may be fragmented when relevant information spans multiple chunks.

### 2.2 Parent-child chunking

Parent-child chunking introduces a two-level document structure.

The original document is first divided into larger, heading-based parent sections. Each parent section is then divided into smaller child chunks.

The child chunks are used for retrieval, while their associated parent sections preserve the broader document context.

**Characteristics:**
- Parent sections retain the document's heading hierarchy.
- Smaller child chunks provide focused retrieval.
- Parent-child relationships preserve surrounding context.
- Retrieval can identify a relevant passage while retaining its larger section.
- Requires additional processing and parent-child relationship management.

## 3. Implementation Details

The parent-child implementation reused the existing flat chunking boundary logic rather than introducing an unrelated chunking algorithm.

| Parameter | Configuration |
|---|---|
| Parent creation | Heading-based sections |
| Child chunking | Existing `chunk_text()` implementation |
| Child maximum size | 500 characters |
| Child overlap | 75 characters |
| Child indexing | Sequential within each parent |
| Child offsets | Relative to parent section |
| Heading hierarchy | Retained through parent sections |
| Embedding text | Child text, without duplicating parent headings |

The original flat chunking implementation remained unchanged.

This helped maintain a controlled comparison between the two strategies.

## 4. Parent-Child Dataset Preparation

The initial hierarchical extraction was performed on 120 Hamilton HTML documents.

| Metric | Result |
|---|---:|
| HTML documents processed | 120 |
| Parent sections created | 493 |
| Child chunks created | 2,025 |
| Failed documents | 0 |
| Empty sections | 0 |
| Average child length | 378.6 characters |
| Median child length | 411 characters |
| Maximum child length | 500 characters |
| Average children per parent | 4.11 |
| Maximum children under one parent | 101 |

The extraction completed without failed documents or empty parent sections.

### Short-child validation

The validation identified 77 child chunks shorter than 100 characters.

Examples included:
- HTML entities such as `&nbsp;`.
- Phone numbers and email addresses.
- Short contact information.
- Navigation text such as View map in new window.
- Repeated event notices such as Happy Holidays: What's Open & Closed.

These findings were recorded as data-quality observations. Short chunks are not automatically invalid because some may contain useful standalone information, such as contact details.

## 5. Retrieval Comparison

A controlled retrieval comparison was prepared using four evaluation cases.

| Evaluation case | Flat context | Parent-child context |
|---|---:|---:|
| Building permit requirements | 5 | 4 |
| Recreation assistance | 5 | 4 |
| Social housing waitlist | 5 | 5 |
| Water billing transition | 5 | 4 |
| **Total included evidence** | **20** | **17** |

The retrieval limit was five results per question.

### Retrieval observations

**Flat chunking**
- Retrieved and included five chunks for every evaluation case.
- Supplied 20 chunks across the four questions.
- Consistently filled the available retrieval slots.

**Parent-child chunking**
- Retrieved five child results per question.
- Included four parent-child evidence sections in three cases.
- Included five evidence sections for the social housing waitlist case.
- Supplied 17 included evidence sections across the four questions.

Parent-child retrieval therefore retained fewer evidence sections in three of the four cases.

This does not automatically mean its evidence was less useful. A larger parent section can contain more surrounding information than an individual flat chunk. The number of retrieved sections alone cannot establish which strategy provides better answer quality.

## 6. Controlled Answer-Generation Experiment

An additional answer-generation comparison was prepared to evaluate whether the different retrieval contexts affected generated answers.

The experiment covered four questions, with both strategies evaluated for each question.

| Parameter | Configuration |
|---|---|
| Evaluation questions | 4 |
| Strategies | Flat and parent-child |
| Planned generations | 8 |
| Generation model | `gpt-6-luna` |
| Embedding model | `text-embedding-3-small` |
| Maximum output tokens | 500 per generation |
| Context and prompt settings | Same for both strategies |
| Citation logic | Same for both strategies |
| Query embeddings | Shared between strategies |

The four questions were:

1. Building permit requirements.
2. Recreation assistance.
3. Social housing waitlist.
4. Water billing transition.

The preparation stage used four shared query embeddings, consuming 59 embedding tokens.

### Preparation cost estimate

| Metric | Estimate |
|---|---:|
| Generation input tokens | 14,490 |
| Maximum output tokens | 4,000 |
| Estimated total cost | $0.003449 USD |

The preparation artifact was saved as:

`artifacts\evaluation\answer_comparison_preparation_20261222T011008Z.json`

These figures are preparation estimates, not actual generation usage or final API costs.

## 7. Evaluation Considerations

A fair comparison should not rely exclusively on the number of retrieved chunks.

The following dimensions are important:

| Evaluation dimension | What it measures |
|---|---|
| Retrieval relevance | Whether retrieved evidence supports the question |
| Context completeness | Whether enough supporting information is retained |
| Groundedness | Whether generated claims are supported by retrieved evidence |
| Citation validity | Whether citations point to relevant supporting sources |
| Answer completeness | Whether the answer addresses the important parts of the question |
| Context efficiency | How much useful information is supplied within the context budget |
| Latency and cost | The operational impact of each strategy |

The answer-generation comparison should use identical prompts, model settings, context budgets, and citation rules. This ensures that differences are attributable primarily to the retrieval and chunking strategy.

## 8. Findings and Limitations

### Findings supported by the experiment

1. Both strategies were able to retrieve evidence for all four evaluation questions.
2. Flat chunking consistently included five evidence chunks per question.
3. Parent-child retrieval included fewer evidence sections in three of the four cases.
4. Parent-child extraction preserved heading-based document structure.
5. The hierarchical dataset was successfully generated from 120 HTML documents without extraction failures.
6. The experiment used the same query embeddings and retrieval limit to support a controlled comparison.

### Limitations

- The evaluation covered only four questions.
- The initial hierarchical extraction used 120 documents, not the later expanded 1,514-document corpus.
- A higher number of included chunks does not necessarily indicate better evidence quality.
- Short child chunks require continued quality review.
- The retrieval comparison alone cannot establish which strategy produces better answers.
- Final conclusions about answer quality require the actual generated-answer evaluation results.

## 9. Overall Conclusion

The experiment established a working parent-child chunking implementation and a controlled comparison against the existing flat chunking baseline.

Flat chunking provided more included evidence sections in the four initial test cases. Parent-child chunking introduced a useful hierarchical structure that retains the relationship between focused passages and their larger document sections.

Neither strategy should be declared the overall winner based only on the initial retrieval counts.

The final architectural decision should be based on groundedness, answer completeness, citation accuracy, context efficiency, latency, and cost.

For the Hamilton City Assistant, the existing flat implementation remains the baseline, while parent-child retrieval provides an alternative whose benefits must be demonstrated through answer-quality evaluation.

**Important reporting note:** The actual outputs, token usage, latency, and cost of the eight live answer generations are not included in the experiment records available for this report. They should be added from the completed generation results before publishing a definitive answer-quality winner.

---

**Experiment takeaway:** Parent-child chunking successfully introduced hierarchical document context, while flat chunking retained more individual evidence sections in the initial retrieval test. The comparison established the technical foundation for evaluating whether that additional hierarchy translates into better answers.