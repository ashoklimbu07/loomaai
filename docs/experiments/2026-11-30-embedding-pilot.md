# Experiment: do chunk embeddings find the right page on the 10S04 pilot?

For developers and reviewers of Looma's search index. Covers the retrieval check of the embedding step on 44 pages.

Last verified: 2026-11-30 on branch `feat/p5-10-chunk-embeddings` (based on 0771c3bd)

| | |
|---|---|
| Date | 2026-11-30 |
| Status | done (sections 1-4 were written before any retrieval score was computed) |
| Informs | no decision yet; the embedding model stays proposed |
| Code | `feat/p5-10-chunk-embeddings`, not committed when this was written |

## 1. Question and hypothesis
Does e5-small (fp32) on the pilot chunks put an expected page in the top 3? We expect at least 0.90. Earlier runs on
the same queries, with a different chunker and int8, gave 0.917 to 1.000, so this is not a blind test.

## 2. Options under test
| Option | Exact id | License | Role |
|---|---|---|---|
| e5-small fp32, our chunks | `intfloat/multilingual-e5-small` at 614241f6, ONNX | MIT | gated |
| e5-small fp32, per-page splitter | same model; each page split on its own by LangChain's default separators, 200/50 | MIT | baseline |
| e5-small fp32 chunks, int8 queries | same model, int8 ONNX made with onnxruntime 1.31.1 | MIT | reported |
| mpnet, its own chunks | `sentence-transformers/all-mpnet-base-v2` at e8c3b32e | Apache-2.0 | reported |

## 3. Setup
- Hardware: dev laptop, AMD Ryzen 5 7535HS, 4 threads. Not Box numbers.
- Software: `loomaai:latest`, Python 3.12.16, onnxruntime 1.31.1, tokenizers 0.22.2, no network.
- Corpus: 44 pilot pages (chapter 10S04 and two PhET guides), unreviewed transcripts, English only.
- Queries: 48 labelled and 5 out-of-corpus, `queries.jsonl` sha256 `e28a3d23...dcff`. Labels were read by an AI from
  the page images and have not been reviewed by a person.
- Search: exact cosine over all chunks, no Qdrant.

## 4. Metrics and gate (fixed before running)
- **Page rank:** walk the chunks by score and add each new page once, in page order within a chunk. `hit@3` means an
  expected page is among the first three pages. This is stricter than counting chunks.
- **Gate E8:** hit@3 at least 44 of 48, and not fewer hits than the per-page splitter.
- **Gate E9 (control):** with the vectors shuffled between chunks (20 seeds), mean hit@3 at most 0.20.
- **Reported, not gated:** hit@1, MRR@10 and chunk-ranked hit@3, per category; int8 queries; mpnet; top scores of the
  5 out-of-corpus queries. No cosine threshold is claimed.

## 5. Results
48 labelled queries. Each count is out of 48.

| Option | Chunks | hit@1 | hit@3 | MRR@10 | hit@3 by chunk |
|---|---|---|---|---|---|
| e5-small fp32, our chunks (gated) | 109 | 38 | **48** | 0.882 | 47 |
| e5-small fp32, per-page splitter (baseline) | 119 | **43** | 48 | 0.938 | 48 |
| our chunks, int8 queries | 109 | 36 | 47 | 0.855 | 46 |
| mpnet, its own chunks | 94 | 35 | 46 | 0.838 | 46 |

hit@3 by category (body 33, image 7, PhET 8): e5 33/7/8, splitter 33/7/8, int8 32/7/8, mpnet 32/7/7.

| Gate | Result |
|---|---|
| E8 hit@3 at least 44 of 48 | Pass: 48 (95% interval 0.93-1.00) |
| E8 not fewer hits than the per-page splitter | Pass: 48 and 48. Both are at the ceiling, so this says little. |
| E8 second part, counted by chunk (not the fixed metric) | **Would fail: 47 against 48** |
| E9 shuffled vectors, mean at most 0.20 | Pass: 0.069 (largest of 20: 0.167) |

Top scores, labelled queries and out-of-corpus queries: e5-small 0.838-0.942 and 0.795-0.825; mpnet 0.410-0.819 and
0.125-0.324. With 5 out-of-corpus queries, no threshold is claimed.

Dev machine, not Box numbers: e5-small embedded 109 chunks in 4.3 s with 4 threads (9.0 s with 1), mpnet 94 chunks in
16.3 s. Peak memory of the whole test, both models loaded, was 2.8 GB.

## 6. Analysis
- **The per-page splitter is better at hit@1.** It wins 5 queries (Q01, Q04, Q09, Q13, Q44) and loses none (exact sign
  test p = 0.06, n = 48). Found after the run, so this is a lead and not a test.
- **Two of the five come from how the metric counts pages.** For Q09 and Q13 our top chunk does contain the expected
  page, as its second page. Counting top chunks instead gives 40 and 43 (3 to 0).
- **Section 4 is wrong on one point.** Page rank is not stricter than counting chunks: several chunks of one page count
  once, so it can be looser (48 against 47 here). It was fixed before the results and is kept as the gate, but the
  comparison with the splitter depends on it. Read that part of E8 as not shown.
- **What our chunks buy:** 29 of 109 end without a sentence end, against 57 of 119 for the splitter. Whether that helps
  a reader is not measured.
- **Threats to validity:** 44 pages are an easy search and hit@3 is at its ceiling; labels are AI-read; the labels were
  used in earlier runs; English only; one subject; transcripts are unreviewed.

## 7. Conclusion
The embedding step works and is repeatable. The data doesn't show that the sentence-joining chunker improves search,
and at hit@1 it points the other way. That needs a larger, human-reviewed query set before the chunker or the model is
called a production choice.

## 8. Artifacts
Reproduce with `tests/integration/test_embed_pilot.py` (local, not in the repository) and the settings above. Raw
results and the diagnostic of section 6 were kept outside the repository.
