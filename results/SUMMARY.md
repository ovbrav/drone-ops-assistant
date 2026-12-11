# Results

Chat model: `qwen3.8-27b-4bit` · embedding model: `text-embedding-nomic-embed-text-v1.5` · all on-device (LM Studio). k = 6 chunks.

## v2: held-out test split (`--no-think`, max 3072 tokens)

v2 settings were chosen on dev only, but v1's test answers had been read before v2, so v2 is not a fully blind result.

| Setup | Correct | Grounded (correct + cites the right rule) | Citation precision | Abstains when it should | False refusals | Retrieval hit | Median answer time |
|---|---|---|---|---|---|---|---|
| No retrieval (closed book) | 26.3% | 0.0% | – | 62.5% | 22.8% | 0.0% | 23.91 s |
| Keyword search (BM25) | 80.7% | 80.7% | 86.3% | 87.5% | 14.0% | 86.0% | 12.95 s |
| Embedding search | 96.5% | 94.7% | 83.0% | 100.0% | 3.5% | 96.5% | 13.41 s |
| Hybrid (BM25 + embeddings, RRF) | 94.7% | 93.0% | 83.6% | 100.0% | 5.3% | 93.0% | 13.37 s |

By topic (hybrid): rules 93.3%, my projects 100.0%. Speed: first token 1.55 s, 31.8 tokens/s (medians).

## v1: held-out test split (thinking on, max 1024 tokens)

| Setup | Correct | Grounded (correct + cites the right rule) | Citation precision | Abstains when it should | False refusals | Retrieval hit | Median answer time |
|---|---|---|---|---|---|---|---|
| No retrieval (closed book) | 21.1% | 0.0% | – | 50.0% | 19.3% | 0.0% | 32.03 s |
| Keyword search (BM25) | 68.4% | 68.4% | 84.3% | 100.0% | 14.0% | 86.0% | 14.39 s |
| Embedding search | 73.7% | 71.9% | 87.4% | 100.0% | 1.8% | 96.5% | 15.16 s |
| Hybrid (BM25 + embeddings, RRF) | 77.2% | 75.4% | 88.0% | 87.5% | 3.5% | 93.0% | 15.37 s |

By topic (hybrid): rules 73.3%, my projects 91.7%. Speed: first token 1.55 s, 31.8 tokens/s (medians).

## v1 vs v2 (test, grounded)

| Setup | v1 | v2 | v1 median time | v2 median time |
|---|---|---|---|---|
| No retrieval (closed book) | 0.0% | 0.0% | 32.03 s | 23.91 s |
| Keyword search (BM25) | 68.4% | 80.7% | 14.39 s | 12.95 s |
| Embedding search | 71.9% | 94.7% | 15.16 s | 13.41 s |
| Hybrid (BM25 + embeddings, RRF) | 75.4% | 93.0% | 15.37 s | 13.37 s |

## Search only (all 82 questions, no LLM)

| Mode | hit@3 | hit@6 | hit@10 |
|---|---|---|---|
| bm25 | 72.2% | 83.3% | 91.7% |
| dense | 90.3% | 97.2% | 100.0% |
| hybrid | 88.9% | 94.4% | 100.0% |

## v1: choosing k on the dev split (hybrid, thinking on, max 1024 tokens)

| k | Correct | Grounded | Median time |
|---|---|---|---|
| 3 | 73.3% | 73.3% | 7.98 s |
| 6 | 80.0% | 80.0% | 9.91 s |
| 10 | 80.0% | 80.0% | 13.62 s |

## v2: choosing the thinking setting on the dev split (hybrid, k = 6)

Ties on grounded go to the faster median time.

| Setting | Correct | Grounded | Citation precision | Median time |
|---|---|---|---|---|
| thinking on, max 3072 tokens | 93.3% | 93.3% | 92.2% | 12.99 s |
| `--no-think`, max 3072 tokens | 93.3% | 93.3% | 93.3% | 10.35 s |
