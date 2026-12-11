# Results

Chat model: `qwen3.8-27b-4bit` · embedding model: `text-embedding-nomic-embed-text-v1.5` · all on-device (LM Studio).

## Held-out test split

| Setup | Correct | Grounded (correct + cites the right rule) | Citation precision | Abstains when it should | False refusals | Retrieval hit | Median answer time |
|---|---|---|---|---|---|---|---|
| No retrieval (closed book) | 21.1% | 0.0% | – | 50.0% | 19.3% | 0.0% | 32.03 s |
| Keyword search (BM25) | 68.4% | 68.4% | 84.3% | 100.0% | 14.0% | 86.0% | 14.39 s |
| Embedding search | 73.7% | 71.9% | 87.4% | 100.0% | 1.8% | 96.5% | 15.16 s |
| Hybrid (BM25 + embeddings, RRF) | 77.2% | 75.4% | 88.0% | 87.5% | 3.5% | 93.0% | 15.37 s |

By topic (hybrid): rules 73.3%, my projects 91.7%. Speed: first token 1.55 s, 31.8 tokens/s (medians).

## Search only (all 82 questions, no LLM)

| Mode | hit@3 | hit@6 | hit@10 |
|---|---|---|---|
| bm25 | 72.2% | 83.3% | 91.7% |
| dense | 90.3% | 97.2% | 100.0% |
| hybrid | 88.9% | 94.4% | 100.0% |

## Choosing k on the dev split (hybrid)

| k | Correct | Grounded | Median time |
|---|---|---|---|
| 3 | 73.3% | 73.3% | 7.98 s |
| 6 | 80.0% | 80.0% | 9.91 s |
| 10 | 80.0% | 80.0% | 13.62 s |
