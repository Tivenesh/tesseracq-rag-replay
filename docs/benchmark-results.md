# PostgreSQL RAG benchmark results

## Verified live run on 2026-12-10

The `grounded-v3` answer policy passed the existing live gate on GitHub Actions with real Ollama and pgvector. Both runs used the same 50 questions, rubric, thresholds, and model artifacts (`all-minilm` and `qwen2.5:1.5b`). The run on December 9 used the local machine and this run used a GitHub-hosted runner. [Verified live run](https://github.com/Tivenesh/tesseracq-rag-replay/actions/runs/48361928928)

| Metric | Vector | Keyword + vector |
| --- | ---: | ---: |
| Top-five retrieval hit rate | 45/45 (100%) | 45/45 (100%) |
| Answer correctness | 49/50 (98%) | 49/50 (98%) |
| Citation correctness | 48/50 (96%) | 48/50 (96%) |
| Correct abstentions | 5/5 (100%) | 5/5 (100%) |
| Wrong-version citations | 0 | 0 |
| p95 end-to-end latency on the hosted runner | 4.41 s | 3.89 s |

Correct abstentions improved from 3/5 to 5/5 in each mode. The pipeline checks for explicitly requested technical identifiers in retrieved sources before calling the model. It records missing identifiers in the run so an engineer can inspect how the decision was made.

The LangGraph investigator correctly classified 6/6 cases, up from 4/6 in the initial live run. The trace-only baseline classified 3/6. The remaining incorrect answer returned only `$user` for the default `search_path`, which also includes `public`.

## Initial live run on 2026-12-09

Measured on 2026-12-09 with PostgreSQL 17.12 and local Ollama 0.40.21. Both retrieval modes used the same knowledge base, `all-minilm` embeddings, and `qwen2.5:1.5b` generation. Each retrieval mode ran all 50 questions. Forty-five were answerable and five were intended abstentions. The captured answers and traces were rescored with the final answer rubric.

| Metric | Vector | Keyword + vector |
| --- | ---: | ---: |
| Top-five retrieval hit rate | 45/45 (100%) | 45/45 (100%) |
| Answer correctness | 47/50 (94%) | 47/50 (94%) |
| Citation correctness | 48/50 (96%) | 48/50 (96%) |
| Correct abstentions | 3/5 (60%) | 3/5 (60%) |
| Wrong-version citations | 0 | 0 |
| p95 end-to-end latency | 4.39 s | 3.90 s |

Hybrid retrieval produced the same quality scores as vector retrieval on this set. The observed latency difference comes from one run. The curated questions include paired paraphrases, so the results measure this suite.

The LangGraph investigator classified 4/6 diagnosis cases correctly. The trace-only baseline classified 3/6. The investigator missed the prompt-only fault and the combined corpus and prompt fault.

The deterministic fixture gate passed on real pgvector, and deliberately serving a PostgreSQL 17 citation to a PostgreSQL 16 question failed the gate. The live model run failed the gate on abstentions and fell below the hybrid answer threshold.

Set the database connection using the [README](../README.md). Then run the live experiment.

```powershell
tesseracq-rag-replay benchmark --provider ollama --ollama-url http://127.0.0.1:11439 --output benchmark-ollama.json
```
