# Tesseracq RAG Replay

- Goal: ship historical pgvector replay, evidence-driven LangGraph diagnosis, and a CI gate with a 50-question PostgreSQL documentation benchmark.
- Fork: Tivenesh/tesseracq-rag-replay. Baseline c950d543171f72cbc773becfbec7fda7d11b1d96. Preserve MIT attribution, upstream interfaces, the existing site repo, and the owner's local initializer files.
- Start with upstream pytest and a real Ollama ingest/query/historical replay smoke before feature source edits.
- Target: pyproject.toml, README.md, a focused Tesseracq module within src/rag_timetravel/, benchmark fixtures, focused tests, and a GitHub Actions workflow.
- Add a usable CLI for publishing immutable PostgreSQL corpus releases, querying with vector or hybrid search, and replaying historical queries by saved release and config. Use LangChain/pgvector and Ollama. A failed or concurrent publish must never expose an incomplete release.
- LangGraph compares a passing baseline with a failing candidate. Run bounded one-stage substitutions for corpus release, retriever settings, and prompt. Report observed evidence, multiple plausible causes, and inconclusive cases explicitly.
- Check expected answers, required valid citations, version mismatches, and abstentions in the 50-case benchmark. Use the same corpus, embeddings, and generator for vector and hybrid modes. Include labeled faults and clean controls for investigator accuracy and false positives.
- CI uses a real pgvector service, deterministic local test doubles for model calls, and fails on regression. Keep fixture-model and real Ollama results labeled. Run a real Ollama proof locally.
- Verify with `python -m pytest -q -m "not slow"`, `python -m ruff check src/rag_timetravel`, `python -m ruff format --check src/rag_timetravel`, `tesseracq-rag-replay --help`, and `tesseracq-rag-replay benchmark`. Exact environment and demo commands belong in README.md.
- Keep configuration and experiments local. The public fork exists by request. Pushing the feature branch, deployment, and destructive operations require explicit approval.
- Rollback: users can continue with the original `rag-timetravel` CLI. Keep feature files and changes scoped for a focused revert.
