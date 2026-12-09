# Live Ollama quality fix

- Goal: pass the existing live 50-question benchmark using evidence-grounded answers and abstentions. Publish actual results and a CV-ready description.
- Baseline: cfbc68d3285d8233bc7bffe2ca1a34ebb8e75d70 on codex/rag-replay. Owner bootstrap files predate this work.
- Observed: incomplete search_path default (q09), invented or unsupported answers (q46/q49), and model ignored prompt fault in two diagnosis cases.
- Scope: Ollama generation prompt and evidence checks, historical replay compatibility, focused tests, and measured benchmark report. Keep benchmark prompts, source corpus, grading rubrics, thresholds, and negative-version fixture unchanged.
- Add a strict evidence check for explicit technical identifiers and empty context. Preserve trace details. Improve instructions for complete values, missing evidence, and caller policy precedence. Avoid case IDs, source-specific overrides, or evidence inferred from the rubric.
- Keep fixture provider behavior and both modes comparable. Keep old saved runs replayable with their recorded generation strategy, or explicitly identify where historical generation semantics differ. Validate positive and deliberately mismatched version cases.
- Acceptance: pytest and Ruff green. Full real `tesseracq-rag-replay benchmark --provider ollama --ollama-url http://127.0.0.1:11439 --output replay_demo_project/benchmark-live-quality.json` passes the unchanged gate. Record both modes, diagnosis accuracy, and model artifacts. Report any failure honestly.
- Hosted validation: use the previously authorized fork branch if the fix is ready. Watch both existing GitHub workflows on the exact head. Keep the draft PR unmerged.
- Rollback: revert the scoped fix commit. Baseline benchmark evidence stays available for comparison.
