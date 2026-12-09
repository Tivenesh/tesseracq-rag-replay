"""Saved query execution, historical replay and mechanical citation validation."""

from __future__ import annotations

import importlib.metadata
import re
import time
import uuid

from .models import Config, generate, model_versions


def query(store, question, config, save=True):
    started = time.perf_counter()
    versions = model_versions(config)
    release = store.release(config.release)
    chunks = store.retrieve(question, config)
    # Decimal rank scores are not part of provider context or portable JSON.
    chunks = [
        {k: float(v) if k in {"similarity", "lexical", "score"} else v for k, v in c.items()}
        for c in chunks
    ]
    generated = generate(question, chunks, config)
    answer = generated["answer"] if isinstance(generated, dict) else generated
    citations = list(
        dict.fromkeys(
            (generated["citation_ids"] if isinstance(generated, dict) else [])
            + re.findall(r"\[([a-zA-Z0-9_.:-]+)\]", answer)
        )
    )
    by_id = {c["id"]: c for c in chunks}
    run = {
        "id": str(uuid.uuid4()),
        "schema": 1,
        "question": question,
        "config": config.to_dict(),
        "release_digest": release["digest"],
        "chunks": chunks,
        "answer": answer,
        "generation_evidence": generated
        if isinstance(generated, dict)
        else {"raw_response": answer},
        "citation_ids": citations,
        "citations": [by_id[c] for c in dict.fromkeys(citations) if c in by_id],
        "unsupported_citations": [c for c in citations if c not in by_id],
        "abstained": answer.strip().upper() == "ABSTAIN",
        "model_versions": versions,
        "generation_parameters": {"temperature": 0, "num_predict": 256},
        "generation_policy": config.generation_policy,
        "pipeline_version": "tesseracq-replay-v3-grounded"
        if config.generation_policy == "grounded-v3"
        else "tesseracq-replay-v2-structured",
        "latency_ms": (time.perf_counter() - started) * 1000,
        "runtime": {
            package: importlib.metadata.version(package)
            for package in ("langchain-core", "langgraph", "psycopg")
        },
        "model_kind": "deterministic-ci-double" if config.provider == "fixture" else "real-ollama",
    }
    if save:
        store.save_run(run)
    return run


def replay(store, run_id):
    historical = store.run(run_id)
    saved_config = dict(historical["config"])
    if "generation_policy" not in saved_config:
        if historical.get("pipeline_version") != "tesseracq-replay-v2-structured":
            raise ValueError(
                "historical generation policy is unknown; replay semantics cannot be verified"
            )
        saved_config["generation_policy"] = "structured-v2"
    config = Config(**saved_config)
    if store.release(config.release)["digest"] != historical["release_digest"]:
        raise ValueError("historical release digest mismatch")
    if model_versions(config) != historical["model_versions"]:
        raise ValueError(
            "historical model artifact changed; restore the recorded artifact before replay"
        )
    current = query(store, historical["question"], config)
    return {
        "historical_run": run_id,
        "run": current,
        "same_chunks": current["chunks"] == historical["chunks"],
        "same_answer": current["answer"] == historical["answer"],
        "generation_policy": config.generation_policy,
        "generation_policy_drift": False,
    }


def validate(run, expected):
    """Answer rubric is deliberately lexical; human/semantic quality is not claimed."""
    wrong_versions = [c["id"] for c in run["citations"] if c["version"] not in expected["versions"]]
    wrong_sources = [
        c["id"]
        for c in run["citations"]
        if c["url"] not in expected["urls"]
        or ("source_ids" in expected and c["id"] not in expected["source_ids"])
    ]
    citation_ok = bool(run["citations"]) and not (
        wrong_versions or wrong_sources or run["unsupported_citations"]
    )
    assertion_failures = []
    if expected.get("abstain"):
        answer_ok = run["abstained"] and not run["citation_ids"]
        citation_ok = answer_ok
    else:

        def contains(fragment):
            pattern = re.escape(fragment.strip()).replace(r"\ ", r"\s+")
            pattern = re.sub(r"(?<=\d)(?=[A-Za-z])", r"\\s*", pattern)
            return bool(re.search(r"(?<!\w)" + pattern + r"(?!\w)", run["answer"], re.I))

        answer_ok = (
            not run["abstained"]
            and all(contains(token) for token in expected["contains"])
            and all(
                any(contains(token) for token in alternatives)
                for alternatives in expected.get("any_contains", [])
            )
        )
        exact_answer = run["answer"].strip().casefold() in expected.get("equals_any", [])
        if exact_answer:
            answer_ok = True
        assertions = expected.get("assertions", {})
        if assertions.get("positive_answer") and re.search(
            r"^\s*(?:no|false)\s*(?:[,.;:!]|$)", run["answer"], re.I
        ):
            assertion_failures.append("answer denies the expected positive assertion")
        if assertions.get("affirm_values") and not exact_answer:
            groups = [[fragment] for fragment in expected["contains"]]
            groups += expected.get("any_contains", [])
            # Bound negation to at most five words in the same clause. Commas,
            # sentence breaks and contrast words stop the scope. No global 'not' ban:
            # another fact in the answer may correctly be negative (notably q45).
            negation = (
                r"(?:not(?!\s+(?:only|until)\b)|never|cannot|can't|isn't|aren't|doesn't|don't)"
            )
            word = r"(?!but\b|however\b|rather\b)[\w'\"$-]+"
            gap = r"[^\w,.!?;:\n]+"

            def affirmed(fragment):
                value = re.escape(fragment.strip()).replace(r"\ ", r"\s+")
                value = re.sub(r"(?<=\d)(?=[A-Za-z])", r"\\s*", value)
                value = r"(?<!\w)" + value + r"(?!\w)"
                before = r"\b" + negation + gap + "(?:" + word + gap + "){0,5}$"
                after = (
                    r"(?:\s+(?:comparisons?|predicates?|queries|schema|setting|value|parameter))?\s+"
                    r"(?:is|are|was|were|does|do|can|will)\s+(?:not|never)\b"
                )
                for match in re.finditer(value, run["answer"], re.I):
                    if not re.search(before, run["answer"][: match.start()], re.I) and not re.match(
                        after, run["answer"][match.end() :], re.I
                    ):
                        return True
                return False

            for alternatives in groups:
                if not any(affirmed(fragment) for fragment in alternatives):
                    assertion_failures.append("no affirmative value: " + " / ".join(alternatives))
        for assertion in assertions.get("reject", []):
            if re.search(assertion["pattern"], run["answer"], re.I):
                assertion_failures.append(assertion["reason"])
        answer_ok = answer_ok and not assertion_failures
    if run.get("generation_evidence", {}).get("parse_error"):
        answer_ok = False
    return {
        "passed": answer_ok and citation_ok,
        "answer_ok": answer_ok,
        "citation_ok": citation_ok,
        "wrong_versions": wrong_versions,
        "wrong_sources": wrong_sources,
        "unsupported": run["unsupported_citations"],
        "assertion_failures": assertion_failures,
    }
