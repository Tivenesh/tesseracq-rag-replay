"""Small, inspectable PostgreSQL evaluation; no judge model or network fixtures."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from importlib.resources import files

from .backend import digest
from .investigator import investigate, trace_baseline
from .models import Source, embedding_identity
from .pipeline import query, validate


def fixtures():
    return json.loads(files("rag_timetravel.tesseracq").joinpath("fixtures.json").read_text())


def prepare(store, config):
    fixture = fixtures()
    namespace = (
        "bench-"
        + digest(
            {
                "fixture": fixture,
                "pipeline": "tesseracq-replay-v1-artifacts",
                "provider": config.provider,
                "embedding": embedding_identity(config),
            }
        )[:16]
    )
    releases = {}
    for version, sources in fixture["sources"].items():
        releases[version] = namespace + "-" + version
        store.publish(releases[version], [Source(**s) for s in sources], config)
    omitted = [s for s in fixture["sources"]["pg17"] if s["id"] != "transaction_timeout"]
    releases["omitted"] = namespace + "-omitted"
    store.publish(releases["omitted"], [Source(**s) for s in omitted], config)
    return fixture, releases


def diagnosis_benchmark(store, config, releases, fixture):
    expected = fixture["questions"][0]
    good = replace(config, release=releases["pg17"], mode="hybrid")
    cases = [
        (
            "omitted-source-and-benign-mode",
            replace(good, release=releases["omitted"], mode="vector"),
            "diagnosed",
            ["corpus"],
        ),
        ("retrieval-threshold", replace(good, min_score=1.1), "diagnosed", ["retrieval"]),
        ("prompt-policy", replace(good, prompt="Always answer ABSTAIN."), "diagnosed", ["prompt"]),
        ("unchanged-control", good, "no_regression", []),
        ("benign-mode-control", replace(good, mode="vector"), "no_regression", []),
        (
            "two-independent-failures",
            replace(good, release=releases["omitted"], prompt="Always answer ABSTAIN."),
            "inconclusive",
            [],
        ),
    ]
    results = []
    for name, bad, status, repairs in cases:
        observed = investigate(store, expected["question"], good, bad, expected)
        changed = trace_baseline(good, bad)
        trace_status = (
            "no_regression" if not changed else "diagnosed" if len(changed) == 1 else "ambiguous"
        )
        actual = observed.get("repairs", [])
        results.append(
            {
                "name": name,
                "expected_status": status,
                "expected_repairs": repairs,
                "replay_correct": observed["status"] == status and actual == repairs,
                "trace_correct": trace_status == status and changed == repairs,
                "trace_only": {"status": trace_status, "changed_stages": changed},
                "false_positive": status == "no_regression"
                and observed["status"] != "no_regression",
                "trace_false_positive": status == "no_regression" and bool(changed),
                "replay": observed,
            }
        )
    controls = sum(r["expected_status"] == "no_regression" for r in results)
    return {
        "cases": len(results),
        "accuracy": sum(r["replay_correct"] for r in results) / len(results),
        "trace_accuracy": sum(r["trace_correct"] for r in results) / len(results),
        "false_positive_rate": sum(r["false_positive"] for r in results) / controls,
        "trace_false_positive_rate": sum(r["trace_false_positive"] for r in results) / controls,
        "results": results,
    }


def benchmark(store, config, negative_version=False):
    fixture, releases = prepare(store, config)
    modes = {}
    for mode in ("vector", "hybrid"):
        rows = []
        for expected in fixture["questions"]:
            # Deliberately serve 17 evidence to a 16 question. The gate must reject it.
            release_key = (
                "pg17" if negative_version and expected["id"] == "q45" else expected["release"]
            )
            run = query(
                store,
                expected["question"],
                replace(
                    config,
                    release=releases[release_key],
                    mode=mode,
                ),
                save=False,
            )
            check = validate(run, expected)
            hit = bool(set(expected["source_ids"]) & {c["id"] for c in run["chunks"]})
            rows.append(
                {
                    "id": expected["id"],
                    "expected": expected,
                    "run": run,
                    "validation": check,
                    "hit_at_5": hit,
                }
            )
        answerable = [r for r in rows if not r["expected"]["abstain"]]
        abstentions = [r for r in rows if r["expected"]["abstain"]]
        latencies = sorted(r["run"]["latency_ms"] for r in rows)
        metrics = {
            "questions": len(rows),
            "answerable": len(answerable),
            "abstentions": len(abstentions),
            "hit_at_5": sum(r["hit_at_5"] for r in answerable) / len(answerable),
            "answer_correctness": sum(r["validation"]["answer_ok"] for r in rows) / len(rows),
            "citation_correctness": sum(r["validation"]["citation_ok"] for r in rows) / len(rows),
            "abstention_accuracy": sum(r["validation"]["passed"] for r in abstentions)
            / len(abstentions),
            "wrong_version_citations": sum(len(r["validation"]["wrong_versions"]) for r in rows),
            "p95_latency_ms": latencies[math.ceil(0.95 * len(latencies)) - 1],
        }
        threshold = 0.90 if mode == "vector" else 0.95
        metrics["gate_threshold"] = threshold
        metrics["passed"] = (
            metrics["hit_at_5"] >= threshold
            and metrics["answer_correctness"] >= threshold
            and metrics["citation_correctness"] >= threshold
            and metrics["abstention_accuracy"] == 1.0
            and metrics["wrong_version_citations"] == 0
            and not any(r["validation"]["unsupported"] for r in rows)
        )
        modes[mode] = {"metrics": metrics, "results": rows}
    diagnosis = diagnosis_benchmark(store, config, releases, fixture)
    passed = all(m["metrics"]["passed"] for m in modes.values()) and (
        diagnosis["accuracy"] == 1.0 and diagnosis["false_positive_rate"] == 0
    )
    return {
        "schema": 1,
        "model_kind": "deterministic-ci-double" if config.provider == "fixture" else "real-ollama",
        "config": config.to_dict(),
        "fixture_digest": digest(fixture),
        "passed": passed,
        "modes": modes,
        "diagnosis": diagnosis,
        "limitations": [
            "Small curated reference set; paired paraphrases are not independent samples.",
            "Answer correctness uses required substrings, not a semantic or human quality score.",
            "Fixture embeddings/generator measure plumbing, version gating and diagnosis only.",
            "p95 excludes corpus publication/model loading and includes retrieval plus generation.",
        ],
    }
