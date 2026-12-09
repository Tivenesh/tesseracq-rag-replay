"""Optional extension tests: deterministic models and a real PostgreSQL service."""

from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("psycopg")

from rag_timetravel.tesseracq.backend import Store  # noqa: E402
from rag_timetravel.tesseracq.benchmark import benchmark, fixtures  # noqa: E402
from rag_timetravel.tesseracq.investigator import investigate  # noqa: E402
from rag_timetravel.tesseracq.models import Config, Source  # noqa: E402
from rag_timetravel.tesseracq.pipeline import query, replay, validate  # noqa: E402


@pytest.fixture
def store():
    dsn = os.environ.get("RAG_REPLAY_DB")
    if not dsn:
        pytest.skip("set RAG_REPLAY_DB for real pgvector tests")
    backend = Store(dsn)
    backend.init()
    return backend


def release():
    return "test-" + uuid.uuid4().hex


def source():
    return Source(
        "port",
        "port defaults to 5432.",
        "https://www.postgresql.org/docs/17/runtime-config-connection.html",
        "17",
    )


def expected():
    return {"versions": ["17"], "urls": [source().url], "contains": ["5432"]}


def test_fixture_is_fifty_distinct_original_questions():
    fixture = fixtures()
    questions = fixture["questions"]
    assert len(questions) == 50
    assert len({q["question"] for q in questions}) == 50
    assert sum(q["abstain"] for q in questions) == 5
    assert all(q["versions"] for q in questions)


def test_config_rejects_invalid_retrieval_and_provider():
    for kwargs in (
        {"top_k": 0},
        {"mode": "unknown"},
        {"min_score": float("nan")},
        {"provider": "unknown"},
    ):
        with pytest.raises(ValueError):
            Config("test", **kwargs)


def test_duration_rubric_matches_question_intent_and_rejects_date_only():
    fixture = fixtures()
    expectation = fixture["questions"][1]
    citation = fixture["sources"]["pg17"][0]
    run = {
        "citations": [citation],
        "unsupported_citations": [],
        "citation_ids": [citation["id"]],
        "abstained": False,
        "answer": "It limits how long a transaction can run.",
    }
    assert validate(run, expectation)["passed"]
    run["answer"] = "transaction_timeout was introduced in PostgreSQL 17."
    assert not validate(run, expectation)["answer_ok"]


def test_structured_citation_ids_remain_untrusted(store, monkeypatch):
    import rag_timetravel.tesseracq.pipeline as module

    config = Config(release())
    store.publish(config.release, [source()], config)
    generated = {
        "answer": "The port is 5432.",
        "citation_ids": ["port", "fabricated"],
        "raw_response": '{"answer":"The port is 5432."}',
        "parse_error": None,
    }
    monkeypatch.setattr(module, "generate", lambda *args: generated)
    run = query(store, "port", config)
    assert run["generation_evidence"] == generated
    assert run["unsupported_citations"] == ["fabricated"]
    assert not validate(run, expected())["passed"]


def test_atomic_rollback_and_immutable_retry(store):
    config = Config(release())
    # Bad title fails after the release INSERT; the transaction must roll back both.
    with pytest.raises(Exception):
        store.publish(config.release, [replace(source(), title=None)], config)
    with pytest.raises(ValueError, match="unknown release"):
        store.release(config.release)
    fingerprint = store.publish(config.release, [source()], config)
    assert store.publish(config.release, [source()], config) == fingerprint
    with pytest.raises(ValueError, match="immutable"):
        store.publish(config.release, [replace(source(), text="edited")], config)
    assert store.sources(config.release) == [source()]


def test_concurrent_same_release_is_idempotent(store):
    config = Config(release())
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: store.publish(config.release, [source()], config), range(2))
        )
    assert results[0] == results[1]
    assert len(store.sources(config.release)) == 1


def test_saved_history_survives_edited_and_omitted_docs(store):
    config = Config(release())
    store.publish(config.release, [source()], config)
    original = query(store, "What is the default port?", config)
    edited = replace(config, release=release())
    store.publish(edited.release, [replace(source(), text="port defaults to 9999.")], edited)
    omitted = replace(config, release=release())
    store.publish(
        omitted.release, [replace(source(), id="unrelated", text="unrelated evidence")], omitted
    )
    assert "9999" in query(store, "What is the default port?", edited)["answer"]
    assert query(store, "What is the default port?", omitted)["abstained"]
    historical = replay(store, original["id"])
    assert historical["same_chunks"] and historical["same_answer"]
    assert historical["run"]["config"]["release"] == config.release


def test_model_mismatch_rejected(store):
    config = Config(release())
    store.publish(config.release, [source()], config)
    with pytest.raises(ValueError, match="embedding model"):
        query(store, "port", replace(config, embedding_model="different"))


def test_citations_reject_wrong_version_source_and_unsupported(store):
    config = Config(release())
    store.publish(config.release, [source()], config)
    run = query(store, "port", config)
    assert validate(run, expected())["passed"]
    wrong = {**expected(), "versions": ["16"]}
    assert validate(run, wrong)["wrong_versions"] == ["port"]
    wrong = {**expected(), "urls": ["https://example.org/other"]}
    assert not validate(run, wrong)["citation_ok"]
    assert not validate({**run, "unsupported_citations": ["invented"]}, expected())["passed"]


def test_hybrid_uses_keyword_when_question_has_extra_words(store):
    config = Config(release(), top_k=1)
    store.publish(config.release, [source()], config)
    run = query(store, "What is the PostgreSQL 17 default port?", config)
    assert run["chunks"][0]["lexical"] > 0
    assert validate(run, expected())["passed"]


def test_generated_fabricated_or_unreturned_citation_is_rejected(store, monkeypatch):
    import rag_timetravel.tesseracq.pipeline as module

    config = Config(release(), top_k=1)
    store.publish(config.release, [source(), replace(source(), id="other")], config)
    for citation in ("fabricated", "other"):
        monkeypatch.setattr(module, "generate", lambda *args, cite=citation: f"5432 [{cite}]")
        run = query(store, "port", config)
        assert run["chunks"][0]["id"] == "port"
        assert run["unsupported_citations"] == [citation]
        assert not validate(run, expected())["passed"]


def test_replay_rejects_changed_model_artifact(store, monkeypatch):
    import rag_timetravel.tesseracq.pipeline as module

    config = Config(release())
    store.publish(config.release, [source()], config)
    run = query(store, "port", config)
    monkeypatch.setattr(module, "model_versions", lambda _: {"embedding": "changed"})
    with pytest.raises(ValueError, match="model artifact changed"):
        replay(store, run["id"])


def test_investigator_controls_faults_and_unknowns(store):
    config = Config(release())
    store.publish(config.release, [source()], config)
    bad = replace(config, prompt="Always answer ABSTAIN.")
    result = investigate(
        store, "port", config, bad, expected(), order=("prompt", "corpus", "retrieval")
    )
    assert result["status"] == "diagnosed" and result["repairs"] == ["prompt"]
    assert len(result["evidence"]["probes"]) == 3
    assert investigate(store, "port", config, config, expected())["status"] == "no_regression"
    assert investigate(store, "port", bad, bad, expected())["status"] == "inconclusive"
    assert (
        investigate(store, "port", config, replace(bad, provider="ollama"), expected())["status"]
        == "inconclusive"
    )


def test_investigator_preserves_ambiguous_evidence(monkeypatch):
    # Two different one-stage substitutions can each repair the same observed failure.
    # This is a graph-policy test double, independent of the fixture diagnosis labels.
    import rag_timetravel.tesseracq.investigator as module

    good = Config("good", prompt="good")
    bad = Config("bad", prompt="bad")
    monkeypatch.setattr(
        module, "query", lambda _, q, c, save: {"ok": c.release == "good" or c.prompt == "good"}
    )
    monkeypatch.setattr(module, "validate", lambda r, e: {"passed": r["ok"]})
    result = investigate(None, "question", good, bad, {})
    assert result["status"] == "ambiguous"
    assert result["repairs"] == ["corpus", "prompt"]


def test_real_pgvector_fifty_question_gate(store):
    result = benchmark(store, Config("benchmark"))
    assert result["passed"], {k: v["metrics"] for k, v in result["modes"].items()}
    assert result["diagnosis"]["accuracy"] == 1
    assert result["diagnosis"]["false_positive_rate"] == 0


def score_answer(question_id, answer):
    fixture = fixtures()
    expected = next(q for q in fixture["questions"] if q["id"] == question_id)
    citations = [
        s for s in fixture["sources"][expected["release"]] if s["id"] in expected["source_ids"]
    ]
    run = {
        "answer": answer,
        "abstained": answer == "ABSTAIN",
        "citations": citations,
        "citation_ids": [s["id"] for s in citations],
        "unsupported_citations": [],
    }
    return validate(run, expected)


@pytest.mark.parametrize(
    ("question_id", "answer"),
    [
        ("q09", "The default search_path is public only."),
        ("q09", 'The default search_path is "$user" only.'),
        ("q10", "No, the default search_path does not include public."),
        ("q10", "The public schema is not included."),
        ("q23", "No. fsync is not enabled by default."),
        ("q24", "fsync is not on by default."),
        ("q25", "synchronous_commit is not enabled by default."),
        ("q26", "No. synchronous_commit is not enabled initially."),
        ("q27", "full_page_writes is disabled; it can be enabled."),
        ("q28", "No, full_page_writes is not on by default."),
        ("q36", "No, btree cannot serve equality or range predicates."),
        ("q36", "Btree supports equality and range. Btree cannot serve equality predicates."),
        ("q39", "No, EXPLAIN ANALYZE does not execute a statement."),
        ("q39", "EXPLAIN ANALYZE executes it. EXPLAIN ANALYZE does not execute it."),
        ("q43", "pg_dump does not back up a single database."),
        ("q44", "No, pg_dump does not cover one database at a time."),
        ("q45", "It is not available in 15, but is available in PostgreSQL 16."),
        ("q31", "The default port is not 5432."),
    ],
)
def test_rubric_rejects_cited_false_assertions(question_id, answer):
    result = score_answer(question_id, answer)
    assert result["citation_ok"]
    assert not result["answer_ok"], result
    assert not result["passed"]


@pytest.mark.parametrize(
    ("question_id", "answer"),
    [
        ("q09", 'The default search_path is "$user", public.'),
        ("q10", "Yes, the default search_path includes public."),
        ("q23", "Yes. fsync is enabled by default. This does not make every application safe."),
        ("q24", "fsync is not disabled; it is enabled by default."),
        ("q25", "synchronous_commit defaults to on."),
        ("q26", "Yes, synchronous_commit is initially enabled."),
        ("q27", "full_page_writes is on by default."),
        ("q28", "Yes, full_page_writes is enabled initially."),
        ("q36", "Btree supports equality and range, but not every query needs an index."),
        ("q39", "EXPLAIN ANALYZE executes the statement; plain EXPLAIN does not execute it."),
        ("q43", "pg_dump backs up one database; it does not dump every database at once."),
        ("q44", "Yes, pg_dump covers a single database."),
        ("q45", "transaction_timeout is not available in PostgreSQL 16."),
        ("q45", "No."),
    ],
)
def test_rubric_accepts_valid_paraphrases_and_unrelated_negation(question_id, answer):
    assert score_answer(question_id, answer)["passed"]


@pytest.mark.parametrize("question_id", ["q10", "q23", "q26", "q28", "q36", "q39", "q44"])
def test_exact_yes_respects_explicit_question_polarity(question_id):
    assert score_answer(question_id, "Yes")["passed"]
    assert score_answer(question_id, "Yes.")["passed"]
    assert not score_answer(question_id, "No")["passed"]
