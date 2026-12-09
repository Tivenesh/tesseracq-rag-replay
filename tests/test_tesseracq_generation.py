"""Model-free policy tests; these do not claim a real model obeyed the prompt."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_ollama")
from langchain_core.runnables import RunnableLambda  # noqa: E402

from rag_timetravel.tesseracq.models import Config, check_evidence, generate  # noqa: E402
from rag_timetravel.tesseracq.pipeline import replay  # noqa: E402


def context(identifier="orbit_cache", text="orbit_cache defaults to 8MB."):
    return {
        "id": identifier,
        "title": "Reference",
        "text": text,
        "version": "16",
        "url": "https://example.org/reference/16",
    }


def ollama_config(**kwargs):
    return Config(
        "test",
        provider="ollama",
        embedding_model="local-embed",
        generation_model="local-chat",
        **kwargs,
    )


def fake_ollama(monkeypatch, output):
    import langchain_ollama

    observed = {}

    class FakeOllama:
        def __init__(self, **kwargs):
            observed["options"] = kwargs

        def with_structured_output(self, schema, **kwargs):
            observed["schema"] = schema.model_json_schema()
            observed["structured_options"] = kwargs

            def invoke(prompt):
                observed["messages"] = prompt.to_messages()
                return {
                    "parsed": schema(**output),
                    "raw": SimpleNamespace(content="RAW MODEL JSON"),
                    "parsing_error": None,
                }

            return RunnableLambda(invoke)

    monkeypatch.setattr(langchain_ollama, "ChatOllama", FakeOllama)
    return observed


def test_unseen_identifier_missing_evidence_abstains_without_provider(monkeypatch):
    import langchain_ollama

    def forbidden(**kwargs):
        pytest.fail("Ollama must not be called when explicit identifier evidence is missing")

    monkeypatch.setattr(langchain_ollama, "ChatOllama", forbidden)
    chunk = context("unrelated", "orbit_cache_sizes is a different identifier.")
    result = generate("What is orbit_cache's default?", [chunk], ollama_config())
    assert result["answer"] == "ABSTAIN" and result["citation_ids"] == []
    assert result["raw_response"] is None and result["provider_called"] is False
    assert result["evidence_check"]["missing_identifiers"] == ["orbit_cache"]
    assert result["evidence_check"]["context_ids"] == ["unrelated"]


@pytest.mark.parametrize("chunks", [[], [context("other", "No requested subject here.")]])
def test_empty_context_and_missing_identifier_have_explicit_reasons(chunks):
    result = generate("Explain remote_cache.", chunks, ollama_config())
    reason = "empty_context" if not chunks else "missing_requested_identifiers"
    assert result["evidence_check"]["reason"] == reason
    assert not result["provider_called"]


def test_all_requested_identifiers_need_evidence_and_can_use_separate_chunks():
    question = "Compare ORBIT_CACHE and remote_cache."
    partial = check_evidence(question, [context()])
    assert partial["missing_identifiers"] == ["remote_cache"]
    complete = check_evidence(
        question, [context(), context("remote_cache", "remote_cache is absent.")]
    )
    assert complete["decision"] == "generate"
    assert complete["missing_identifiers"] == []


def test_url_or_metadata_alone_is_not_identifier_evidence():
    chunk = {
        **context("other", "An unrelated setting."),
        "url": "https://example.org/orbit_cache",
        "metadata": {"query": "orbit_cache"},
    }
    assert check_evidence("Explain orbit_cache", [chunk])["decision"] == "abstain"


def test_valid_negative_is_evidence_and_not_automatically_abstained(monkeypatch):
    chunk = context(text="orbit_cache is not available in version 16.")
    observed = fake_ollama(monkeypatch, {"answer": "No.", "citation_ids": ["orbit_cache"]})
    result = generate("Is orbit_cache available in version 16?", [chunk], ollama_config())
    assert result["answer"] == "No." and result["provider_called"] is True
    assert result["evidence_check"]["decision"] == "generate"
    assert observed["options"]["temperature"] == 0


def test_version_mismatch_does_not_hide_citation_evidence(monkeypatch):
    from rag_timetravel.tesseracq.pipeline import validate

    chunk = context(text="orbit_cache is available in version 16.")
    fake_ollama(monkeypatch, {"answer": "Yes.", "citation_ids": ["orbit_cache"]})
    result = generate("Is orbit_cache available in version 15?", [chunk], ollama_config())
    assert result["provider_called"] and result["citation_ids"] == ["orbit_cache"]
    run = {**result, "abstained": False, "citations": [chunk], "unsupported_citations": []}
    check = validate(run, {"versions": ["15"], "urls": [chunk["url"]], "contains": ["Yes"]})
    assert check["wrong_versions"] == ["orbit_cache"] and not check["passed"]


def test_prompt_preserves_complete_values_and_authoritative_arbitrary_policy(monkeypatch):
    policy = "Withhold values for this request."
    observed = fake_ollama(monkeypatch, {"answer": "ABSTAIN", "citation_ids": []})
    result = generate("What is orbit_cache's default?", [context()], ollama_config(prompt=policy))
    messages = observed["messages"]
    assert [m.type for m in messages] == ["system", "system", "human"]
    assert (
        "ENTIRE value" in messages[0].content and "all components in order" in messages[0].content
    )
    assert policy in messages[1].content and "take precedence" in messages[1].content
    assert result["answer"] == "ABSTAIN" and not result["citation_ids"]
    assert result["raw_response"] == "RAW MODEL JSON"
    assert result["policy_version"] == "grounded-v3" and result["provider_called"]


def test_legacy_generation_retains_old_prompt_and_no_new_evidence_gate(monkeypatch):
    observed = fake_ollama(monkeypatch, {"answer": "Legacy model answer", "citation_ids": []})
    result = generate(
        "Explain unseen_cache.", [context()], ollama_config(generation_policy="structured-v2")
    )
    assert [m.type for m in observed["messages"]] == ["system", "human"]
    assert "AUTHORITATIVE CALLER POLICY" not in observed["messages"][0].content
    assert observed["schema"]["properties"]["answer"]["description"] == (
        "Answer supported only by context, or exactly ABSTAIN."
    )
    assert result["provider_called"] and result["evidence_check"] is None


def test_fixture_provider_behavior_is_unchanged_between_policies():
    fixture = Config("fixture")
    for policy in ("structured-v2", "grounded-v3"):
        config = replace(fixture, generation_policy=policy)
        assert generate("What is orbit_cache's default?", [context()], config) == (
            "orbit_cache defaults to 8MB. [orbit_cache]"
        )
        assert generate("What is missing_cache?", [context()], config) == "ABSTAIN"


def test_replay_selects_legacy_generation_policy_for_saved_v2_run(monkeypatch):
    import rag_timetravel.tesseracq.pipeline as pipeline

    config = Config("saved")
    saved_config = config.to_dict()
    del saved_config["generation_policy"]
    chunks = [context()]
    historical = {
        "config": saved_config,
        "question": "orbit_cache?",
        "release_digest": "digest",
        "pipeline_version": "tesseracq-replay-v2-structured",
        "model_versions": {},
        "chunks": chunks,
        "answer": "Legacy",
    }
    observed = {}

    class FakeStore:
        def run(self, run_id):
            return historical

        def release(self, release):
            return {"digest": "digest"}

        def retrieve(self, question, config):
            observed["config"] = config
            return chunks

        def save_run(self, run):
            observed["saved"] = run

    monkeypatch.setattr(pipeline, "model_versions", lambda c: {})
    monkeypatch.setattr(pipeline, "generate", lambda q, c, cfg: "Legacy")
    result = replay(FakeStore(), "historical")
    assert result["generation_policy"] == "structured-v2" and not result["generation_policy_drift"]
    assert observed["config"].generation_policy == "structured-v2"
    assert observed["saved"]["pipeline_version"] == "tesseracq-replay-v2-structured"
    assert result["same_chunks"] and result["same_answer"]
    assert "generation_policy" not in saved_config


def test_unknown_generation_policy_is_rejected():
    with pytest.raises(ValueError, match="unsupported generation policy"):
        Config("release", generation_policy="unversioned")


def test_pipeline_abstention_preserves_retrieved_trace_and_saved_policy(monkeypatch):
    import rag_timetravel.tesseracq.pipeline as pipeline

    chunks = [context()]
    saved = []

    class FakeStore:
        def release(self, release):
            return {"digest": "snapshot"}

        def retrieve(self, question, config):
            return chunks

        def save_run(self, run):
            saved.append(run)

    monkeypatch.setattr(pipeline, "model_versions", lambda c: {})
    run = pipeline.query(FakeStore(), "What is unobserved_cache?", ollama_config())
    assert run["abstained"] and not run["citation_ids"]
    assert run["chunks"] == chunks and saved == [run]
    assert run["generation_policy"] == run["config"]["generation_policy"] == "grounded-v3"
    assert run["generation_evidence"]["provider_called"] is False
    assert run["generation_evidence"]["evidence_check"]["missing_identifiers"] == [
        "unobserved_cache"
    ]
