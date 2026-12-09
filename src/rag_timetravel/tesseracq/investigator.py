"""Bounded LangGraph counterfactual diagnosis, with observable validation evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .models import Config
from .pipeline import query, validate

STAGES = ("corpus", "retrieval", "prompt")


class Investigation(TypedDict, total=False):
    cursor: int
    probes: list[dict]
    baseline: dict
    candidate: dict


def investigate(store, question, good, bad, expected, order=STAGES):
    if set(order) != set(STAGES) or len(order) != 3:
        raise ValueError("probe order must contain corpus, retrieval, prompt exactly once")
    # Model changes are not one of the supported counterfactual stages.
    fixed = ("provider", "embedding_model", "generation_model", "base_url", "generation_policy")
    if any(getattr(good, key) != getattr(bad, key) for key in fixed):
        return {
            "status": "inconclusive",
            "reason": "model/provider/generation policy changed",
            "probes": [],
        }

    def execute(config):
        try:
            run = query(store, question, config, save=False)
            return {"config": config.to_dict(), "run": run, "validation": validate(run, expected)}
        except Exception as exc:
            return {"config": config.to_dict(), "error": f"{type(exc).__name__}: {exc}"}

    def start(_):
        return {"cursor": 0, "probes": [], "baseline": execute(good), "candidate": execute(bad)}

    def probe(state):
        stage = order[state["cursor"]]
        updates = {
            "corpus": {"release": good.release},
            "retrieval": {"mode": good.mode, "top_k": good.top_k, "min_score": good.min_score},
            "prompt": {"prompt": good.prompt},
        }[stage]
        result = execute(replace(bad, **updates))
        result["stage"] = stage
        result["changed"] = any(getattr(bad, key) != value for key, value in updates.items())
        return {"probes": state["probes"] + [result], "cursor": state["cursor"] + 1}

    def route(state):
        baseline = state["baseline"].get("validation", {}).get("passed")
        candidate = state["candidate"].get("validation", {}).get("passed")
        return "probe" if baseline and candidate is False and state["cursor"] < len(order) else END

    graph = StateGraph(Investigation)
    graph.add_node("baseline", start)
    graph.add_node("probe", probe)
    graph.add_edge(START, "baseline")
    graph.add_conditional_edges("baseline", route)
    graph.add_conditional_edges("probe", route)
    result = graph.compile().invoke({}, {"recursion_limit": 12})
    base = result["baseline"].get("validation", {}).get("passed")
    candidate = result["candidate"].get("validation", {}).get("passed")
    repairs = [
        p["stage"]
        for p in result["probes"]
        if p["changed"] and p.get("validation", {}).get("passed")
    ]
    if not base or candidate is None:
        status = "inconclusive"
    elif candidate:
        status = "no_regression"
    elif len(repairs) > 1:
        status = "ambiguous"
    elif repairs:
        status = "diagnosed"
    else:
        status = "inconclusive"
    return {
        "status": status,
        "repairs": repairs,
        "evidence": result,
        "interpretation": "One-stage repairs are evidence of sufficiency, not proof of sole cause.",
    }


def trace_baseline(good: Config, bad: Config):
    """Trace-only comparator: report all changed stages, without counterfactual execution."""
    changed = []
    for stage, keys in {
        "corpus": ("release",),
        "retrieval": ("mode", "top_k", "min_score"),
        "prompt": ("prompt",),
    }.items():
        if any(getattr(good, k) != getattr(bad, k) for k in keys):
            changed.append(stage)
    return changed
