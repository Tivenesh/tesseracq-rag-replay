"""CLI extension; upstream rag-timetravel entry point is unchanged."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Versioned PostgreSQL RAG replay and investigation"
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("RAG_REPLAY_DB"),
        help="PostgreSQL DSN; prefer RAG_REPLAY_DB instead of command history",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Create extension and isolated tr_* tables")
    publish = sub.add_parser("publish", help="Atomically publish an immutable source JSON array")
    publish.add_argument("release")
    publish.add_argument("sources", type=Path)
    publish.add_argument("--config", type=Path, required=True)
    query = sub.add_parser("query", help="Query and save release, config, citations and answer")
    query.add_argument("question")
    query.add_argument("--config", type=Path, required=True)
    replay = sub.add_parser(
        "replay", help="Replay a saved run with its historical release and config"
    )
    replay.add_argument("run_id")
    investigate = sub.add_parser(
        "investigate", help="Compare good and failing configs using LangGraph"
    )
    investigate.add_argument("question")
    investigate.add_argument("--good", type=Path, required=True)
    investigate.add_argument("--bad", type=Path, required=True)
    investigate.add_argument("--expected", type=Path, required=True)
    investigate.add_argument("--order", default="corpus,retrieval,prompt")
    bench = sub.add_parser("benchmark", help="Run 50 original questions in vector and hybrid modes")
    bench.add_argument("--provider", choices=["fixture", "ollama"], default="fixture")
    bench.add_argument(
        "--ollama-url", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    )
    bench.add_argument("--embedding-model")
    bench.add_argument("--generation-model")
    bench.add_argument(
        "--negative-version", action="store_true", help="Inject 17 citations into a 16 question"
    )
    bench.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.database_url:
        parser.error("set RAG_REPLAY_DB or --database-url")
    try:
        from .backend import Store
        from .benchmark import benchmark
        from .investigator import investigate as diagnose
        from .models import Config, Source
        from .pipeline import query as run_query
        from .pipeline import replay as replay_run
    except ImportError as exc:
        parser.error(f"install rag-timetravel[replay] with Python >=3.11: {exc}")

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    store = Store(args.database_url)
    store.init()
    try:
        if args.command == "init":
            result = {"initialized": True}
        elif args.command == "publish":
            config = Config(**read(args.config))
            result = {
                "release": args.release,
                "digest": store.publish(
                    args.release,
                    [Source(**s) for s in read(args.sources)],
                    config,
                ),
            }
        elif args.command == "query":
            result = run_query(store, args.question, Config(**read(args.config)))
        elif args.command == "replay":
            result = replay_run(store, args.run_id)
        elif args.command == "investigate":
            result = diagnose(
                store,
                args.question,
                Config(**read(args.good)),
                Config(**read(args.bad)),
                read(args.expected),
                args.order.split(","),
            )
        else:
            ollama = args.provider == "ollama"
            config = Config(
                release="benchmark",
                provider=args.provider,
                embedding_model=args.embedding_model
                or ("all-minilm" if ollama else "token-hash-v1"),
                generation_model=args.generation_model
                or ("qwen2.5:1.5b" if ollama else "extractive-v1"),
                base_url=args.ollama_url,
            )
            result = benchmark(store, config, args.negative_version)
            if args.output:
                args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            summary = {
                "passed": result["passed"],
                "model_kind": result["model_kind"],
                "modes": {k: v["metrics"] for k, v in result["modes"].items()},
                "diagnosis": {k: v for k, v in result["diagnosis"].items() if k != "results"},
            }
            print(json.dumps(summary, indent=2))
            raise SystemExit(0 if result["passed"] else 1)
        print(json.dumps(result, indent=2, default=str))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
