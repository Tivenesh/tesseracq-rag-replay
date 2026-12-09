"""Immutable release storage and hybrid retrieval on real PostgreSQL/pgvector.

Parameterized SQL is intentional: release and config checks, atomic publication, and
RRF over precisely the same snapshot live in one transaction. LangChain supplies
the embeddings and generation; no mutable PGVectorStore collection is reused.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .models import Source, embedding_identity, embeddings, tokens


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Store:
    def __init__(self, dsn):
        self.dsn = dsn

    def connect(self):
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def init(self):
        with self.connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tr_releases (
                  id text PRIMARY KEY, digest text NOT NULL, manifest jsonb NOT NULL,
                  created_at timestamptz NOT NULL DEFAULT now());
                CREATE TABLE IF NOT EXISTS tr_chunks (
                  release text REFERENCES tr_releases(id), id text, text text NOT NULL,
                  url text NOT NULL, version text NOT NULL, title text NOT NULL,
                  metadata jsonb NOT NULL, embedding vector NOT NULL,
                  search tsvector GENERATED ALWAYS AS
                    (to_tsvector('english', id || ' ' || title || ' ' || text)) STORED,
                  PRIMARY KEY(release, id));
                CREATE INDEX IF NOT EXISTS tr_chunks_search ON tr_chunks USING gin(search);
                CREATE TABLE IF NOT EXISTS tr_runs (
                  id uuid PRIMARY KEY, payload jsonb NOT NULL,
                  created_at timestamptz NOT NULL DEFAULT now());
            """)

    def publish(self, release, sources, config):
        sources = sorted(sources, key=lambda s: s.id)
        if not sources or len({s.id for s in sources}) != len(sources):
            raise ValueError("release needs nonempty sources with unique IDs")
        if any(
            not s.text.strip() or not s.url.startswith("https://") or not s.version for s in sources
        ):
            raise ValueError("each source needs text, HTTPS source URL and version")
        identity = embedding_identity(config)
        manifest = {"schema": 1, "embedding": identity, "sources": [asdict(s) for s in sources]}
        fingerprint = digest(manifest)
        # Fast immutable retry avoids embedding calls; concurrent retries recheck under lock below.
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT digest FROM tr_releases WHERE id=%s", (release,)
            ).fetchone()
            if existing:
                if existing["digest"] != fingerprint:
                    raise ValueError(
                        "immutable release already exists with different content/config"
                    )
                return fingerprint
        vectors = embeddings(config).embed_documents([s.id + " " + s.text for s in sources])
        dimensions = {len(v) for v in vectors}
        if len(vectors) != len(sources) or len(dimensions) != 1 or not next(iter(dimensions), 0):
            raise ValueError("invalid embedding dimensions/count")
        if any(not math.isfinite(x) for vector in vectors for x in vector):
            raise ValueError("embedding contains nonfinite values")
        manifest["dimensions"] = len(vectors[0])
        with self.connect() as conn:
            # Transaction-level advisory lock serializes same-name publishers. No partial release.
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (release,))
            existing = conn.execute(
                "SELECT digest FROM tr_releases WHERE id=%s", (release,)
            ).fetchone()
            if existing:
                if existing["digest"] != fingerprint:
                    raise ValueError(
                        "immutable release already exists with different content/config"
                    )
                return fingerprint
            conn.execute(
                "INSERT INTO tr_releases VALUES (%s,%s,%s,DEFAULT)",
                (
                    release,
                    fingerprint,
                    Jsonb(manifest),
                ),
            )
            for source, vector in zip(sources, vectors):
                conn.execute(
                    """
                    INSERT INTO tr_chunks
                    (release,id,text,url,version,title,metadata,embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector)
                """,
                    (
                        release,
                        source.id,
                        source.text,
                        source.url,
                        source.version,
                        source.title,
                        Jsonb(source.metadata),
                        str(vector),
                    ),
                )
        return fingerprint

    def release(self, release):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM tr_releases WHERE id=%s", (release,)).fetchone()
        if row is None:
            raise ValueError(f"unknown release: {release}")
        return row

    def retrieve(self, question, config):
        release = self.release(config.release)
        identity = embedding_identity(config)
        if release["manifest"]["embedding"] != identity:
            raise ValueError("query embedding model does not match published release")
        vector = embeddings(config).embed_query(question)
        if len(vector) != release["manifest"]["dimensions"]:
            raise ValueError("query embedding dimension mismatch")
        # Exact vector scan is deliberate for this small reference benchmark. RRF does not
        # pretend cosine and text ranks share a score scale. Both candidate sets are scoped.
        with self.connect() as conn:
            rows = conn.execute(
                """
                WITH candidates AS (
                  SELECT id,text,url,version,title,metadata,
                    1-(embedding <=> %s::vector) AS similarity,
                    ts_rank_cd(search, to_tsquery('english', %s)) AS lexical
                  FROM tr_chunks WHERE release=%s
                ), ranked AS (
                  SELECT *, row_number() OVER(ORDER BY similarity DESC,id) AS vr,
                    row_number() OVER(ORDER BY lexical DESC,id) AS lr FROM candidates
                  WHERE similarity >= %s
                )
                SELECT *, CASE WHEN %s='hybrid'
                    THEN 1.0/(60+vr) + CASE WHEN lexical>0 THEN 1.0/(60+lr) ELSE 0 END
                    ELSE similarity END AS score
                FROM ranked ORDER BY score DESC,id LIMIT %s
            """,
                (
                    str(vector),
                    " | ".join(tokens(question)) or "_empty_",
                    config.release,
                    config.min_score,
                    config.mode,
                    config.top_k,
                ),
            ).fetchall()
        return [{**row, "release": config.release} for row in rows]

    def save_run(self, run):
        with self.connect() as conn:
            conn.execute("INSERT INTO tr_runs(id,payload) VALUES (%s,%s)", (run["id"], Jsonb(run)))

    def run(self, run_id):
        with self.connect() as conn:
            row = conn.execute("SELECT payload FROM tr_runs WHERE id=%s", (run_id,)).fetchone()
        if row is None:
            raise ValueError("unknown run")
        return row["payload"]

    def sources(self, release):
        manifest = self.release(release)["manifest"]
        return [Source(**s) for s in manifest["sources"]]
