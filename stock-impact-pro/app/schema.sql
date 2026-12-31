-- Optional Postgres schema for zero-Zep temporal graph + prediction cache.
-- (When ENABLE_PG_PERSISTENCE=false, stock-impact-pro uses built-in SQLite at $0 cost.)

CREATE TABLE IF NOT EXISTS impact_entities (
    entity_id    TEXT PRIMARY KEY,
    entity_type  TEXT NOT NULL,
    name         TEXT NOT NULL,
    summary      TEXT NOT NULL DEFAULT '',
    attributes   JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS impact_entity_edges (
    edge_id      TEXT PRIMARY KEY,
    source_id    TEXT NOT NULL REFERENCES impact_entities(entity_id) ON DELETE CASCADE,
    target_id    TEXT NOT NULL REFERENCES impact_entities(entity_id) ON DELETE CASCADE,
    edge_type    TEXT NOT NULL,
    fact         TEXT NOT NULL DEFAULT '',
    weight       DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    valid_from   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_to     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_impact_edges_source ON impact_entity_edges (source_id);
CREATE INDEX IF NOT EXISTS idx_impact_edges_target ON impact_entity_edges (target_id);
CREATE INDEX IF NOT EXISTS idx_impact_edges_valid  ON impact_entity_edges (valid_from DESC);

CREATE TABLE IF NOT EXISTS impact_prediction_cache (
    cache_key       TEXT PRIMARY KEY,
    symbol          TEXT NOT NULL,
    horizon_days    INTEGER NOT NULL,
    as_of_date      TEXT NOT NULL,
    payload         JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Optional pgvector semantic analog table (uncomment after enabling extension):
--   CREATE EXTENSION IF NOT EXISTS vector;
--
-- CREATE TABLE IF NOT EXISTS impact_news_embeddings (
--     news_id      TEXT PRIMARY KEY,
--     symbol       TEXT NOT NULL,
--     published_at TIMESTAMPTZ NOT NULL,
--     headline     TEXT NOT NULL,
--     sentiment    TEXT,
--     impact       DOUBLE PRECISION,
--     embedding    vector(768)
-- );
--
-- CREATE INDEX IF NOT EXISTS idx_impact_news_emb_symbol
--     ON impact_news_embeddings (symbol, published_at DESC);

