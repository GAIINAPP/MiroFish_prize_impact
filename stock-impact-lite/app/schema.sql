-- Zero-Zep local knowledge graph + prediction cache tables for Postgres.
-- Reuses your existing Postgres instance ($0 extra infra).
-- Optional future upgrade:
--   CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS impact_entities (
    entity_id    TEXT PRIMARY KEY,
    entity_type  TEXT NOT NULL,              -- Company | Sector | Exchange | NewsEvent | Topic | QuantDriver
    name         TEXT NOT NULL,
    summary      TEXT NOT NULL DEFAULT '',
    attributes   JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_impact_entities_type
    ON impact_entities (entity_type);

CREATE TABLE IF NOT EXISTS impact_entity_edges (
    edge_id      TEXT PRIMARY KEY,
    source_id    TEXT NOT NULL REFERENCES impact_entities(entity_id) ON DELETE CASCADE,
    target_id    TEXT NOT NULL REFERENCES impact_entities(entity_id) ON DELETE CASCADE,
    edge_type    TEXT NOT NULL,
    fact         TEXT NOT NULL DEFAULT '',
    weight       DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    valid_from   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_to     TIMESTAMPTZ,
    attributes   JSONB NOT NULL DEFAULT '{}'::jsonb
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

CREATE INDEX IF NOT EXISTS idx_impact_cache_symbol_date
    ON impact_prediction_cache (symbol, as_of_date DESC);

