-- +goose Up
CREATE TABLE IF NOT EXISTS query_parser_cache (
    cache_key TEXT PRIMARY KEY,
    query_text TEXT NOT NULL,
    ast_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- +goose Down
DROP TABLE IF EXISTS query_parser_cache;
