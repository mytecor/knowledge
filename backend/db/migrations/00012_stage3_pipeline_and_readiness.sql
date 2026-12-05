-- +goose Up
CREATE TABLE IF NOT EXISTS fact_embedding_cache (
    model TEXT NOT NULL,
    dims INT NOT NULL CHECK (dims > 0),
    text_hash TEXT NOT NULL,
    embedding vector NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (model, dims, text_hash)
);

-- +goose Down
DROP TABLE IF EXISTS fact_embedding_cache;
