-- +goose Up
ALTER TABLE document_revisions
    ADD COLUMN source_sequence BIGINT,
    ADD COLUMN source_updated_at TIMESTAMPTZ;

CREATE TABLE document_fact_suppressions (
    id BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    fact_key TEXT NOT NULL,
    value_fingerprint TEXT,
    reason TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL DEFAULT 'manual',
    active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    lifted_at TIMESTAMPTZ
);

CREATE UNIQUE INDEX uq_doc_fact_suppression_key_active
    ON document_fact_suppressions (document_id, fact_key)
    WHERE active = true AND value_fingerprint IS NULL;

CREATE UNIQUE INDEX uq_doc_fact_suppression_val_active
    ON document_fact_suppressions (document_id, fact_key, value_fingerprint)
    WHERE active = true AND value_fingerprint IS NOT NULL;

CREATE INDEX idx_doc_fact_suppressions_doc_active
    ON document_fact_suppressions (document_id)
    WHERE active = true;

-- +goose Down
DROP TABLE IF EXISTS document_fact_suppressions;

ALTER TABLE document_revisions
    DROP COLUMN IF EXISTS source_updated_at,
    DROP COLUMN IF EXISTS source_sequence;
