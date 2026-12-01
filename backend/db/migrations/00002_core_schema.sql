-- +goose Up
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT '',
    current_revision_id BIGINT,
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE document_revisions (
    id BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    revision_number INT NOT NULL,
    source_revision TEXT NOT NULL,
    raw_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    received_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, revision_number),
    UNIQUE (document_id, source_revision)
);

ALTER TABLE documents
    ADD CONSTRAINT fk_documents_current_revision
    FOREIGN KEY (current_revision_id) REFERENCES document_revisions(id);

CREATE TABLE contents (
    content_hash TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('text', 'image', 'video', 'json')),
    mime_type TEXT NOT NULL DEFAULT '',
    media_ref TEXT,
    text_body TEXT,
    json_body JSONB,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE revision_contents (
    revision_id BIGINT NOT NULL REFERENCES document_revisions(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL REFERENCES contents(content_hash),
    role TEXT NOT NULL DEFAULT 'default',
    position INT NOT NULL DEFAULT 0,
    PRIMARY KEY (revision_id, content_hash, role, position)
);

CREATE INDEX idx_revision_contents_hash ON revision_contents (content_hash);

CREATE TABLE extraction_profiles (
    name TEXT NOT NULL,
    version INT NOT NULL,
    content_kind TEXT NOT NULL CHECK (content_kind IN ('text', 'image', 'video', 'json', 'any')),
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (name, version)
);

CREATE TABLE content_facts (
    id BIGSERIAL PRIMARY KEY,
    content_hash TEXT NOT NULL REFERENCES contents(content_hash) ON DELETE CASCADE,
    profile_name TEXT NOT NULL,
    profile_version INT NOT NULL,
    fact_key TEXT NOT NULL,
    fact_type TEXT NOT NULL CHECK (fact_type IN ('string', 'number', 'bool', 'geo', 'json', 'statement')),
    polarity TEXT NOT NULL DEFAULT 'positive' CHECK (polarity IN ('positive', 'negative')),
    value_fingerprint TEXT NOT NULL,
    value_text TEXT,
    value_num DOUBLE PRECISION,
    value_bool BOOLEAN,
    value_unit TEXT,
    value_geo geography(Point, 4326),
    value_json JSONB,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    extractor TEXT NOT NULL DEFAULT 'deterministic',
    excerpt TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (content_hash, profile_name, profile_version, fact_key, value_fingerprint)
);

CREATE INDEX idx_content_facts_lookup ON content_facts (content_hash, profile_name, profile_version);

CREATE TABLE document_facts (
    id BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    fact_key TEXT NOT NULL,
    fact_type TEXT NOT NULL CHECK (fact_type IN ('string', 'number', 'bool', 'geo', 'json', 'statement')),
    polarity TEXT NOT NULL DEFAULT 'positive' CHECK (polarity IN ('positive', 'negative')),
    value_fingerprint TEXT NOT NULL,
    value_text TEXT,
    value_num DOUBLE PRECISION,
    value_bool BOOLEAN,
    value_unit TEXT,
    value_geo geography(Point, 4326),
    value_json JSONB,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    valid_from TIMESTAMPTZ NOT NULL DEFAULT now(),
    valid_to TIMESTAMPTZ,
    invalidated_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX uq_document_facts_active
    ON document_facts (document_id, fact_key, value_fingerprint)
    WHERE valid_to IS NULL;

CREATE INDEX idx_document_facts_doc_active
    ON document_facts (document_id)
    WHERE valid_to IS NULL;

CREATE INDEX idx_document_facts_key_num_active
    ON document_facts (fact_key, value_num)
    WHERE valid_to IS NULL AND value_num IS NOT NULL;

CREATE INDEX idx_document_facts_key_text_active
    ON document_facts (fact_key, value_text)
    WHERE valid_to IS NULL AND value_text IS NOT NULL;

CREATE INDEX idx_document_facts_key_bool_active
    ON document_facts (fact_key, value_bool)
    WHERE valid_to IS NULL AND value_bool IS NOT NULL;

CREATE INDEX idx_document_facts_geo
    ON document_facts USING GIST (value_geo)
    WHERE value_geo IS NOT NULL;

CREATE INDEX idx_document_facts_temporal
    ON document_facts (document_id, valid_from, valid_to);

CREATE TABLE fact_evidences (
    id BIGSERIAL PRIMARY KEY,
    document_fact_id BIGINT NOT NULL REFERENCES document_facts(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    revision_id BIGINT NOT NULL REFERENCES document_revisions(id) ON DELETE CASCADE,
    content_hash TEXT REFERENCES contents(content_hash),
    content_fact_id BIGINT REFERENCES content_facts(id),
    profile_name TEXT NOT NULL DEFAULT 'deterministic',
    profile_version INT NOT NULL DEFAULT 1,
    extractor TEXT NOT NULL DEFAULT 'deterministic',
    excerpt TEXT,
    active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at TIMESTAMPTZ,
    revoked_reason TEXT
);

CREATE INDEX idx_fact_evidences_fact_active
    ON fact_evidences (document_fact_id)
    WHERE active = true;

CREATE INDEX idx_fact_evidences_doc_content_active
    ON fact_evidences (document_id, content_hash)
    WHERE active = true;

CREATE TABLE embeddings (
    id BIGSERIAL PRIMARY KEY,
    target_kind TEXT NOT NULL CHECK (target_kind IN ('fact', 'content_text', 'content_image')),
    document_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
    document_fact_id BIGINT REFERENCES document_facts(id) ON DELETE CASCADE,
    content_hash TEXT REFERENCES contents(content_hash) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dims INT NOT NULL CHECK (dims > 0),
    embedding vector NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX uq_embeddings_fact_model
    ON embeddings (document_fact_id, model)
    WHERE document_fact_id IS NOT NULL;

CREATE UNIQUE INDEX uq_embeddings_content_model
    ON embeddings (target_kind, content_hash, model)
    WHERE content_hash IS NOT NULL AND document_fact_id IS NULL;

CREATE INDEX idx_embeddings_model_kind
    ON embeddings (target_kind, model, dims);

CREATE INDEX idx_embeddings_doc
    ON embeddings (document_id)
    WHERE document_id IS NOT NULL;

CREATE TABLE extraction_jobs (
    id BIGSERIAL PRIMARY KEY,
    job_kind TEXT NOT NULL CHECK (job_kind IN ('extract_facts', 'embed_content', 'embed_fact')),
    content_hash TEXT REFERENCES contents(content_hash) ON DELETE CASCADE,
    document_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
    revision_id BIGINT REFERENCES document_revisions(id) ON DELETE CASCADE,
    profile_name TEXT NOT NULL DEFAULT 'default',
    profile_version INT NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'completed', 'failed', 'stale')),
    attempts INT NOT NULL DEFAULT 0,
    last_error TEXT,
    dedupe_key TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX uq_extraction_jobs_active_dedupe
    ON extraction_jobs (dedupe_key)
    WHERE status IN ('pending', 'running');

CREATE INDEX idx_extraction_jobs_pending
    ON extraction_jobs (created_at)
    WHERE status = 'pending';

CREATE TABLE knowledge_events (
    seq BIGSERIAL PRIMARY KEY,
    event_type TEXT NOT NULL,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    revision_id BIGINT REFERENCES document_revisions(id) ON DELETE SET NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_knowledge_events_type_seq
    ON knowledge_events (event_type, seq);

CREATE INDEX idx_knowledge_events_doc_seq
    ON knowledge_events (document_id, seq);

-- +goose Down
DROP TABLE IF EXISTS knowledge_events;
DROP TABLE IF EXISTS extraction_jobs;
DROP TABLE IF EXISTS embeddings;
DROP TABLE IF EXISTS fact_evidences;
DROP TABLE IF EXISTS document_facts;
DROP TABLE IF EXISTS content_facts;
DROP TABLE IF EXISTS extraction_profiles;
DROP TABLE IF EXISTS revision_contents;
DROP TABLE IF EXISTS contents;
ALTER TABLE documents DROP CONSTRAINT IF EXISTS fk_documents_current_revision;
DROP TABLE IF EXISTS document_revisions;
DROP TABLE IF EXISTS documents;
