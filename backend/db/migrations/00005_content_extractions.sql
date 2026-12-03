-- +goose Up
CREATE TABLE content_extractions (
    content_hash TEXT NOT NULL REFERENCES contents(content_hash) ON DELETE CASCADE,
    profile_name TEXT NOT NULL,
    profile_version INT NOT NULL,
    fact_count INT NOT NULL DEFAULT 0,
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (content_hash, profile_name, profile_version)
);

CREATE INDEX idx_content_extractions_profile
    ON content_extractions (profile_name, profile_version);

INSERT INTO content_extractions (content_hash, profile_name, profile_version, fact_count, extracted_at)
SELECT content_hash, profile_name, profile_version, COUNT(*)::int, MAX(created_at)
FROM content_facts
GROUP BY content_hash, profile_name, profile_version
ON CONFLICT (content_hash, profile_name, profile_version) DO NOTHING;

-- +goose Down
DROP TABLE IF EXISTS content_extractions;
