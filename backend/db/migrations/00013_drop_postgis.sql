-- +goose Up
DROP INDEX IF EXISTS idx_document_facts_geo;

DELETE FROM fact_evidences fe
USING content_facts cf
WHERE fe.content_fact_id = cf.id
  AND cf.fact_type = 'geo';

DELETE FROM document_facts
WHERE fact_type = 'geo';

DELETE FROM content_facts
WHERE fact_type = 'geo';

ALTER TABLE content_facts
    DROP COLUMN IF EXISTS value_geo;

ALTER TABLE document_facts
    DROP COLUMN IF EXISTS value_geo;

ALTER TABLE content_facts
    DROP CONSTRAINT IF EXISTS content_facts_fact_type_check;

ALTER TABLE content_facts
    ADD CONSTRAINT content_facts_fact_type_check
    CHECK (fact_type IN ('string', 'number', 'bool', 'json', 'statement'));

ALTER TABLE document_facts
    DROP CONSTRAINT IF EXISTS document_facts_fact_type_check;

ALTER TABLE document_facts
    ADD CONSTRAINT document_facts_fact_type_check
    CHECK (fact_type IN ('string', 'number', 'bool', 'json', 'statement'));

DROP EXTENSION IF EXISTS postgis;

-- +goose Down
SELECT 1;
