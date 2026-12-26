-- +goose Up
-- Add first-class scope and optional numeric range upper bound (value_num_max)
-- to content_facts and document_facts, and migrate legacy "fact:<scope>" keys
-- into clean semantic fact_key + scope columns with recalculated fingerprints.
ALTER TABLE content_facts
    ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS value_num_max DOUBLE PRECISION;

ALTER TABLE document_facts
    ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS value_num_max DOUBLE PRECISION;

CREATE INDEX IF NOT EXISTS idx_document_facts_key_scope_active
    ON document_facts (fact_key, scope)
    WHERE valid_to IS NULL;

-- Migrate legacy content_facts rows whose fact_key starts with 'fact:'.
WITH mapped AS (
    SELECT
        id,
        content_hash,
        profile_name,
        profile_version,
        lower(btrim(substring(fact_key FROM 6))) AS new_scope,
        COALESCE(
            NULLIF(
                left(
                    btrim(
                        regexp_replace(
                            lower(btrim(COALESCE(
                                NULLIF(btrim(value_json->>'subject'), ''),
                                NULLIF(btrim(split_part(COALESCE(value_text, ''), '|', 1)), ''),
                                'statement'
                            ))),
                            '[^a-z0-9]+', '_', 'g'
                        ),
                        '_'
                    ),
                    80
                ),
                ''
            ),
            'statement'
        ) AS new_key,
        substring(
            encode(
                sha256(convert_to(
                    lower(btrim(substring(fact_key FROM 6))) || '|' ||
                    fact_type || '|' ||
                    polarity || '|' ||
                    lower(btrim(COALESCE(value_unit, ''))) || '|' ||
                    CASE fact_type
                        WHEN 'number' THEN COALESCE(value_num::text, '')
                        WHEN 'bool' THEN COALESCE(value_bool::text, '')
                        WHEN 'json' THEN COALESCE(value_json::text, '{}')
                        ELSE lower(btrim(COALESCE(value_text, '')))
                    END,
                    'UTF8'
                )),
                'hex'
            ) FROM 1 FOR 32
        ) AS new_fp
    FROM content_facts
    WHERE fact_key LIKE 'fact:%'
),
ranked AS (
    SELECT
        m.*,
        first_value(m.id) OVER (
            PARTITION BY m.content_hash, m.profile_name, m.profile_version, m.new_key, m.new_fp
            ORDER BY m.id
        ) AS keep_id
    FROM mapped m
),
repoint AS (
    UPDATE fact_evidences fe
    SET content_fact_id = r.keep_id
    FROM ranked r
    WHERE fe.content_fact_id = r.id
      AND r.id <> r.keep_id
),
dedup AS (
    DELETE FROM content_facts cf
    USING ranked r
    WHERE cf.id = r.id
      AND r.id <> r.keep_id
)
UPDATE content_facts cf
SET fact_key = r.new_key,
    scope = r.new_scope,
    value_fingerprint = r.new_fp
FROM ranked r
WHERE cf.id = r.id
  AND r.id = r.keep_id;

-- Migrate legacy active document_facts rows whose fact_key starts with 'fact:'.
WITH mapped AS (
    SELECT
        id,
        document_id,
        lower(btrim(substring(fact_key FROM 6))) AS new_scope,
        COALESCE(
            NULLIF(
                left(
                    btrim(
                        regexp_replace(
                            lower(btrim(COALESCE(
                                NULLIF(btrim(value_json->>'subject'), ''),
                                NULLIF(btrim(split_part(COALESCE(value_text, ''), '|', 1)), ''),
                                'statement'
                            ))),
                            '[^a-z0-9]+', '_', 'g'
                        ),
                        '_'
                    ),
                    80
                ),
                ''
            ),
            'statement'
        ) AS new_key,
        substring(
            encode(
                sha256(convert_to(
                    lower(btrim(substring(fact_key FROM 6))) || '|' ||
                    fact_type || '|' ||
                    polarity || '|' ||
                    lower(btrim(COALESCE(value_unit, ''))) || '|' ||
                    CASE fact_type
                        WHEN 'number' THEN COALESCE(value_num::text, '')
                        WHEN 'bool' THEN COALESCE(value_bool::text, '')
                        WHEN 'json' THEN COALESCE(value_json::text, '{}')
                        ELSE lower(btrim(COALESCE(value_text, '')))
                    END,
                    'UTF8'
                )),
                'hex'
            ) FROM 1 FOR 32
        ) AS new_fp
    FROM document_facts
    WHERE fact_key LIKE 'fact:%'
      AND valid_to IS NULL
),
ranked AS (
    SELECT
        m.*,
        first_value(m.id) OVER (
            PARTITION BY m.document_id, m.new_key, m.new_fp
            ORDER BY m.id
        ) AS keep_id
    FROM mapped m
),
repoint_ev AS (
    UPDATE fact_evidences fe
    SET document_fact_id = r.keep_id
    FROM ranked r
    WHERE fe.document_fact_id = r.id
      AND r.id <> r.keep_id
),
drop_dup_emb AS (
    DELETE FROM embeddings e
    USING ranked r
    WHERE e.document_fact_id = r.id
      AND r.id <> r.keep_id
      AND EXISTS (
          SELECT 1 FROM embeddings keep_e
          WHERE keep_e.document_fact_id = r.keep_id
            AND keep_e.model = e.model
      )
),
repoint_emb AS (
    UPDATE embeddings e
    SET document_fact_id = r.keep_id
    FROM ranked r
    WHERE e.document_fact_id = r.id
      AND r.id <> r.keep_id
),
dedup AS (
    DELETE FROM document_facts df
    USING ranked r
    WHERE df.id = r.id
      AND r.id <> r.keep_id
)
UPDATE document_facts df
SET fact_key = r.new_key,
    scope = r.new_scope,
    value_fingerprint = r.new_fp
FROM ranked r
WHERE df.id = r.id
  AND r.id = r.keep_id;

-- Migrate historical (inactive) document_facts rows.
UPDATE document_facts
SET scope = lower(btrim(substring(fact_key FROM 6))),
    fact_key = COALESCE(
        NULLIF(
            left(
                btrim(
                    regexp_replace(
                        lower(btrim(COALESCE(
                            NULLIF(btrim(value_json->>'subject'), ''),
                            NULLIF(btrim(split_part(COALESCE(value_text, ''), '|', 1)), ''),
                            'statement'
                        ))),
                        '[^a-z0-9]+', '_', 'g'
                    ),
                    '_'
                ),
                80
            ),
            ''
        ),
        'statement'
    ),
    value_fingerprint = substring(
        encode(
            sha256(convert_to(
                lower(btrim(substring(fact_key FROM 6))) || '|' ||
                fact_type || '|' ||
                polarity || '|' ||
                lower(btrim(COALESCE(value_unit, ''))) || '|' ||
                CASE fact_type
                    WHEN 'number' THEN COALESCE(value_num::text, '')
                    WHEN 'bool' THEN COALESCE(value_bool::text, '')
                    WHEN 'json' THEN COALESCE(value_json::text, '{}')
                    ELSE lower(btrim(COALESCE(value_text, '')))
                END,
                'UTF8'
            )),
            'hex'
        ) FROM 1 FOR 32
    )
WHERE fact_key LIKE 'fact:%'
  AND valid_to IS NOT NULL;

-- +goose Down
DROP INDEX IF EXISTS idx_document_facts_key_scope_active;

ALTER TABLE document_facts
    DROP COLUMN IF EXISTS value_num_max,
    DROP COLUMN IF EXISTS scope;

ALTER TABLE content_facts
    DROP COLUMN IF EXISTS value_num_max,
    DROP COLUMN IF EXISTS scope;
