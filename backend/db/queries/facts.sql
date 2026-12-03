-- name: UpsertContentFact :one
INSERT INTO content_facts (
    content_hash, profile_name, profile_version,
    fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit, value_geo, value_json,
    confidence, extractor, excerpt
)
VALUES (
    $1, $2, $3,
    $4, $5, $6, $7,
    $8, $9, $10, $11,
    CASE WHEN sqlc.narg('has_geo')::bool THEN ST_SetSRID(ST_MakePoint(sqlc.narg('lon')::float8, sqlc.narg('lat')::float8), 4326)::geography ELSE NULL END,
    $12,
    $13, $14, $15
)
ON CONFLICT (content_hash, profile_name, profile_version, fact_key, value_fingerprint) DO UPDATE
SET confidence = GREATEST(content_facts.confidence, EXCLUDED.confidence),
    excerpt = COALESCE(EXCLUDED.excerpt, content_facts.excerpt)
RETURNING id, content_hash, profile_name, profile_version,
    fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit,
    CASE WHEN value_geo IS NOT NULL THEN ST_Y(value_geo::geometry)::float8 ELSE NULL END AS lat,
    CASE WHEN value_geo IS NOT NULL THEN ST_X(value_geo::geometry)::float8 ELSE NULL END AS lon,
    value_json, confidence, extractor, excerpt, created_at;

-- name: ListContentFactsByHashAndProfile :many
SELECT id, content_hash, profile_name, profile_version,
    fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit,
    CASE WHEN value_geo IS NOT NULL THEN ST_Y(value_geo::geometry)::float8 ELSE NULL END AS lat,
    CASE WHEN value_geo IS NOT NULL THEN ST_X(value_geo::geometry)::float8 ELSE NULL END AS lon,
    value_json, confidence, extractor, excerpt, created_at
FROM content_facts
WHERE content_hash = $1 AND profile_name = $2 AND profile_version = $3
ORDER BY id;

-- name: ListAllContentFactsByHash :many
SELECT id, content_hash, profile_name, profile_version,
    fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit,
    CASE WHEN value_geo IS NOT NULL THEN ST_Y(value_geo::geometry)::float8 ELSE NULL END AS lat,
    CASE WHEN value_geo IS NOT NULL THEN ST_X(value_geo::geometry)::float8 ELSE NULL END AS lon,
    value_json, confidence, extractor, excerpt, created_at
FROM content_facts
WHERE content_hash = $1
ORDER BY id;

-- name: UpsertActiveDocumentFact :one
INSERT INTO document_facts (
    document_id, fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit, value_geo, value_json,
    confidence
)
VALUES (
    $1, $2, $3, $4, $5,
    $6, $7, $8, $9,
    CASE WHEN sqlc.narg('has_geo')::bool THEN ST_SetSRID(ST_MakePoint(sqlc.narg('lon')::float8, sqlc.narg('lat')::float8), 4326)::geography ELSE NULL END,
    $10,
    $11
)
ON CONFLICT (document_id, fact_key, value_fingerprint) WHERE valid_to IS NULL DO UPDATE
SET confidence = GREATEST(document_facts.confidence, EXCLUDED.confidence)
RETURNING id, document_id, fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit,
    CASE WHEN value_geo IS NOT NULL THEN ST_Y(value_geo::geometry)::float8 ELSE NULL END AS lat,
    CASE WHEN value_geo IS NOT NULL THEN ST_X(value_geo::geometry)::float8 ELSE NULL END AS lon,
    value_json, confidence, valid_from, valid_to, invalidated_reason, created_at;

-- name: InsertFactEvidence :one
INSERT INTO fact_evidences (
    document_fact_id, document_id, revision_id, content_hash, content_fact_id,
    profile_name, profile_version, extractor, excerpt
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
RETURNING id, document_fact_id, document_id, revision_id, content_hash, content_fact_id,
    profile_name, profile_version, extractor, excerpt, active, created_at, revoked_at, revoked_reason;

-- name: RevokeEvidencesByContentHashes :execrows
UPDATE fact_evidences
SET active = false,
    revoked_at = now(),
    revoked_reason = $3
WHERE document_id = $1
  AND active = true
  AND content_hash = ANY($2::text[]);

-- name: RevokeAllDocumentEvidences :execrows
UPDATE fact_evidences
SET active = false,
    revoked_at = now(),
    revoked_reason = $2
WHERE document_id = $1
  AND active = true;

-- name: InvalidateUnsupportedDocumentFacts :many
UPDATE document_facts df
SET valid_to = now(),
    invalidated_reason = $2
WHERE df.document_id = $1
  AND df.valid_to IS NULL
  AND NOT EXISTS (
      SELECT 1
      FROM fact_evidences fe
      WHERE fe.document_fact_id = df.id
        AND fe.active = true
  )
RETURNING df.id, df.fact_key, df.value_fingerprint;

-- name: ListActiveDocumentFacts :many
SELECT id, document_id, fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit,
    CASE WHEN value_geo IS NOT NULL THEN ST_Y(value_geo::geometry)::float8 ELSE NULL END AS lat,
    CASE WHEN value_geo IS NOT NULL THEN ST_X(value_geo::geometry)::float8 ELSE NULL END AS lon,
    value_json, confidence, valid_from, valid_to, invalidated_reason, created_at
FROM document_facts
WHERE document_id = $1
  AND valid_to IS NULL
ORDER BY fact_key, id;

-- name: ListDocumentFactsAsOf :many
SELECT id, document_id, fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit,
    CASE WHEN value_geo IS NOT NULL THEN ST_Y(value_geo::geometry)::float8 ELSE NULL END AS lat,
    CASE WHEN value_geo IS NOT NULL THEN ST_X(value_geo::geometry)::float8 ELSE NULL END AS lon,
    value_json, confidence, valid_from, valid_to, invalidated_reason, created_at
FROM document_facts
WHERE document_id = $1
  AND valid_from <= $2
  AND (valid_to IS NULL OR valid_to > $2)
ORDER BY fact_key, id;

-- name: ListDocumentFactHistory :many
SELECT id, document_id, fact_key, fact_type, polarity, value_fingerprint,
    value_text, value_num, value_bool, value_unit,
    CASE WHEN value_geo IS NOT NULL THEN ST_Y(value_geo::geometry)::float8 ELSE NULL END AS lat,
    CASE WHEN value_geo IS NOT NULL THEN ST_X(value_geo::geometry)::float8 ELSE NULL END AS lon,
    value_json, confidence, valid_from, valid_to, invalidated_reason, created_at
FROM document_facts
WHERE document_id = $1
ORDER BY valid_from DESC, id DESC;

-- name: ListEvidencesByDocumentFactIDs :many
SELECT id, document_fact_id, document_id, revision_id, content_hash, content_fact_id,
    profile_name, profile_version, extractor, excerpt, active, created_at, revoked_at, revoked_reason
FROM fact_evidences
WHERE document_fact_id = ANY($1::bigint[])
ORDER BY id;

-- name: UpsertContentExtraction :exec
INSERT INTO content_extractions (content_hash, profile_name, profile_version, fact_count, extracted_at)
VALUES ($1, $2, $3, $4, now())
ON CONFLICT (content_hash, profile_name, profile_version) DO UPDATE
SET fact_count = EXCLUDED.fact_count,
    extracted_at = now();

-- name: ListContentExtractionsByHash :many
SELECT content_hash, profile_name, profile_version, fact_count, extracted_at
FROM content_extractions
WHERE content_hash = $1;

-- name: GetContentExtraction :one
SELECT content_hash, profile_name, profile_version, fact_count, extracted_at
FROM content_extractions
WHERE content_hash = $1 AND profile_name = $2 AND profile_version = $3;

-- name: RevokeSupersededProfileEvidences :execrows
UPDATE fact_evidences
SET active = false,
    revoked_at = now(),
    revoked_reason = $5
WHERE document_id = $1
  AND content_hash = $2
  AND profile_name = $3
  AND profile_version <> $4
  AND active = true;
