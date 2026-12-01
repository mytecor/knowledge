-- name: UpsertExtractionProfile :one
INSERT INTO extraction_profiles (name, version, content_kind, config, active)
VALUES ($1, $2, $3, $4, $5)
ON CONFLICT (name, version) DO UPDATE
SET content_kind = EXCLUDED.content_kind,
    config = EXCLUDED.config,
    active = EXCLUDED.active
RETURNING name, version, content_kind, config, active, created_at;

-- name: GetExtractionProfile :one
SELECT name, version, content_kind, config, active, created_at
FROM extraction_profiles
WHERE name = $1 AND version = $2;

-- name: ListActiveExtractionProfiles :many
SELECT name, version, content_kind, config, active, created_at
FROM extraction_profiles
WHERE active = true
ORDER BY name, version DESC;

-- name: ListExtractionProfiles :many
SELECT name, version, content_kind, config, active, created_at
FROM extraction_profiles
ORDER BY name, version DESC;
