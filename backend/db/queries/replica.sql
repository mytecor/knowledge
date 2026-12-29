-- name: ListReplicaFacts :many
SELECT f.id, f.document_id, f.fact_key, f.value_fingerprint, f.confidence, f.valid_from,
       e.id AS link_id, e.model, e.dims, e.text_hash
FROM document_facts f
LEFT JOIN embeddings e ON e.document_fact_id = f.id
WHERE f.document_id = ANY($1::text[]) AND f.valid_to IS NULL;

-- name: DeleteReplicaFacts :exec
DELETE FROM document_facts WHERE id = ANY($1::bigint[]);

-- name: DeleteReplicaLinks :exec
DELETE FROM embeddings WHERE id = ANY($1::bigint[]);

-- name: UpsertReplicaFact :batchone
INSERT INTO document_facts (document_id, fact_key, scope, fact_type, polarity, value_fingerprint,
                            value_text, value_num, value_num_max, value_bool, value_unit, value_json, confidence, valid_from)
VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
ON CONFLICT (document_id, fact_key, value_fingerprint) WHERE valid_to IS NULL DO UPDATE
SET confidence = EXCLUDED.confidence, valid_from = EXCLUDED.valid_from,
    scope = EXCLUDED.scope, value_num_max = COALESCE(EXCLUDED.value_num_max, document_facts.value_num_max)
RETURNING id;

-- name: UpsertReplicaLink :batchexec
INSERT INTO embeddings (target_kind, document_id, document_fact_id, model, dims, text_hash, embedding)
VALUES ('fact', $1, $2, $3, $4, $5, NULL)
ON CONFLICT (document_fact_id, model) WHERE document_fact_id IS NOT NULL DO UPDATE
SET dims = EXCLUDED.dims, text_hash = EXCLUDED.text_hash, embedding = NULL;

-- name: ListReplicaCachedVectors :many
SELECT c.model, c.dims, c.text_hash,
       CASE WHEN sqlc.arg(with_vectors)::boolean THEN c.embedding::text ELSE '' END AS embedding_text
FROM fact_embedding_cache c
JOIN (
    SELECT DISTINCT e.cache_id
    FROM embeddings e
    WHERE e.document_id = ANY(sqlc.arg(document_ids)::text[])
      AND e.target_kind = 'fact'
      AND e.cache_id IS NOT NULL
) AS requested ON requested.cache_id = c.id;
