package knowledge

import (
	"encoding/json"
	"fmt"
	"time"
)

// ContentKind represents supported immutable content types.
type ContentKind string

const (
	ContentKindText  ContentKind = "text"
	ContentKindImage ContentKind = "image"
	ContentKindVideo ContentKind = "video"
	ContentKindJSON  ContentKind = "json"
)

// FactType represents typed and free-text fact representations.
type FactType string

const (
	FactTypeString    FactType = "string"
	FactTypeNumber    FactType = "number"
	FactTypeBool      FactType = "bool"
	FactTypeJSON      FactType = "json"
	FactTypeStatement FactType = "statement"
)

// Polarity distinguishes confirming vs refuting facts for 3-valued evaluation.
type Polarity string

const (
	PolarityPositive Polarity = "positive"
	PolarityNegative Polarity = "negative"
)

// ContentInput describes an immutable content unit attached to a document revision.
type ContentInput struct {
	ContentHash string          `json:"content_hash,omitempty"`
	Kind        ContentKind     `json:"kind"`
	Role        string          `json:"role,omitempty"`
	Position    int32           `json:"position,omitempty"`
	MimeType    string          `json:"mime_type,omitempty"`
	MediaRef    string          `json:"media_ref,omitempty"`
	TextBody    string          `json:"text_body,omitempty"`
	JSONBody    json.RawMessage `json:"json_body,omitempty"`
	Metadata    json.RawMessage `json:"metadata,omitempty"`
}

// FactInput is a normalized fact ready for storage (either deterministic or extracted).
type FactInput struct {
	ContentHash string          `json:"content_hash,omitempty"`
	FactKey     string          `json:"fact_key"`
	Scope       string          `json:"scope,omitempty"`
	FactType    FactType        `json:"fact_type"`
	Polarity    Polarity        `json:"polarity,omitempty"`
	ValueText   *string         `json:"value_text,omitempty"`
	ValueNum    *float64        `json:"value_num,omitempty"`
	ValueNumMax *float64        `json:"value_num_max,omitempty"`
	ValueBool   *bool           `json:"value_bool,omitempty"`
	ValueUnit   *string         `json:"value_unit,omitempty"`
	ValueJSON   json.RawMessage `json:"value_json,omitempty"`
	Confidence  float64         `json:"confidence,omitempty"`
	Extractor   string          `json:"extractor,omitempty"`
	Excerpt     string          `json:"excerpt,omitempty"`
}

// ContentExtractionInput supplies pre-extracted profile facts for an attached content unit
// during revision ingestion so knowledge stores and materializes them atomically without
// enqueueing duplicate extraction jobs.
type ContentExtractionInput struct {
	ContentHash    string      `json:"content_hash"`
	ProfileName    string      `json:"profile_name"`
	ProfileVersion int32       `json:"profile_version"`
	Facts          []FactInput `json:"facts"`
}

// IngestRevisionRequest is the payload delivered by scraper (or another producer).
type IngestRevisionRequest struct {
	DocumentID         string                   `json:"document_id"`
	Source             string                   `json:"source,omitempty"`
	SourceRevision     string                   `json:"source_revision"`
	SourceSequence     *int64                   `json:"source_sequence,omitempty"`
	SourceUpdatedAt    *time.Time               `json:"source_updated_at,omitempty"`
	ExpectedRevision   *int32                   `json:"expected_revision,omitempty"`
	RawPayload         json.RawMessage          `json:"raw_payload,omitempty"`
	Contents           []ContentInput           `json:"contents"`
	DeterministicFacts []FactInput              `json:"deterministic_facts,omitempty"`
	Extractions        []ContentExtractionInput `json:"extractions,omitempty"`
}

// IngestRevisionResult summarizes revision application and immediate invalidation.
type IngestRevisionResult struct {
	DocumentID         string   `json:"document_id"`
	RevisionID         int64    `json:"revision_id"`
	RevisionNumber     int32    `json:"revision_number"`
	SourceRevision     string   `json:"source_revision"`
	Idempotent         bool     `json:"idempotent"`
	AddedHashes        []string `json:"added_hashes"`
	KeptHashes         []string `json:"kept_hashes"`
	RemovedHashes      []string `json:"removed_hashes"`
	InvalidatedFactIDs []int64  `json:"invalidated_fact_ids"`
	ReusedFactCount    int      `json:"reused_fact_count"`
	EnqueuedJobCount   int      `json:"enqueued_job_count"`
	EventSeq           *int64   `json:"event_seq,omitempty"`
}

// ApplyExtractionRequest applies extracted facts for a content hash (and optionally a document revision).
type ApplyExtractionRequest struct {
	ContentHash    string      `json:"content_hash"`
	ProfileName    string      `json:"profile_name"`
	ProfileVersion int32       `json:"profile_version"`
	DocumentID     string      `json:"document_id,omitempty"`
	RevisionID     int64       `json:"revision_id,omitempty"`
	Facts          []FactInput `json:"facts"`
}

// ApplyExtractionResult reports whether facts were applied or skipped as stale.
type ApplyExtractionResult struct {
	ContentHash        string  `json:"content_hash"`
	StoredContentRows  int     `json:"stored_content_rows"`
	AppliedDocuments   int     `json:"applied_documents"`
	Stale              bool    `json:"stale"`
	InvalidatedFactIDs []int64 `json:"invalidated_fact_ids,omitempty"`
	EventSeqs          []int64 `json:"event_seqs,omitempty"`
}

// BackfillProfileRequest controls explicit backfill of an extraction profile over existing documents.
type BackfillProfileRequest struct {
	Source      string   `json:"source,omitempty"`
	DocumentIDs []string `json:"document_ids,omitempty"`
	Limit       int32    `json:"limit,omitempty"`
	Force       bool     `json:"force,omitempty"`
}

// BackfillProfileResult summarizes backfill targets reused from cache or enqueued for extraction.
type BackfillProfileResult struct {
	ProfileName    string `json:"profile_name"`
	ProfileVersion int32  `json:"profile_version"`
	MatchedTargets int    `json:"matched_targets"`
	ReusedCount    int    `json:"reused_count"`
	EnqueuedCount  int    `json:"enqueued_count"`
}

// ExtractionProfile defines a versioned extraction profile.
type ExtractionProfile struct {
	Name        string          `json:"name"`
	Version     int32           `json:"version"`
	ContentKind string          `json:"content_kind"`
	Config      json.RawMessage `json:"config"`
	Active      bool            `json:"active"`
	CreatedAt   time.Time       `json:"created_at"`
}

// FactEvidenceView represents an audit record linking a fact to its source content/revision.
type FactEvidenceView struct {
	ID             int64      `json:"id"`
	RevisionID     int64      `json:"revision_id"`
	ContentHash    *string    `json:"content_hash,omitempty"`
	ContentFactID  *int64     `json:"content_fact_id,omitempty"`
	ProfileName    string     `json:"profile_name"`
	ProfileVersion int32      `json:"profile_version"`
	Extractor      string     `json:"extractor"`
	Excerpt        *string    `json:"excerpt,omitempty"`
	Active         bool       `json:"active"`
	CreatedAt      time.Time  `json:"created_at"`
	RevokedAt      *time.Time `json:"revoked_at,omitempty"`
	RevokedReason  *string    `json:"revoked_reason,omitempty"`
}

// FactEmbeddingRef links a FactView to a deduplicated vector entry in
// BatchGetDocumentsResult.EmbeddingVectors (keyed by EmbeddingVectorKey).
type FactEmbeddingRef struct {
	Model    string `json:"model"`
	Dims     int32  `json:"dims"`
	TextHash string `json:"text_hash"`
}

// EmbeddingVectorKey returns the canonical map key for a deduplicated fact vector.
func EmbeddingVectorKey(model string, dims int32, textHash string) string {
	return fmt.Sprintf("%s:%d:%s", model, dims, textHash)
}

// FactView represents a document fact with temporal validity and evidences.
type FactView struct {
	ID                int64              `json:"id"`
	DocumentID        string             `json:"document_id"`
	FactKey           string             `json:"fact_key"`
	Scope             string             `json:"scope,omitempty"`
	FactType          FactType           `json:"fact_type"`
	Polarity          Polarity           `json:"polarity"`
	ValueText         *string            `json:"value_text,omitempty"`
	ValueNum          *float64           `json:"value_num,omitempty"`
	ValueNumMax       *float64           `json:"value_num_max,omitempty"`
	ValueBool         *bool              `json:"value_bool,omitempty"`
	ValueUnit         *string            `json:"value_unit,omitempty"`
	ValueJSON         json.RawMessage    `json:"value_json,omitempty"`
	Confidence        float64            `json:"confidence"`
	ValidFrom         time.Time          `json:"valid_from"`
	ValidTo           *time.Time         `json:"valid_to,omitempty"`
	InvalidatedReason *string            `json:"invalidated_reason,omitempty"`
	Evidences         []FactEvidenceView `json:"evidences,omitempty"`
	Embeddings        []FactEmbeddingRef `json:"embeddings,omitempty"`
}

// ContentView represents a content unit attached to a revision.
type ContentView struct {
	ContentHash string          `json:"content_hash"`
	Role        string          `json:"role"`
	Position    int32           `json:"position"`
	Kind        ContentKind     `json:"kind"`
	MimeType    string          `json:"mime_type,omitempty"`
	MediaRef    *string         `json:"media_ref,omitempty"`
	TextBody    *string         `json:"text_body,omitempty"`
	JSONBody    json.RawMessage `json:"json_body,omitempty"`
	Metadata    json.RawMessage `json:"metadata,omitempty"`
}

// FactSuppressionView represents an active or historical suppression rule on a document.
type FactSuppressionView struct {
	ID               int64      `json:"id"`
	DocumentID       string     `json:"document_id"`
	FactKey          string     `json:"fact_key"`
	ValueFingerprint *string    `json:"value_fingerprint,omitempty"`
	Reason           string     `json:"reason,omitempty"`
	CreatedBy        string     `json:"created_by"`
	Active           bool       `json:"active"`
	CreatedAt        time.Time  `json:"created_at"`
	LiftedAt         *time.Time `json:"lifted_at,omitempty"`
}

// ContentKindProgress summarizes extraction readiness for one content kind in a document.
type ContentKindProgress struct {
	Total   int    `json:"total"`
	Ready   int    `json:"ready"`
	Pending int    `json:"pending"`
	Failed  int    `json:"failed"`
	State   string `json:"state"` // none | ready | partial | pending | error
}

// ProcessingStatus summarizes extraction and fact-embedding readiness for a document's current revision.
type ProcessingStatus struct {
	State           string                         `json:"state"` // ready | partial | pending | error | empty
	ContentsTotal   int                            `json:"contents_total"`
	ByKind          map[string]ContentKindProgress `json:"by_kind,omitempty"`
	EmbeddableFacts int                            `json:"embeddable_facts"`
	EmbeddedFacts   int                            `json:"embedded_facts"`
	EmbeddingFailed int                            `json:"embedding_failed,omitempty"`
}

// DocumentSnapshot is the current or historical view of a document.
type DocumentSnapshot struct {
	DocumentID        string                `json:"document_id"`
	Source            string                `json:"source"`
	CurrentRevisionID *int64                `json:"current_revision_id,omitempty"`
	DeletedAt         *time.Time            `json:"deleted_at,omitempty"`
	Contents          []ContentView         `json:"contents"`
	Facts             []FactView            `json:"facts"`
	Suppressions      []FactSuppressionView `json:"suppressions,omitempty"`
	Processing        *ProcessingStatus     `json:"processing,omitempty"`
}

// AssertDocumentFactsRequest attaches external enrichment or manual facts to an existing document.
type AssertDocumentFactsRequest struct {
	DocumentID   string      `json:"-"`
	Source       string      `json:"source"`                 // actor/enricher profile_name, e.g. "geocoder", "manual"
	ReplaceKeys  []string    `json:"replace_keys,omitempty"` // revoke prior evidences from this source for these fact_keys
	ReplaceAll   bool        `json:"replace_all,omitempty"`  // revoke all prior evidences from this source on this document
	Override     bool        `json:"override,omitempty"`     // suppress competing automated facts for affected fact_keys
	OverrideKeys []string    `json:"override_keys,omitempty"`
	Reason       string      `json:"reason,omitempty"`
	Facts        []FactInput `json:"facts,omitempty"`
}

// AssertDocumentFactsResult summarizes applied external/manual facts and any invalidated facts.
type AssertDocumentFactsResult struct {
	DocumentID         string                `json:"document_id"`
	Source             string                `json:"source"`
	AppliedFacts       []FactView            `json:"applied_facts"`
	InvalidatedFactIDs []int64               `json:"invalidated_fact_ids"`
	Suppressions       []FactSuppressionView `json:"suppressions,omitempty"`
	EventSeq           *int64                `json:"event_seq,omitempty"`
}

// SuppressFactRequest suppresses either a specific fact (by fact_id or fact_key+value_fingerprint)
// or all automated facts for an entire fact_key on a document.
type SuppressFactRequest struct {
	DocumentID       string `json:"-"`
	FactID           *int64 `json:"fact_id,omitempty"`
	FactKey          string `json:"fact_key,omitempty"`
	ValueFingerprint string `json:"value_fingerprint,omitempty"`
	Reason           string `json:"reason,omitempty"`
	CreatedBy        string `json:"created_by,omitempty"`
}

// SuppressFactResult summarizes a newly created suppression and invalidated facts.
type SuppressFactResult struct {
	Suppression        FactSuppressionView `json:"suppression"`
	InvalidatedFactIDs []int64             `json:"invalidated_fact_ids"`
	EventSeq           *int64              `json:"event_seq,omitempty"`
}

// BatchGetDocumentsRequest retrieves multiple document snapshots in one call.
type BatchGetDocumentsRequest struct {
	// Keep all embedding refs but omit vector payloads already held by the replica.
	KnownEmbeddingKeys []string   `json:"known_embedding_keys,omitempty"`
	DocumentIDs        []string   `json:"document_ids"`
	AsOf               *time.Time `json:"as_of,omitempty"`
	IncludeHistory     bool       `json:"include_history,omitempty"`
	IncludeContents    *bool      `json:"include_contents,omitempty"`
	IncludeFacts       *bool      `json:"include_facts,omitempty"`
	IncludeEvidences   *bool      `json:"include_evidences,omitempty"`
	IncludeEmbeddings  bool       `json:"include_embeddings,omitempty"`
	IncludeProcessing  bool       `json:"include_processing,omitempty"`
	FactKeys           []string   `json:"fact_keys,omitempty"`
}

// BatchGetDocumentsResult returns requested document snapshots in input order.
type BatchGetDocumentsResult struct {
	Documents        []DocumentSnapshot   `json:"documents"`
	MissingIDs       []string             `json:"missing_ids"`
	EmbeddingVectors map[string][]float32 `json:"embedding_vectors,omitempty"`
}

// ListDocumentsFilter controls cursor pagination over documents.
type ListDocumentsFilter struct {
	Sources        []string
	AfterID        string
	Limit          int32
	IncludeDeleted bool
}

// DocumentSummary is a lightweight document metadata record returned by GET /v1/documents.
type DocumentSummary struct {
	DocumentID        string     `json:"document_id"`
	Source            string     `json:"source"`
	CurrentRevisionID *int64     `json:"current_revision_id,omitempty"`
	DeletedAt         *time.Time `json:"deleted_at,omitempty"`
	CreatedAt         time.Time  `json:"created_at"`
	UpdatedAt         time.Time  `json:"updated_at"`
}

// DocumentListResult is returned by GET /v1/documents with an MVCC-safe event watermark.
type DocumentListResult struct {
	Documents        []DocumentSummary `json:"documents"`
	NextCursor       string            `json:"next_cursor,omitempty"`
	HasMore          bool              `json:"has_more"`
	SnapshotEventSeq int64             `json:"snapshot_event_seq"`
}

// EmbeddingInput stores a vector embedding for a document fact.
type EmbeddingInput struct {
	TargetKind     string    `json:"target_kind,omitempty"` // fact (default)
	DocumentID     string    `json:"document_id"`
	DocumentFactID *int64    `json:"document_fact_id"`
	ContentHash    string    `json:"content_hash,omitempty"`
	Model          string    `json:"model"`
	Vector         []float32 `json:"vector"`
}

// EventView is a single immutable record in the HTTP Event Stream.
type EventView struct {
	Seq        int64           `json:"seq"`
	EventType  string          `json:"event_type"`
	DocumentID string          `json:"document_id"`
	RevisionID *int64          `json:"revision_id,omitempty"`
	Payload    json.RawMessage `json:"payload"`
	CreatedAt  time.Time       `json:"created_at"`
}

// EventPage is returned by GET /v1/events.
type EventPage struct {
	SupportsKnownEmbeddingKeys bool        `json:"supports_known_embedding_keys,omitempty"`
	Events                     []EventView `json:"events"`
	NextCursor                 int64       `json:"next_cursor"`
}

// JobView represents a single record in extraction_jobs for ops monitoring.
type JobView struct {
	ID             int64      `json:"id"`
	JobKind        string     `json:"job_kind"`
	ContentHash    *string    `json:"content_hash,omitempty"`
	DocumentID     *string    `json:"document_id,omitempty"`
	RevisionID     *int64     `json:"revision_id,omitempty"`
	DocumentFactID *int64     `json:"document_fact_id,omitempty"`
	ProfileName    string     `json:"profile_name"`
	ProfileVersion int32      `json:"profile_version"`
	Status         string     `json:"status"`
	Attempts       int32      `json:"attempts"`
	MaxAttempts    int32      `json:"max_attempts"`
	LastError      *string    `json:"last_error,omitempty"`
	DedupeKey      string     `json:"dedupe_key"`
	BatchID        *int64     `json:"batch_id,omitempty"`
	NextRunAt      time.Time  `json:"next_run_at"`
	LockedUntil    *time.Time `json:"locked_until,omitempty"`
	CreatedAt      time.Time  `json:"created_at"`
	UpdatedAt      time.Time  `json:"updated_at"`
}

// ListJobsFilter filters extraction_jobs for GET /v1/jobs.
type ListJobsFilter struct {
	Status      string
	JobKind     string
	DocumentID  string
	ProfileName string
	Limit       int32
	Offset      int32
}

// JobListResult is returned by GET /v1/jobs.
type JobListResult struct {
	Jobs   []JobView        `json:"jobs"`
	Counts map[string]int64 `json:"counts"`
}

// RetryJobsRequest filters failed or cancelled extraction_jobs to reset to pending.
type RetryJobsRequest struct {
	Status      string `json:"status,omitempty"` // failed (default) | cancelled
	JobKind     string `json:"job_kind,omitempty"`
	DocumentID  string `json:"document_id,omitempty"`
	ProfileName string `json:"profile_name,omitempty"`
	Limit       int32  `json:"limit,omitempty"`
}

// RetryJobsResult summarizes a bulk job retry operation.
type RetryJobsResult struct {
	RetriedCount int     `json:"retried_count"`
	JobIDs       []int64 `json:"job_ids"`
}

// CancelJobRequest carries an optional reason when cancelling a single job.
type CancelJobRequest struct {
	Reason string `json:"reason,omitempty"`
}

// CancelJobsRequest filters pending extraction_jobs to cancel.
type CancelJobsRequest struct {
	JobKind     string `json:"job_kind,omitempty"`
	DocumentID  string `json:"document_id,omitempty"`
	ProfileName string `json:"profile_name,omitempty"`
	Reason      string `json:"reason,omitempty"`
	Limit       int32  `json:"limit,omitempty"`
}

// CancelJobsResult summarizes a bulk job cancellation operation.
type CancelJobsResult struct {
	CancelledCount int     `json:"cancelled_count"`
	JobIDs         []int64 `json:"job_ids"`
}

// ListBatchesFilter filters extraction_batches for GET /v1/batches.
type ListBatchesFilter struct {
	Status      string
	ProfileName string
	Limit       int32
	Offset      int32
}

// BatchView represents a summary record in extraction_batches.
type BatchView struct {
	ID              int64      `json:"id"`
	ProviderBatchID *string    `json:"provider_batch_id,omitempty"`
	InputFileID     *string    `json:"input_file_id,omitempty"`
	OutputFileID    *string    `json:"output_file_id,omitempty"`
	ProfileName     string     `json:"profile_name"`
	ProfileVersion  int32      `json:"profile_version"`
	Model           string     `json:"model"`
	Status          string     `json:"status"`
	LastError       *string    `json:"last_error,omitempty"`
	ItemCount       int64      `json:"item_count"`
	CreatedAt       time.Time  `json:"created_at"`
	UpdatedAt       time.Time  `json:"updated_at"`
	ImportedAt      *time.Time `json:"imported_at,omitempty"`
}

// BatchListResult is returned by GET /v1/batches.
type BatchListResult struct {
	Batches []BatchView      `json:"batches"`
	Counts  map[string]int64 `json:"counts"`
}

// BatchItemView represents a single item inside extraction_batch_items.
type BatchItemView struct {
	RepresentativeID string          `json:"representative_id,omitempty"`
	ReusedHash       string          `json:"reused_hash,omitempty"`
	BatchID          int64           `json:"batch_id"`
	CustomID         string          `json:"custom_id"`
	JobID            int64           `json:"job_id"`
	ContentHash      string          `json:"content_hash"`
	DocumentID       *string         `json:"document_id,omitempty"`
	RevisionID       *int64          `json:"revision_id,omitempty"`
	Status           string          `json:"status"`
	LastError        *string         `json:"last_error,omitempty"`
	RequestBody      json.RawMessage `json:"request_body,omitempty"`
}

// BatchDetail is returned by GET /v1/batches/{id}.
type BatchDetail struct {
	BatchView
	ItemCounts map[string]int64 `json:"item_counts"`
	Items      []BatchItemView  `json:"items"`
}

// MatchState represents 3-valued logic outcome for a condition.
type MatchState string

const (
	MatchMatched    MatchState = "matched"
	MatchNotMatched MatchState = "not_matched"
	MatchUnknown    MatchState = "unknown"
)

// NotMode controls negation semantics when evidence for a condition is absent.
const (
	// NotModeKleene uses strict Kleene 3-valued logic: NOT(unknown) = unknown.
	NotModeKleene = "kleene"
	// NotModeExclude uses set-complement semantics: NOT(unknown) = matched,
	// excluding only documents where the negated predicate matched.
	NotModeExclude = "exclude"
)

// ClientHints carries optional client-computed intermediate stages for hybrid search.
// Untrusted hints are strictly request-scoped and never persisted into shared caches.
type ClientHints struct {
	Spans       *ClientSpans         `json:"spans,omitempty"`
	AST         *QueryAST            `json:"ast,omitempty"`
	VectorSpace string               `json:"vector_space,omitempty"`
	Vectors     map[string][]float32 `json:"vectors,omitempty"`
}

// ClientSpans carries client-extracted polarity spans (stage 1 output, skipping server GLiNER).
type ClientSpans struct {
	Model     string      `json:"model,omitempty"`
	Threshold float64     `json:"threshold,omitempty"`
	Items     []QuerySpan `json:"items"`
}

// PlanTrace reports which query planning stages ran on the client, cache, or server.
type PlanTrace struct {
	GLiNER     string  `json:"gliner"`     // client | server | cache | skipped | disabled
	Embeddings string  `json:"embeddings"` // client | server | cache | mixed | skipped | disabled
	PlanMs     float64 `json:"plan_ms"`
	IndexMs    float64 `json:"index_ms"`
}

// SearchQuery supports natural-language queries (parsed via GLiNER2.5 + batch embeddings),
// optional client-computed hybrid hints, nested boolean conditions (3-valued logic),
// typed filters, vector similarity, content hash lookup, document/source scoping,
// and temporal as_of queries.
type SearchQuery struct {
	Query              string                        `json:"query,omitempty"`
	ClientHints        *ClientHints                  `json:"client_hints,omitempty"`
	Condition          *Condition                    `json:"condition,omitempty"`
	Source             string                        `json:"source,omitempty"`
	Sources            []string                      `json:"sources,omitempty"`
	DocumentIDs        []string                      `json:"document_ids,omitempty"`
	FactKeys           []string                      `json:"fact_keys,omitempty"`
	FactKeyPrefix      string                        `json:"fact_key_prefix,omitempty"`
	UnitConversions    map[string]map[string]float64 `json:"unit_conversions,omitempty"`
	AsOf               *time.Time                    `json:"as_of,omitempty"`
	IncludeUnknown     bool                          `json:"include_unknown,omitempty"`
	IncludePartial     bool                          `json:"include_partial,omitempty"`
	IDsOnly            bool                          `json:"ids_only,omitempty"`
	NotMode            string                        `json:"not_mode,omitempty"` // kleene | exclude
	MinSimilarity      float64                       `json:"min_similarity,omitempty"`
	NegativeSimilarity float64                       `json:"negative_similarity,omitempty"`
	TopK               int                           `json:"top_k,omitempty"`
	Limit              int                           `json:"limit,omitempty"`
	Offset             int                           `json:"offset,omitempty"`
}

// Condition is a recursive boolean or leaf predicate evaluated per document.
type Condition struct {
	// Boolean combinators
	And []*Condition `json:"and,omitempty"`
	Or  []*Condition `json:"or,omitempty"`
	Not *Condition   `json:"not,omitempty"`

	// Exact / typed fact leaf
	FactKey          string   `json:"fact_key,omitempty"`
	FallbackFactKeys []string `json:"fallback_fact_keys,omitempty"`
	Op               string   `json:"op,omitempty"` // eq, neq, gt, gte, lt, lte, between, contains, in
	Value            any      `json:"value,omitempty"`
	ValueMax         *float64 `json:"value_max,omitempty"`
	Unit             string   `json:"unit,omitempty"`

	// Open-schema semantic-key numeric leaf (resolved automatically by knowledge
	// against indexed (fact_key, unit) pairs with zero domain hardcoding).
	FactQuery      string    `json:"fact_query,omitempty"`
	FactVector     []float32 `json:"fact_vector,omitempty"`
	FallbackText   string    `json:"fallback_text,omitempty"`
	FallbackVector []float32 `json:"fallback_vector,omitempty"`

	// Semantic / vector leaf (pgvector cosine similarity)
	Vector *VectorPredicate `json:"vector,omitempty"`

	// Identical content hash leaf
	ContentHash string `json:"content_hash,omitempty"`
}

// VectorPredicate matches documents by fact embedding similarity.
type VectorPredicate struct {
	TargetKind      string    `json:"target_kind,omitempty"` // fact (default)
	Model           string    `json:"model"`
	Vector          []float32 `json:"vector"`
	FactKeys        []string  `json:"fact_keys,omitempty"`
	FactKeyPrefix   string    `json:"fact_key_prefix,omitempty"`
	MinSimilarity   float64   `json:"min_similarity,omitempty"`
	TopK            int       `json:"top_k,omitempty"`
	ResolveCategory bool      `json:"resolve_category,omitempty"` // If true, attempt zero-schema low-cardinality categorical match before vector search
}

// SearchHit is a single document returned by Search.
type SearchHit struct {
	DocumentID      string            `json:"document_id"`
	State           MatchState        `json:"state"`
	Score           float64           `json:"score"`
	Partial         bool              `json:"partial,omitempty"`
	PositiveMatches int               `json:"positive_matches,omitempty"`
	Matches         []MatchedEvidence `json:"matches,omitempty"`
}

// MatchedEvidence explains why a document matched (or was refuted), including
// provenance back to the underlying content unit (e.g. photo media_ref or text excerpt).
type MatchedEvidence struct {
	FactID      int64      `json:"fact_id,omitempty"`
	FactKey     string     `json:"fact_key,omitempty"`
	ValueText   string     `json:"value_text,omitempty"`
	Polarity    Polarity   `json:"polarity,omitempty"`
	State       MatchState `json:"state"`
	Similarity  *float64   `json:"similarity,omitempty"`
	ContentHash string     `json:"content_hash,omitempty"`
	ContentKind string     `json:"content_kind,omitempty"`
	MediaRef    string     `json:"media_ref,omitempty"`
	Excerpt     string     `json:"excerpt,omitempty"`
}

// SearchResult is the response of Search.
type SearchResult struct {
	Total        int         `json:"total"`
	FullCount    int         `json:"full_count"`
	PartialCount int         `json:"partial_count"`
	ParsedQuery  *QueryAST   `json:"parsed_query,omitempty"`
	PlanTrace    *PlanTrace  `json:"plan_trace,omitempty"`
	Hits         []SearchHit `json:"hits"`
}
