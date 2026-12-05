package knowledge

import (
	"encoding/json"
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
	FactTypeGeo       FactType = "geo"
	FactTypeJSON      FactType = "json"
	FactTypeStatement FactType = "statement"
)

// Polarity distinguishes confirming vs refuting facts for 3-valued evaluation.
type Polarity string

const (
	PolarityPositive Polarity = "positive"
	PolarityNegative Polarity = "negative"
)

// GeoPoint represents a WGS84 latitude/longitude point.
type GeoPoint struct {
	Lat float64 `json:"lat"`
	Lon float64 `json:"lon"`
}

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
	FactType    FactType        `json:"fact_type"`
	Polarity    Polarity        `json:"polarity,omitempty"`
	ValueText   *string         `json:"value_text,omitempty"`
	ValueNum    *float64        `json:"value_num,omitempty"`
	ValueBool   *bool           `json:"value_bool,omitempty"`
	ValueUnit   *string         `json:"value_unit,omitempty"`
	ValueGeo    *GeoPoint       `json:"value_geo,omitempty"`
	ValueJSON   json.RawMessage `json:"value_json,omitempty"`
	Confidence  float64         `json:"confidence,omitempty"`
	Extractor   string          `json:"extractor,omitempty"`
	Excerpt     string          `json:"excerpt,omitempty"`
}

// IngestRevisionRequest is the payload delivered by scraper (or another producer).
type IngestRevisionRequest struct {
	DocumentID         string          `json:"document_id"`
	Source             string          `json:"source,omitempty"`
	SourceRevision     string          `json:"source_revision"`
	RawPayload         json.RawMessage `json:"raw_payload,omitempty"`
	Contents           []ContentInput  `json:"contents"`
	DeterministicFacts []FactInput     `json:"deterministic_facts,omitempty"`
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

// FactView represents a document fact with temporal validity and evidences.
type FactView struct {
	ID                int64              `json:"id"`
	DocumentID        string             `json:"document_id"`
	FactKey           string             `json:"fact_key"`
	FactType          FactType           `json:"fact_type"`
	Polarity          Polarity           `json:"polarity"`
	ValueText         *string            `json:"value_text,omitempty"`
	ValueNum          *float64           `json:"value_num,omitempty"`
	ValueBool         *bool              `json:"value_bool,omitempty"`
	ValueUnit         *string            `json:"value_unit,omitempty"`
	ValueGeo          *GeoPoint          `json:"value_geo,omitempty"`
	ValueJSON         json.RawMessage    `json:"value_json,omitempty"`
	Confidence        float64            `json:"confidence"`
	ValidFrom         time.Time          `json:"valid_from"`
	ValidTo           *time.Time         `json:"valid_to,omitempty"`
	InvalidatedReason *string            `json:"invalidated_reason,omitempty"`
	Evidences         []FactEvidenceView `json:"evidences,omitempty"`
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

// DocumentSnapshot is the current or historical view of a document.
type DocumentSnapshot struct {
	DocumentID        string        `json:"document_id"`
	Source            string        `json:"source"`
	CurrentRevisionID *int64        `json:"current_revision_id,omitempty"`
	DeletedAt         *time.Time    `json:"deleted_at,omitempty"`
	Contents          []ContentView `json:"contents"`
	Facts             []FactView    `json:"facts"`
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
	Events     []EventView `json:"events"`
	NextCursor int64       `json:"next_cursor"`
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
	BatchID     int64           `json:"batch_id"`
	CustomID    string          `json:"custom_id"`
	JobID       int64           `json:"job_id"`
	ContentHash string          `json:"content_hash"`
	DocumentID  *string         `json:"document_id,omitempty"`
	RevisionID  *int64          `json:"revision_id,omitempty"`
	Status      string          `json:"status"`
	LastError   *string         `json:"last_error,omitempty"`
	RequestBody json.RawMessage `json:"request_body,omitempty"`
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

// SearchQuery supports natural-language queries (parsed via GLiNER2.5 + batch embeddings),
// nested boolean conditions (3-valued logic), typed filters, spatial filters,
// vector similarity, content hash lookup, collection scoping, and temporal as_of queries.
type SearchQuery struct {
	Query          string     `json:"query,omitempty"`
	Condition      *Condition `json:"condition,omitempty"`
	Source         string     `json:"source,omitempty"`
	AsOf           *time.Time `json:"as_of,omitempty"`
	IncludeUnknown bool       `json:"include_unknown,omitempty"`
	NotMode        string     `json:"not_mode,omitempty"` // kleene | exclude
	MinSimilarity  float64    `json:"min_similarity,omitempty"`
	TopK           int        `json:"top_k,omitempty"`
	Limit          int        `json:"limit,omitempty"`
	Offset         int        `json:"offset,omitempty"`
}

// Condition is a recursive boolean or leaf predicate evaluated per document.
type Condition struct {
	// Boolean combinators
	And []*Condition `json:"and,omitempty"`
	Or  []*Condition `json:"or,omitempty"`
	Not *Condition   `json:"not,omitempty"`

	// Exact / typed fact leaf
	FactKey string   `json:"fact_key,omitempty"`
	Op      string   `json:"op,omitempty"` // eq, neq, gt, gte, lt, lte, contains
	Value   any      `json:"value,omitempty"`
	Unit    string   `json:"unit,omitempty"`

	// Spatial leaf (PostGIS ST_DWithin)
	GeoNear *GeoNearPredicate `json:"geo_near,omitempty"`

	// Semantic / vector leaf (pgvector cosine similarity)
	Vector *VectorPredicate `json:"vector,omitempty"`

	// Identical content hash leaf
	ContentHash string `json:"content_hash,omitempty"`
}

// GeoNearPredicate matches documents with a geo fact within RadiusMeters of (Lat, Lon).
type GeoNearPredicate struct {
	FactKey      string  `json:"fact_key,omitempty"`
	Lat          float64 `json:"lat"`
	Lon          float64 `json:"lon"`
	RadiusMeters float64 `json:"radius_meters"`
}

// VectorPredicate matches documents by fact embedding similarity.
type VectorPredicate struct {
	TargetKind    string    `json:"target_kind,omitempty"` // fact (default)
	Model         string    `json:"model"`
	Vector        []float32 `json:"vector"`
	MinSimilarity float64   `json:"min_similarity,omitempty"`
	TopK          int       `json:"top_k,omitempty"`
}

// SearchHit is a single document returned by Search.
type SearchHit struct {
	DocumentID string            `json:"document_id"`
	State      MatchState        `json:"state"`
	Score      float64           `json:"score"`
	Matches    []MatchedEvidence `json:"matches,omitempty"`
}

// MatchedEvidence explains why a document matched (or was refuted).
type MatchedEvidence struct {
	FactID     int64      `json:"fact_id,omitempty"`
	FactKey    string     `json:"fact_key,omitempty"`
	ValueText  string     `json:"value_text,omitempty"`
	Polarity   Polarity   `json:"polarity,omitempty"`
	State      MatchState `json:"state"`
	Similarity *float64   `json:"similarity,omitempty"`
	DistanceM  *float64   `json:"distance_meters,omitempty"`
}

// SearchResult is the response of Search.
type SearchResult struct {
	Total       int         `json:"total"`
	ParsedQuery *QueryAST   `json:"parsed_query,omitempty"`
	Hits        []SearchHit `json:"hits"`
}
