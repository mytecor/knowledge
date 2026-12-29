package knowledge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

var (
	ErrNotFound     = errors.New("not found")
	ErrInvalidInput = errors.New("invalid input")
	ErrConflict     = errors.New("conflict")
)

// Service implements the core knowledge engine: ingestion, revision diffing,
// dependency-based invalidation, temporal fact storage, search, and event stream.
type Service struct {
	pool           *pgxpool.Pool
	queries        *db.Queries
	embeddingModel string
	embeddingDims  int32
	vectorSpace    string
	queryParser    QueryParser
	queryEmbedder  FactEmbedder
	opClassifier   *SemanticOperatorClassifier

	nlFlightMu sync.Mutex
	nlFlights  map[string]*nlQueryFlight

	vecTextCache *vecTextLRUCache
	postingsIdx  *memPostingsIndex
	scalarIdx    *memScalarIndex
	vecIdx       *memVectorIndex

	openNumMu       sync.Mutex
	openNumResolver *OpenNumericResolver
}

type nlQueryFlight struct {
	done    chan struct{}
	ast     *QueryAST
	vectors map[string][]float32
	err     error
}

// NewService constructs a Service backed by PostgreSQL.
func NewService(pool *pgxpool.Pool) *Service {
	return &Service{
		pool:    pool,
		queries: db.New(pool),
	}
}

// SetEmbeddingConfig enables automatic embed_fact job enqueueing for active
// statement/string facts. Passing an empty model disables automatic enqueueing.
func (s *Service) SetEmbeddingConfig(model string, dims int32) {
	s.embeddingModel = strings.TrimSpace(model)
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	s.embeddingDims = dims
}

// SetVectorSpace sets an optional vector-space compatibility identifier validated
// against ClientHints.VectorSpace when provided by clients.
func (s *Service) SetVectorSpace(space string) {
	s.vectorSpace = strings.TrimSpace(space)
}

// EnableVecTextCache enables the in-memory LRU cache for exact vector-to-fact
// text_hash matches across Search requests. Pass ttl <= 0 for the default 5m TTL.
func (s *Service) EnableVecTextCache(ttl time.Duration) {
	if ttl <= 0 {
		ttl = vecTextCacheTTL
	}
	s.vecTextCache = newVecTextLRUCache(vecTextCacheCap, vecTextCacheMaxItems, vecTextCacheMaxEntry, ttl)
}

// EnablePostingsIndex ensures the search_fact_postings projection schema and
// triggers exist, initializes the in-memory CSR postings and scalar fact indexes,
// and warms them asynchronously in the background.
func (s *Service) EnablePostingsIndex(ctx context.Context) error {
	if err := EnsurePostingsSchema(ctx, s.pool); err != nil {
		return err
	}
	if s.postingsIdx == nil {
		s.postingsIdx = newMemPostingsIndex(s.pool)
	}
	if s.scalarIdx == nil {
		s.scalarIdx = newMemScalarIndex(s.pool)
	}
	s.postingsIdx.WarmAsync(ctx)
	s.scalarIdx.WarmAsync(ctx)
	return nil
}

// WaitAcceleratorsReady blocks until any enabled in-memory search indexes
// (postings, scalar, int8 vector) have completed their initial load.
func (s *Service) WaitAcceleratorsReady(ctx context.Context) error {
	if s.postingsIdx != nil {
		if _, err := s.postingsIdx.Sync(ctx); err != nil {
			return err
		}
	}
	if s.scalarIdx != nil {
		if _, err := s.scalarIdx.Sync(ctx); err != nil {
			return err
		}
	}
	if s.vecIdx != nil {
		if _, err := s.vecIdx.Sync(ctx); err != nil {
			return err
		}
	}
	return nil
}

// EnableVectorIndex initializes the in-memory int8-quantized fact vector matrix
// (with exact halfvec boundary re-scoring) and warms it asynchronously.
func (s *Service) EnableVectorIndex(ctx context.Context) {
	if s.vecIdx == nil {
		s.vecIdx = newMemVectorIndex(s.pool)
	}
	s.vecIdx.WarmAsync(ctx)
}

// SetSearchPipeline wires the natural-language query parser (GLiNER2.5) and
// query leaf batch embedder (EmbeddingGemma) used by Search when SearchQuery.Query is set.
func (s *Service) SetSearchPipeline(parser QueryParser, embedder FactEmbedder) {
	s.queryParser = parser
	s.queryEmbedder = embedder
	s.opClassifier = nil
	if gp, ok := parser.(*GLiNERQueryParser); ok && gp != nil && gp.opClassifier != nil {
		s.opClassifier = gp.opClassifier
	} else if embedder != nil && s.embeddingModel != "" {
		dims := int(s.embeddingDims)
		if dims <= 0 {
			dims = llmclient.DefaultEmbeddingDims
		}
		s.opClassifier = NewSemanticOperatorClassifier(embedder, s.embeddingModel, dims)
	}
}

// ParseQuery parses a natural-language query into a recursive boolean QueryAST
// (using persistent query_parser_cache and singleflight deduplication when backed by PostgreSQL).
func (s *Service) ParseQuery(ctx context.Context, query string) (*QueryAST, error) {
	if s.queryParser == nil {
		return nil, fmt.Errorf("natural-language query parser is not configured")
	}
	ast, _, err := s.resolveNLQuery(ctx, query, false)
	return ast, err
}

// Ping verifies database connectivity.
func (s *Service) Ping(ctx context.Context) error {
	return s.pool.Ping(ctx)
}

// IngestRevision atomically applies a document revision, computes content diffs,
// immediately invalidates facts whose evidences were removed, reuses cached
// content facts for identical content hashes, applies deterministic facts,
// enqueues extraction jobs for uncached content, and emits a knowledge event.
func (s *Service) IngestRevision(ctx context.Context, req IngestRevisionRequest) (*IngestRevisionResult, error) {
	if strings.TrimSpace(req.DocumentID) == "" {
		return nil, fmt.Errorf("%w: document_id is required", ErrInvalidInput)
	}
	if strings.TrimSpace(req.SourceRevision) == "" {
		return nil, fmt.Errorf("%w: source_revision is required", ErrInvalidInput)
	}

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return nil, fmt.Errorf("begin tx: %w", err)
	}
	defer tx.Rollback(ctx)

	q := s.queries.WithTx(tx)

	// Ensure document exists without mutating deleted_at before inspecting its prior state,
	// then lock the document row to serialize concurrent revisions.
	trimmedSource := strings.TrimSpace(req.Source)
	if err := q.InsertDocumentIfNotExists(ctx, db.InsertDocumentIfNotExistsParams{
		ID:     req.DocumentID,
		Source: trimmedSource,
	}); err != nil {
		return nil, fmt.Errorf("ensure document: %w", err)
	}
	doc, err := q.GetDocumentForUpdate(ctx, req.DocumentID)
	if err != nil {
		return nil, fmt.Errorf("lock document: %w", err)
	}

	// Idempotency check by (document_id, source_revision) before monotonic checks or mutations.
	existingRev, err := q.GetRevisionBySourceRevision(ctx, db.GetRevisionBySourceRevisionParams{
		DocumentID:     req.DocumentID,
		SourceRevision: req.SourceRevision,
	})
	if err == nil {
		if err := tx.Commit(ctx); err != nil {
			return nil, fmt.Errorf("commit idempotent tx: %w", err)
		}
		return &IngestRevisionResult{
			DocumentID:         req.DocumentID,
			RevisionID:         existingRev.ID,
			RevisionNumber:     existingRev.RevisionNumber,
			SourceRevision:     existingRev.SourceRevision,
			Idempotent:         true,
			AddedHashes:        []string{},
			KeptHashes:         []string{},
			RemovedHashes:      []string{},
			InvalidatedFactIDs: []int64{},
		}, nil
	}
	if !errors.Is(err, pgx.ErrNoRows) {
		return nil, fmt.Errorf("check source_revision: %w", err)
	}

	// Enforce optional monotonic ordering / optimistic concurrency against the current revision.
	if doc.CurrentRevisionID.Valid {
		currentRev, err := q.GetRevisionByID(ctx, doc.CurrentRevisionID.Int64)
		if err != nil {
			return nil, fmt.Errorf("load current revision: %w", err)
		}
		if req.ExpectedRevision != nil && *req.ExpectedRevision != currentRev.RevisionNumber {
			return nil, fmt.Errorf("%w: expected revision %d, current revision is %d", ErrConflict, *req.ExpectedRevision, currentRev.RevisionNumber)
		}
		if req.SourceSequence != nil && currentRev.SourceSequence.Valid && *req.SourceSequence < currentRev.SourceSequence.Int64 {
			return nil, fmt.Errorf("%w: stale source_sequence %d < current %d", ErrConflict, *req.SourceSequence, currentRev.SourceSequence.Int64)
		}
		if req.SourceUpdatedAt != nil && currentRev.SourceUpdatedAt.Valid && req.SourceUpdatedAt.Before(currentRev.SourceUpdatedAt.Time) {
			return nil, fmt.Errorf("%w: stale source_updated_at %s < current %s", ErrConflict,
				req.SourceUpdatedAt.UTC().Format(time.RFC3339Nano),
				currentRev.SourceUpdatedAt.Time.UTC().Format(time.RFC3339Nano))
		}
	} else if req.ExpectedRevision != nil && *req.ExpectedRevision != 0 {
		return nil, fmt.Errorf("%w: expected revision %d, document has no revisions yet", ErrConflict, *req.ExpectedRevision)
	}

	wasDeleted := doc.DeletedAt.Valid
	effectiveSource := doc.Source
	if trimmedSource != "" {
		effectiveSource = trimmedSource
	}

	// Load previous revision's content hashes for diffing.
	// If the document was soft-deleted, all prior evidences were revoked on delete,
	// so treat previous hashes as empty so cached facts are re-materialized on reactivation.
	prevHashSet := make(map[string]struct{})
	if doc.CurrentRevisionID.Valid && !wasDeleted {
		prevHashes, err := q.ListRevisionContentHashes(ctx, doc.CurrentRevisionID.Int64)
		if err != nil {
			return nil, fmt.Errorf("list previous revision hashes: %w", err)
		}
		for _, h := range prevHashes {
			prevHashSet[h] = struct{}{}
		}
	}

	// Normalize all contents first, then upsert unique rows in canonical sorted
	// content_hash order so concurrent revisions sharing content hashes in
	// different gallery orders cannot AB/BA deadlock on contents row locks.
	newHashSet := make(map[string]ContentInput, len(req.Contents))
	contentsByHash := make(map[string][]ContentInput, len(req.Contents))
	resolvedContents := make([]ContentInput, 0, len(req.Contents))
	for i, c := range req.Contents {
		if c.Kind == "" {
			return nil, fmt.Errorf("%w: contents[%d].kind is required", ErrInvalidInput, i)
		}
		c.ContentHash = ComputeContentHash(c)
		if c.Role == "" {
			c.Role = "default"
		}
		if c.Position == 0 {
			c.Position = int32(i)
		}

		resolvedContents = append(resolvedContents, c)
		if _, exists := newHashSet[c.ContentHash]; !exists {
			newHashSet[c.ContentHash] = c
		}
		contentsByHash[c.ContentHash] = append(contentsByHash[c.ContentHash], c)
	}

	sortedContentHashes := make([]string, 0, len(newHashSet))
	for h := range newHashSet {
		sortedContentHashes = append(sortedContentHashes, h)
	}
	slices.Sort(sortedContentHashes)

	for _, h := range sortedContentHashes {
		c := newHashSet[h]
		var mediaRef, textBody pgtype.Text
		if c.MediaRef != "" {
			mediaRef = pgtype.Text{String: c.MediaRef, Valid: true}
		}
		if c.TextBody != "" {
			textBody = pgtype.Text{String: c.TextBody, Valid: true}
		}
		jsonBody := c.JSONBody
		if len(jsonBody) == 0 {
			jsonBody = nil
		}
		metadata := c.Metadata
		if len(metadata) == 0 {
			metadata = json.RawMessage(`{}`)
		}

		if _, err := q.UpsertContent(ctx, db.UpsertContentParams{
			ContentHash: c.ContentHash,
			Kind:        string(c.Kind),
			MimeType:    c.MimeType,
			MediaRef:    mediaRef,
			TextBody:    textBody,
			JsonBody:    jsonBody,
			Metadata:    metadata,
		}); err != nil {
			return nil, fmt.Errorf("upsert content %s: %w", c.ContentHash, err)
		}
	}

	nextRevNum, err := q.NextRevisionNumber(ctx, req.DocumentID)
	if err != nil {
		return nil, fmt.Errorf("next revision number: %w", err)
	}
	rawPayload := req.RawPayload
	if len(rawPayload) == 0 {
		rawPayload = json.RawMessage(`{}`)
	}

	var srcSeq pgtype.Int8
	if req.SourceSequence != nil {
		srcSeq = pgtype.Int8{Int64: *req.SourceSequence, Valid: true}
	}
	var srcUpdatedAt pgtype.Timestamptz
	if req.SourceUpdatedAt != nil {
		srcUpdatedAt = pgtype.Timestamptz{Time: req.SourceUpdatedAt.UTC(), Valid: true}
	}

	rev, err := q.InsertRevision(ctx, db.InsertRevisionParams{
		DocumentID:      req.DocumentID,
		RevisionNumber:  nextRevNum,
		SourceRevision:  req.SourceRevision,
		SourceSequence:  srcSeq,
		SourceUpdatedAt: srcUpdatedAt,
		RawPayload:      rawPayload,
	})
	if err != nil {
		return nil, fmt.Errorf("insert revision: %w", err)
	}

	for _, c := range resolvedContents {
		if err := q.InsertRevisionContent(ctx, db.InsertRevisionContentParams{
			RevisionID:  rev.ID,
			ContentHash: c.ContentHash,
			Role:        c.Role,
			Position:    c.Position,
		}); err != nil {
			return nil, fmt.Errorf("insert revision content: %w", err)
		}
	}

	if err := q.SetDocumentCurrentRevision(ctx, db.SetDocumentCurrentRevisionParams{
		ID:                req.DocumentID,
		CurrentRevisionID: pgtype.Int8{Int64: rev.ID, Valid: true},
		Source:            effectiveSource,
	}); err != nil {
		return nil, fmt.Errorf("set current revision: %w", err)
	}

	// Compute added, kept, removed content hashes.
	added := make([]string, 0)
	kept := make([]string, 0)
	removed := make([]string, 0)
	for h := range newHashSet {
		if _, existed := prevHashSet[h]; existed {
			kept = append(kept, h)
		} else {
			added = append(added, h)
		}
	}
	for h := range prevHashSet {
		if _, stillPresent := newHashSet[h]; !stillPresent {
			removed = append(removed, h)
		}
	}
	slices.Sort(added)
	slices.Sort(kept)
	slices.Sort(removed)

	// Apply deterministic facts passed directly with the new revision first so
	// unchanged document-level deterministic facts retain an active evidence when
	// previous-revision deterministic evidences are revoked below.
	for _, f := range req.DeterministicFacts {
		if f.ContentHash != "" {
			if _, ok := newHashSet[f.ContentHash]; !ok {
				return nil, fmt.Errorf("%w: deterministic fact references content_hash %s not in revision", ErrInvalidInput, f.ContentHash)
			}
		}
		if err := s.applyDeterministicFactTx(ctx, q, req.DocumentID, rev.ID, f); err != nil {
			return nil, err
		}
	}

	// Immediate dependency-based invalidation for removed content and superseded
	// document-level (content_hash IS NULL) deterministic facts from prior revisions.
	needInvalidation := false
	if len(removed) > 0 {
		if _, err := q.RevokeEvidencesByContentHashes(ctx, db.RevokeEvidencesByContentHashesParams{
			DocumentID:    req.DocumentID,
			Column2:       removed,
			RevokedReason: pgtype.Text{String: "content_removed", Valid: true},
		}); err != nil {
			return nil, fmt.Errorf("revoke evidences: %w", err)
		}
		needInvalidation = true
	}
	revokedDet, err := q.RevokeSupersededDeterministicEvidences(ctx, db.RevokeSupersededDeterministicEvidencesParams{
		DocumentID:    req.DocumentID,
		RevisionID:    rev.ID,
		RevokedReason: pgtype.Text{String: "revision_superseded", Valid: true},
	})
	if err != nil {
		return nil, fmt.Errorf("revoke superseded deterministic evidences: %w", err)
	}
	if revokedDet > 0 {
		needInvalidation = true
	}

	invalidatedIDs := make([]int64, 0)
	if needInvalidation {
		invalidated, err := q.InvalidateUnsupportedDocumentFacts(ctx, db.InvalidateUnsupportedDocumentFactsParams{
			DocumentID:        req.DocumentID,
			InvalidatedReason: pgtype.Text{String: "evidence_removed", Valid: true},
		})
		if err != nil {
			return nil, fmt.Errorf("invalidate unsupported facts: %w", err)
		}
		for _, row := range invalidated {
			invalidatedIDs = append(invalidatedIDs, row.ID)
		}
	}

	// Reuse cached content_facts for added content hashes and enqueue missing profile extractions.
	profiles, err := q.ListActiveExtractionProfiles(ctx)
	if err != nil {
		return nil, fmt.Errorf("list active profiles: %w", err)
	}

	activeProfileSet := make(map[string]struct{}, len(profiles))
	profileConfigs := make(map[string]ProfileConfig, len(profiles))
	for _, p := range profiles {
		key := fmt.Sprintf("%s:%d", p.Name, p.Version)
		activeProfileSet[key] = struct{}{}
		cfg, err := ParseProfileConfig(p.Config)
		if err != nil {
			return nil, fmt.Errorf("profile %s@%d: %w", p.Name, p.Version, err)
		}
		profileConfigs[key] = cfg
	}

	addedSet := make(map[string]struct{}, len(added))
	for _, h := range added {
		addedSet[h] = struct{}{}
	}

	// Store any pre-extracted profile facts attached inline with this revision before
	// checking missing extractions so matching profiles reuse them atomically without
	// enqueueing duplicate LLM/VLM extraction jobs.
	for _, ext := range req.Extractions {
		ch := strings.TrimSpace(ext.ContentHash)
		if ch == "" {
			return nil, fmt.Errorf("%w: extraction content_hash is required", ErrInvalidInput)
		}
		if _, ok := newHashSet[ch]; !ok {
			return nil, fmt.Errorf("%w: extraction references content_hash %s not in revision", ErrInvalidInput, ch)
		}
		profName := strings.TrimSpace(ext.ProfileName)
		if profName == "" {
			profName = "default"
		}
		profVer := ext.ProfileVersion
		if profVer <= 0 {
			profVer = 1
		}

		stored := make([]db.ContentFact, 0, len(ext.Facts))
		for _, f := range ext.Facts {
			cf, err := upsertContentFactTx(ctx, q, ch, profName, profVer, f)
			if err != nil {
				return nil, err
			}
			stored = append(stored, cf)
		}
		if err := q.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
			ContentHash:    ch,
			ProfileName:    profName,
			ProfileVersion: profVer,
			FactCount:      int32(len(stored)),
		}); err != nil {
			return nil, fmt.Errorf("record inline content extraction: %w", err)
		}
		dedupeKey := fmt.Sprintf("extract:%s:%s:%d", ch, profName, profVer)
		if _, err := q.CompletePendingExtractionJobsByDedupeKey(ctx, dedupeKey); err != nil {
			return nil, fmt.Errorf("complete pending extraction job: %w", err)
		}

		// For content hashes already present in the previous revision (kept), materialize
		// inline facts directly; added hashes materialize all cached/inline facts below.
		if _, isAdded := addedSet[ch]; !isAdded {
			key := fmt.Sprintf("%s:%d", profName, profVer)
			_, isActive := activeProfileSet[key]
			if profName == "deterministic" || (isActive && profileMatchesAnyAttachment(profileConfigs[key], effectiveSource, contentsByHash[ch])) {
				for _, cf := range stored {
					if _, err := s.materializeContentFactRowToDocumentTx(ctx, q, req.DocumentID, rev.ID, cf); err != nil {
						return nil, err
					}
				}
			}
		}
	}

	reusedCount := 0
	enqueuedCount := 0
	for _, h := range added {
		c := newHashSet[h]
		attachments := contentsByHash[h]
		cachedFacts, err := q.ListAllContentFactsByHash(ctx, h)
		if err != nil {
			return nil, fmt.Errorf("list cached content facts for %s: %w", h, err)
		}
		cachedExtractions, err := q.ListContentExtractionsByHash(ctx, h)
		if err != nil {
			return nil, fmt.Errorf("list cached content extractions for %s: %w", h, err)
		}

		// Track which (profile_name, profile_version) already ran for this content_hash
		// (including 0-fact extractions).
		extractedProfiles := make(map[string]struct{}, len(cachedExtractions))
		for _, ce := range cachedExtractions {
			extractedProfiles[fmt.Sprintf("%s:%d", ce.ProfileName, ce.ProfileVersion)] = struct{}{}
		}
		for _, cf := range cachedFacts {
			key := fmt.Sprintf("%s:%d", cf.ProfileName, cf.ProfileVersion)
			extractedProfiles[key] = struct{}{}
			// Only materialize cached facts from deterministic extraction or currently active matching profiles.
			if cf.ProfileName != "deterministic" {
				if _, isActive := activeProfileSet[key]; !isActive {
					continue
				}
				if !profileMatchesAnyAttachment(profileConfigs[key], effectiveSource, attachments) {
					continue
				}
			}
			applied, err := s.materializeContentFactToDocumentTx(ctx, q, req.DocumentID, rev.ID, cf)
			if err != nil {
				return nil, err
			}
			if applied {
				reusedCount++
			}
		}

		for _, p := range profiles {
			if p.ContentKind != "any" && p.ContentKind != string(c.Kind) {
				continue
			}
			key := fmt.Sprintf("%s:%d", p.Name, p.Version)
			cfg := profileConfigs[key]
			if !profileMatchesAnyAttachment(cfg, effectiveSource, attachments) {
				continue
			}
			if _, ok := extractedProfiles[key]; ok {
				continue
			}
			if cfg.NormalizedExtractor() == ExtractorJSONRules {
				if c.Kind != ContentKindJSON || len(c.JSONBody) == 0 {
					continue
				}
				facts, err := ExtractJSONRules(c.JSONBody, cfg.Rules)
				if err != nil {
					return nil, fmt.Errorf("extract json_rules %s@%d: %w", p.Name, p.Version, err)
				}
				for _, f := range facts {
					cf, err := upsertContentFactTx(ctx, q, h, p.Name, p.Version, f)
					if err != nil {
						return nil, err
					}
					if _, err := s.materializeContentFactRowToDocumentTx(ctx, q, req.DocumentID, rev.ID, cf); err != nil {
						return nil, err
					}
				}
				if err := q.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
					ContentHash:    h,
					ProfileName:    p.Name,
					ProfileVersion: p.Version,
					FactCount:      int32(len(facts)),
				}); err != nil {
					return nil, fmt.Errorf("record json_rules extraction: %w", err)
				}
				extractedProfiles[key] = struct{}{}
				continue
			}

			dedupeKey := fmt.Sprintf("extract:%s:%s:%d", h, p.Name, p.Version)
			if err := q.EnqueueExtractionJob(ctx, db.EnqueueExtractionJobParams{
				JobKind:        "extract_facts",
				ContentHash:    pgtype.Text{String: h, Valid: true},
				DocumentID:     pgtype.Text{String: req.DocumentID, Valid: true},
				RevisionID:     pgtype.Int8{Int64: rev.ID, Valid: true},
				ProfileName:    p.Name,
				ProfileVersion: p.Version,
				DedupeKey:      dedupeKey,
			}); err != nil {
				return nil, fmt.Errorf("enqueue extraction job: %w", err)
			}
			enqueuedCount++
		}
	}

	eventPayload, _ := json.Marshal(map[string]any{
		"revision_number":      rev.RevisionNumber,
		"source_revision":      rev.SourceRevision,
		"added_hashes":         added,
		"removed_hashes":       removed,
		"invalidated_fact_ids": invalidatedIDs,
		"reused_fact_count":    reusedCount,
	})
	evt, err := q.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
		EventType:  "document.ingested",
		DocumentID: req.DocumentID,
		RevisionID: pgtype.Int8{Int64: rev.ID, Valid: true},
		Payload:    eventPayload,
	})
	if err != nil {
		return nil, fmt.Errorf("insert knowledge event: %w", err)
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit ingest tx: %w", err)
	}

	return &IngestRevisionResult{
		DocumentID:         req.DocumentID,
		RevisionID:         rev.ID,
		RevisionNumber:     rev.RevisionNumber,
		SourceRevision:     rev.SourceRevision,
		Idempotent:         false,
		AddedHashes:        added,
		KeptHashes:         kept,
		RemovedHashes:      removed,
		InvalidatedFactIDs: invalidatedIDs,
		ReusedFactCount:    reusedCount,
		EnqueuedJobCount:   enqueuedCount,
		EventSeq:           &evt.Seq,
	}, nil
}

// ApplyContentExtraction stores immutable content_facts for a content hash and applies them
// to documents ONLY if the content hash is still present in the document's current revision
// (protecting against late-arriving async extraction results).
func (s *Service) ApplyContentExtraction(ctx context.Context, req ApplyExtractionRequest) (*ApplyExtractionResult, error) {
	if strings.TrimSpace(req.ContentHash) == "" {
		return nil, fmt.Errorf("%w: content_hash is required", ErrInvalidInput)
	}
	if strings.TrimSpace(req.ProfileName) == "" {
		req.ProfileName = "default"
	}
	if req.ProfileVersion <= 0 {
		req.ProfileVersion = 1
	}

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return nil, fmt.Errorf("begin tx: %w", err)
	}
	defer tx.Rollback(ctx)

	q := s.queries.WithTx(tx)

	// Store immutable content_facts regardless of whether a specific document revision is stale.
	stored := make([]db.ContentFact, 0, len(req.Facts))
	for _, f := range req.Facts {
		cf, err := upsertContentFactTx(ctx, q, req.ContentHash, req.ProfileName, req.ProfileVersion, f)
		if err != nil {
			return nil, err
		}
		stored = append(stored, cf)
	}
	if err := q.UpsertContentExtraction(ctx, db.UpsertContentExtractionParams{
		ContentHash:    req.ContentHash,
		ProfileName:    req.ProfileName,
		ProfileVersion: req.ProfileVersion,
		FactCount:      int32(len(stored)),
	}); err != nil {
		return nil, fmt.Errorf("record content extraction: %w", err)
	}
	dedupeKey := fmt.Sprintf("extract:%s:%s:%d", req.ContentHash, req.ProfileName, req.ProfileVersion)
	if _, err := q.CompletePendingExtractionJobsByDedupeKey(ctx, dedupeKey); err != nil {
		return nil, fmt.Errorf("complete pending extraction job: %w", err)
	}

	res := &ApplyExtractionResult{
		ContentHash:       req.ContentHash,
		StoredContentRows: len(stored),
	}

	// Determine target documents to materialize facts into.
	type docTarget struct {
		docID string
		revID int64
	}
	var targets []docTarget

	if req.DocumentID != "" {
		doc, err := q.GetDocumentForUpdate(ctx, req.DocumentID)
		if err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				res.Stale = true
				if err := tx.Commit(ctx); err != nil {
					return nil, err
				}
				return res, nil
			}
			return nil, fmt.Errorf("lock document: %w", err)
		}
		isCurrent, err := q.IsContentInCurrentRevision(ctx, db.IsContentInCurrentRevisionParams{
			ID:          req.DocumentID,
			ContentHash: req.ContentHash,
		})
		if err != nil {
			return nil, fmt.Errorf("check content currency: %w", err)
		}
		if !isCurrent || !doc.CurrentRevisionID.Valid {
			// Late async result: do NOT revive invalidated facts!
			res.Stale = true
			if err := tx.Commit(ctx); err != nil {
				return nil, fmt.Errorf("commit stale extraction tx: %w", err)
			}
			return res, nil
		}
		targets = append(targets, docTarget{docID: req.DocumentID, revID: doc.CurrentRevisionID.Int64})
	} else {
		var (
			profileCfg ProfileConfig
			hasProfile bool
		)
		if prof, err := q.GetExtractionProfile(ctx, db.GetExtractionProfileParams{
			Name:    req.ProfileName,
			Version: req.ProfileVersion,
		}); err == nil {
			if cfg, parseErr := ParseProfileConfig(prof.Config); parseErr == nil {
				profileCfg = cfg
				hasProfile = true
			}
		}

		docs, err := q.FindDocumentContentTargetsByHash(ctx, req.ContentHash)
		if err != nil {
			return nil, fmt.Errorf("find documents by content hash: %w", err)
		}
		seenDocs := make(map[string]struct{}, len(docs))
		for _, d := range docs {
			if !d.CurrentRevisionID.Valid {
				continue
			}
			if hasProfile && !profileCfg.Matches(d.Source, d.Role, d.MimeType) {
				continue
			}
			if _, dup := seenDocs[d.DocumentID]; dup {
				continue
			}
			seenDocs[d.DocumentID] = struct{}{}
			targets = append(targets, docTarget{docID: d.DocumentID, revID: d.CurrentRevisionID.Int64})
		}
		if len(targets) == 0 {
			res.Stale = true
		}
	}

	for _, t := range targets {
		for _, cf := range stored {
			if _, err := s.materializeContentFactRowToDocumentTx(ctx, q, t.docID, t.revID, cf); err != nil {
				return nil, err
			}
		}

		docInvalidatedIDs, err := replaceProfileEvidence(ctx, q, t.docID, req.ContentHash, req.ProfileName, req.ProfileVersion)
		if err != nil {
			return nil, err
		}
		res.InvalidatedFactIDs = append(res.InvalidatedFactIDs, docInvalidatedIDs...)

		payload, _ := json.Marshal(map[string]any{
			"content_hash":         req.ContentHash,
			"profile_name":         req.ProfileName,
			"profile_version":      req.ProfileVersion,
			"fact_count":           len(stored),
			"invalidated_fact_ids": docInvalidatedIDs,
		})
		evt, err := q.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
			EventType:  "facts.updated",
			DocumentID: t.docID,
			RevisionID: pgtype.Int8{Int64: t.revID, Valid: true},
			Payload:    payload,
		})
		if err != nil {
			return nil, fmt.Errorf("insert facts.updated event: %w", err)
		}
		res.AppliedDocuments++
		res.EventSeqs = append(res.EventSeqs, evt.Seq)
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit apply extraction tx: %w", err)
	}
	return res, nil
}

// DeleteDocument marks a document deleted, revokes all active evidences,
// closes all active document facts with temporal audit trail, and emits document.deleted.
func (s *Service) DeleteDocument(ctx context.Context, documentID string) (*EventView, error) {
	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return nil, fmt.Errorf("begin tx: %w", err)
	}
	defer tx.Rollback(ctx)

	q := s.queries.WithTx(tx)
	doc, err := q.GetDocumentForUpdate(ctx, documentID)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("lock document: %w", err)
	}

	if _, err := q.MarkDocumentDeleted(ctx, documentID); err != nil {
		return nil, fmt.Errorf("mark document deleted: %w", err)
	}
	if _, err := q.RevokeAllDocumentEvidences(ctx, db.RevokeAllDocumentEvidencesParams{
		DocumentID:    documentID,
		RevokedReason: pgtype.Text{String: "document_deleted", Valid: true},
	}); err != nil {
		return nil, fmt.Errorf("revoke all evidences: %w", err)
	}
	invalidated, err := q.InvalidateUnsupportedDocumentFacts(ctx, db.InvalidateUnsupportedDocumentFactsParams{
		DocumentID:        documentID,
		InvalidatedReason: pgtype.Text{String: "document_deleted", Valid: true},
	})
	if err != nil {
		return nil, fmt.Errorf("invalidate document facts: %w", err)
	}

	ids := make([]int64, 0, len(invalidated))
	for _, row := range invalidated {
		ids = append(ids, row.ID)
	}
	payload, _ := json.Marshal(map[string]any{
		"invalidated_fact_ids": ids,
	})
	evt, err := q.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
		EventType:  "document.deleted",
		DocumentID: documentID,
		RevisionID: doc.CurrentRevisionID,
		Payload:    payload,
	})
	if err != nil {
		return nil, fmt.Errorf("insert document.deleted event: %w", err)
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit delete tx: %w", err)
	}
	view := toEventView(evt.Seq, evt.EventType, evt.DocumentID, evt.RevisionID, evt.Payload, evt.CreatedAt)
	return &view, nil
}

// GetDocument returns a document's current (or historical as_of) snapshot including facts and evidences.
func (s *Service) GetDocument(ctx context.Context, documentID string, asOf *time.Time, includeHistory bool) (*DocumentSnapshot, error) {
	doc, err := s.queries.GetDocument(ctx, documentID)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("get document: %w", err)
	}

	snap := &DocumentSnapshot{
		DocumentID: doc.ID,
		Source:     doc.Source,
		Contents:   []ContentView{},
		Facts:      []FactView{},
	}
	if doc.CurrentRevisionID.Valid {
		revID := doc.CurrentRevisionID.Int64
		snap.CurrentRevisionID = &revID
		contents, err := s.queries.ListRevisionContents(ctx, revID)
		if err != nil {
			return nil, fmt.Errorf("list revision contents: %w", err)
		}
		for _, c := range contents {
			cv := ContentView{
				ContentHash: c.ContentHash,
				Role:        c.Role,
				Position:    c.Position,
				Kind:        ContentKind(c.Kind),
				MimeType:    c.MimeType,
				JSONBody:    c.JsonBody,
				Metadata:    c.Metadata,
			}
			if c.MediaRef.Valid {
				v := c.MediaRef.String
				cv.MediaRef = &v
			}
			if c.TextBody.Valid {
				v := c.TextBody.String
				cv.TextBody = &v
			}
			snap.Contents = append(snap.Contents, cv)
		}
	}
	if doc.DeletedAt.Valid {
		t := doc.DeletedAt.Time
		snap.DeletedAt = &t
	}

	var factViews []FactView
	switch {
	case includeHistory:
		rows, err := s.queries.ListDocumentFactHistory(ctx, documentID)
		if err != nil {
			return nil, fmt.Errorf("list document fact history: %w", err)
		}
		for _, r := range rows {
			factViews = append(factViews, factRowToView(r.ID, r.DocumentID, r.FactKey, r.Scope, r.FactType, r.Polarity,
				r.ValueText, r.ValueNum, r.ValueNumMax, r.ValueBool, r.ValueUnit, r.ValueJson,
				r.Confidence, r.ValidFrom, r.ValidTo, r.InvalidatedReason))
		}
	case asOf != nil:
		rows, err := s.queries.ListDocumentFactsAsOf(ctx, db.ListDocumentFactsAsOfParams{
			DocumentID: documentID,
			ValidFrom:  pgtype.Timestamptz{Time: *asOf, Valid: true},
		})
		if err != nil {
			return nil, fmt.Errorf("list document facts as_of: %w", err)
		}
		for _, r := range rows {
			factViews = append(factViews, factRowToView(r.ID, r.DocumentID, r.FactKey, r.Scope, r.FactType, r.Polarity,
				r.ValueText, r.ValueNum, r.ValueNumMax, r.ValueBool, r.ValueUnit, r.ValueJson,
				r.Confidence, r.ValidFrom, r.ValidTo, r.InvalidatedReason))
		}
	default:
		rows, err := s.queries.ListActiveDocumentFacts(ctx, documentID)
		if err != nil {
			return nil, fmt.Errorf("list active document facts: %w", err)
		}
		for _, r := range rows {
			factViews = append(factViews, factRowToView(r.ID, r.DocumentID, r.FactKey, r.Scope, r.FactType, r.Polarity,
				r.ValueText, r.ValueNum, r.ValueNumMax, r.ValueBool, r.ValueUnit, r.ValueJson,
				r.Confidence, r.ValidFrom, r.ValidTo, r.InvalidatedReason))
		}
	}

	if len(factViews) > 0 {
		ids := make([]int64, len(factViews))
		for i, f := range factViews {
			ids[i] = f.ID
		}
		evRows, err := s.queries.ListEvidencesByDocumentFactIDs(ctx, ids)
		if err != nil {
			return nil, fmt.Errorf("list fact evidences: %w", err)
		}
		evByFact := make(map[int64][]FactEvidenceView)
		for _, ev := range evRows {
			v := FactEvidenceView{
				ID:             ev.ID,
				RevisionID:     ev.RevisionID,
				ProfileName:    ev.ProfileName,
				ProfileVersion: ev.ProfileVersion,
				Extractor:      ev.Extractor,
				Active:         ev.Active,
				CreatedAt:      ev.CreatedAt.Time,
			}
			if ev.ContentHash.Valid {
				s := ev.ContentHash.String
				v.ContentHash = &s
			}
			if ev.ContentFactID.Valid {
				id := ev.ContentFactID.Int64
				v.ContentFactID = &id
			}
			if ev.Excerpt.Valid {
				s := ev.Excerpt.String
				v.Excerpt = &s
			}
			if ev.RevokedAt.Valid {
				t := ev.RevokedAt.Time
				v.RevokedAt = &t
			}
			if ev.RevokedReason.Valid {
				s := ev.RevokedReason.String
				v.RevokedReason = &s
			}
			evByFact[ev.DocumentFactID] = append(evByFact[ev.DocumentFactID], v)
		}
		for i := range factViews {
			factViews[i].Evidences = evByFact[factViews[i].ID]
		}
	}

	snap.Facts = factViews

	supRows, err := s.queries.ListActiveDocumentSuppressions(ctx, documentID)
	if err != nil {
		return nil, fmt.Errorf("list active suppressions: %w", err)
	}
	if len(supRows) > 0 {
		snap.Suppressions = make([]FactSuppressionView, 0, len(supRows))
		for _, sr := range supRows {
			snap.Suppressions = append(snap.Suppressions, suppressionRowToView(sr))
		}
	}

	if asOf == nil && !includeHistory && !doc.DeletedAt.Valid {
		contentsMap := map[int64][]ContentView{}
		if doc.CurrentRevisionID.Valid {
			contentsMap[doc.CurrentRevisionID.Int64] = snap.Contents
		}
		statuses, err := s.computeProcessingStatuses(ctx, s.queries, []db.Document{doc}, contentsMap)
		if err != nil {
			return nil, err
		}
		snap.Processing = statuses[doc.ID]
	}
	return snap, nil
}

// UpsertProfile creates or updates a versioned extraction profile.
func (s *Service) UpsertProfile(ctx context.Context, p ExtractionProfile) (*ExtractionProfile, error) {
	if strings.TrimSpace(p.Name) == "" || p.Version <= 0 {
		return nil, fmt.Errorf("%w: name and positive version are required", ErrInvalidInput)
	}
	if p.ContentKind == "" {
		p.ContentKind = "any"
	}
	if len(p.Config) == 0 {
		p.Config = json.RawMessage(`{}`)
	}
	if _, err := ParseProfileConfig(p.Config); err != nil {
		return nil, err
	}
	row, err := s.queries.UpsertExtractionProfile(ctx, db.UpsertExtractionProfileParams{
		Name:        p.Name,
		Version:     p.Version,
		ContentKind: p.ContentKind,
		Config:      p.Config,
		Active:      p.Active,
	})
	if err != nil {
		return nil, fmt.Errorf("upsert extraction profile: %w", err)
	}
	return &ExtractionProfile{
		Name:        row.Name,
		Version:     row.Version,
		ContentKind: row.ContentKind,
		Config:      row.Config,
		Active:      row.Active,
		CreatedAt:   row.CreatedAt.Time,
	}, nil
}

// ListProfiles returns all registered extraction profiles.
func (s *Service) ListProfiles(ctx context.Context) ([]ExtractionProfile, error) {
	rows, err := s.queries.ListExtractionProfiles(ctx)
	if err != nil {
		return nil, fmt.Errorf("list extraction profiles: %w", err)
	}
	out := make([]ExtractionProfile, 0, len(rows))
	for _, r := range rows {
		out = append(out, ExtractionProfile{
			Name:        r.Name,
			Version:     r.Version,
			ContentKind: r.ContentKind,
			Config:      r.Config,
			Active:      r.Active,
			CreatedAt:   r.CreatedAt.Time,
		})
	}
	return out, nil
}

// BackfillProfile finds existing active documents matching the profile's content_kind
// (and optional filters), reuses already cached content_facts when available, and
// enqueues extraction_jobs for uncached content.
func (s *Service) BackfillProfile(ctx context.Context, name string, version int32, req BackfillProfileRequest) (*BackfillProfileResult, error) {
	if strings.TrimSpace(name) == "" || version <= 0 {
		return nil, fmt.Errorf("%w: profile name and positive version are required", ErrInvalidInput)
	}
	profile, err := s.queries.GetExtractionProfile(ctx, db.GetExtractionProfileParams{
		Name:    name,
		Version: version,
	})
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("get extraction profile: %w", err)
	}
	cfg, err := ParseProfileConfig(profile.Config)
	if err != nil {
		return nil, err
	}

	limit := req.Limit
	if limit <= 0 || limit > 5000 {
		limit = 500
	}
	var source pgtype.Text
	if s := strings.TrimSpace(req.Source); s != "" {
		source = pgtype.Text{String: s, Valid: true}
	}
	var docIDs []string
	if len(req.DocumentIDs) > 0 {
		docIDs = req.DocumentIDs
	}

	targets, err := s.queries.ListBackfillTargets(ctx, db.ListBackfillTargetsParams{
		ContentKind:      profile.ContentKind,
		Source:           source,
		ProfileSources:   cfg.NormalizedSources(),
		ProfileRoles:     cfg.NormalizedRoles(),
		ProfileMimeTypes: cfg.NormalizedMimeTypes(),
		DocumentIds:      docIDs,
		OnlyMissing:      !req.Force,
		ProfileName:      profile.Name,
		ProfileVersion:   profile.Version,
		LimitRows:        limit,
	})
	if err != nil {
		return nil, fmt.Errorf("list backfill targets: %w", err)
	}

	res := &BackfillProfileResult{
		ProfileName:    profile.Name,
		ProfileVersion: profile.Version,
		MatchedTargets: len(targets),
	}

	for _, t := range targets {
		if !t.RevisionID.Valid {
			continue
		}
		if !req.Force {
			ce, err := s.queries.GetContentExtraction(ctx, db.GetContentExtractionParams{
				ContentHash:    t.ContentHash,
				ProfileName:    profile.Name,
				ProfileVersion: profile.Version,
			})
			if err == nil {
				if ce.FactCount > 0 {
					if err := s.materializeCachedProfileForDocument(ctx, t.DocumentID, t.RevisionID.Int64, t.ContentHash, profile.Name, profile.Version); err != nil {
						return nil, err
					}
					res.ReusedCount++
				}
				continue
			} else if !errors.Is(err, pgx.ErrNoRows) {
				return nil, fmt.Errorf("check content extraction cache: %w", err)
			}
		}

		dedupeKey := fmt.Sprintf("extract:%s:%s:%d", t.ContentHash, profile.Name, profile.Version)
		if err := s.queries.EnqueueExtractionJob(ctx, db.EnqueueExtractionJobParams{
			JobKind:        "extract_facts",
			ContentHash:    pgtype.Text{String: t.ContentHash, Valid: true},
			DocumentID:     pgtype.Text{String: t.DocumentID, Valid: true},
			RevisionID:     t.RevisionID,
			ProfileName:    profile.Name,
			ProfileVersion: profile.Version,
			DedupeKey:      dedupeKey,
		}); err != nil {
			return nil, fmt.Errorf("enqueue backfill job: %w", err)
		}
		res.EnqueuedCount++
	}
	return res, nil
}

// Replace evidence only after the new facts have been materialized. Apply
// the same rules to freshly extracted and cached content in one transaction.
func replaceProfileEvidence(ctx context.Context, q *db.Queries, docID, contentHash, profileName string, version int32) ([]int64, error) {
	hash := pgtype.Text{String: contentHash, Valid: true}
	reason := pgtype.Text{String: "profile_superseded", Valid: true}
	revoked, err := q.RevokeSupersededProfileEvidences(ctx, db.RevokeSupersededProfileEvidencesParams{
		DocumentID: docID, ContentHash: hash, ProfileName: profileName, ProfileVersion: version, RevokedReason: reason,
	})
	if err != nil {
		return nil, fmt.Errorf("revoke superseded profile evidences: %w", err)
	}
	if revoked == 0 {
		return []int64{}, nil
	}
	if err := q.RefreshReplacedContentFacts(ctx, db.RefreshReplacedContentFactsParams{
		DocumentID: docID, ContentHash: hash, ProfileName: profileName, ProfileVersion: version,
	}); err != nil {
		return nil, fmt.Errorf("refresh replaced content facts: %w", err)
	}
	invalidated, err := q.InvalidateUnsupportedDocumentFacts(ctx, db.InvalidateUnsupportedDocumentFactsParams{
		DocumentID: docID, InvalidatedReason: reason,
	})
	if err != nil {
		return nil, fmt.Errorf("invalidate superseded facts: %w", err)
	}
	ids := make([]int64, len(invalidated))
	for i, row := range invalidated {
		ids[i] = row.ID
	}
	return ids, nil
}

func (s *Service) materializeCachedProfileForDocument(ctx context.Context, docID string, revID int64, contentHash, profileName string, profileVersion int32) error {
	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return fmt.Errorf("begin backfill materialize tx: %w", err)
	}
	defer tx.Rollback(ctx)

	q := s.queries.WithTx(tx)
	doc, err := q.GetDocumentForUpdate(ctx, docID)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil
		}
		return fmt.Errorf("lock document: %w", err)
	}
	if doc.DeletedAt.Valid || !doc.CurrentRevisionID.Valid {
		return nil
	}
	isCurrent, err := q.IsContentInCurrentRevision(ctx, db.IsContentInCurrentRevisionParams{
		ID:          docID,
		ContentHash: contentHash,
	})
	if err != nil || !isCurrent {
		return err
	}

	cached, err := q.ListContentFactsByHashAndProfile(ctx, db.ListContentFactsByHashAndProfileParams{
		ContentHash:    contentHash,
		ProfileName:    profileName,
		ProfileVersion: profileVersion,
	})
	if err != nil {
		return fmt.Errorf("list cached content facts: %w", err)
	}
	for _, cf := range cached {
		if _, err := s.materializeContentFactToDocumentTx(ctx, q, docID, doc.CurrentRevisionID.Int64, cf); err != nil {
			return err
		}
	}

	invalidatedIDs, err := replaceProfileEvidence(ctx, q, docID, contentHash, profileName, profileVersion)
	if err != nil {
		return err
	}

	payload, _ := json.Marshal(map[string]any{
		"content_hash":         contentHash,
		"profile_name":         profileName,
		"profile_version":      profileVersion,
		"fact_count":           len(cached),
		"invalidated_fact_ids": invalidatedIDs,
	})
	if _, err := q.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
		EventType:  "facts.updated",
		DocumentID: docID,
		RevisionID: doc.CurrentRevisionID,
		Payload:    payload,
	}); err != nil {
		return fmt.Errorf("insert facts.updated event: %w", err)
	}
	return tx.Commit(ctx)
}

// UpsertEmbedding stores a vector embedding for a document fact.
func (s *Service) UpsertEmbedding(ctx context.Context, in EmbeddingInput) error {
	if strings.TrimSpace(in.Model) == "" || len(in.Vector) == 0 {
		return fmt.Errorf("%w: model and non-empty vector are required", ErrInvalidInput)
	}
	kind := strings.TrimSpace(in.TargetKind)
	if kind == "" {
		kind = "fact"
	}
	if kind != "fact" {
		return fmt.Errorf("%w: unsupported target_kind %q (only \"fact\" is supported)", ErrInvalidInput, in.TargetKind)
	}
	if in.DocumentFactID == nil || strings.TrimSpace(in.DocumentID) == "" {
		return fmt.Errorf("%w: document_id and document_fact_id are required for fact embeddings", ErrInvalidInput)
	}

	vecStr := FormatVector(in.Vector)
	dims := int32(len(in.Vector))
	textHash := "vec:" + hashEmbeddingText(vecStr)

	var hash pgtype.Text
	if in.ContentHash != "" {
		hash = pgtype.Text{String: in.ContentHash, Valid: true}
	}
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback(ctx) }()

	q := s.queries.WithTx(tx)
	if err := q.UpsertFactEmbeddingCache(ctx, db.UpsertFactEmbeddingCacheParams{
		Model:    in.Model,
		Dims:     dims,
		TextHash: textHash,
		Column4:  vecStr,
	}); err != nil {
		return err
	}
	if _, err := q.UpsertFactEmbedding(ctx, db.UpsertFactEmbeddingParams{
		DocumentID:     pgtype.Text{String: in.DocumentID, Valid: true},
		DocumentFactID: pgtype.Int8{Int64: *in.DocumentFactID, Valid: true},
		ContentHash:    hash,
		Model:          in.Model,
		Dims:           dims,
		TextHash:       pgtype.Text{String: textHash, Valid: true},
	}); err != nil {
		return err
	}
	return tx.Commit(ctx)
}

// ListEvents returns monotonically ordered events after a consumer-managed cursor.
func (s *Service) ListEvents(ctx context.Context, afterSeq int64, limit int32, eventType string, documentID string) (*EventPage, error) {
	if limit <= 0 || limit > 1000 {
		limit = 100
	}
	var evType, docID pgtype.Text
	if eventType != "" {
		evType = pgtype.Text{String: eventType, Valid: true}
	}
	if documentID != "" {
		docID = pgtype.Text{String: documentID, Valid: true}
	}

	rows, err := s.queries.ListKnowledgeEvents(ctx, db.ListKnowledgeEventsParams{
		Seq:        afterSeq,
		Limit:      limit,
		EventType:  evType,
		DocumentID: docID,
	})
	if err != nil {
		return nil, fmt.Errorf("list knowledge events: %w", err)
	}

	events := make([]EventView, 0, len(rows))
	nextCursor := afterSeq
	for _, r := range rows {
		events = append(events, toEventView(r.Seq, r.EventType, r.DocumentID, r.RevisionID, r.Payload, r.CreatedAt))
		if r.Seq > nextCursor {
			nextCursor = r.Seq
		}
	}
	return &EventPage{
		Events:     events,
		NextCursor: nextCursor,
	}, nil
}

// ListJobs returns filtered extraction_jobs along with aggregated counts by status.
func (s *Service) ListJobs(ctx context.Context, filter ListJobsFilter) (*JobListResult, error) {
	limit := filter.Limit
	if limit <= 0 || limit > 500 {
		limit = 100
	}
	offset := filter.Offset
	if offset < 0 {
		offset = 0
	}

	var status, jobKind, docID, profileName pgtype.Text
	if s := strings.TrimSpace(filter.Status); s != "" {
		status = pgtype.Text{String: s, Valid: true}
	}
	if k := strings.TrimSpace(filter.JobKind); k != "" {
		jobKind = pgtype.Text{String: k, Valid: true}
	}
	if d := strings.TrimSpace(filter.DocumentID); d != "" {
		docID = pgtype.Text{String: d, Valid: true}
	}
	if p := strings.TrimSpace(filter.ProfileName); p != "" {
		profileName = pgtype.Text{String: p, Valid: true}
	}

	rows, err := s.queries.ListExtractionJobs(ctx, db.ListExtractionJobsParams{
		Status:      status,
		JobKind:     jobKind,
		DocumentID:  docID,
		ProfileName: profileName,
		LimitRows:   limit,
		OffsetRows:  offset,
	})
	if err != nil {
		return nil, fmt.Errorf("list extraction jobs: %w", err)
	}

	countRows, err := s.queries.CountExtractionJobsByStatus(ctx, db.CountExtractionJobsByStatusParams{
		JobKind:     jobKind,
		DocumentID:  docID,
		ProfileName: profileName,
	})
	if err != nil {
		return nil, fmt.Errorf("count extraction jobs: %w", err)
	}

	counts := make(map[string]int64, len(countRows))
	for _, c := range countRows {
		counts[c.Status] = c.Count
	}

	jobs := make([]JobView, 0, len(rows))
	for _, r := range rows {
		jv := JobView{
			ID:             r.ID,
			JobKind:        r.JobKind,
			ProfileName:    r.ProfileName,
			ProfileVersion: r.ProfileVersion,
			Status:         r.Status,
			Attempts:       r.Attempts,
			MaxAttempts:    r.MaxAttempts,
			DedupeKey:      r.DedupeKey,
			NextRunAt:      r.NextRunAt.Time,
			CreatedAt:      r.CreatedAt.Time,
			UpdatedAt:      r.UpdatedAt.Time,
		}
		if r.ContentHash.Valid {
			v := r.ContentHash.String
			jv.ContentHash = &v
		}
		if r.DocumentID.Valid {
			v := r.DocumentID.String
			jv.DocumentID = &v
		}
		if r.RevisionID.Valid {
			v := r.RevisionID.Int64
			jv.RevisionID = &v
		}
		if r.DocumentFactID.Valid {
			v := r.DocumentFactID.Int64
			jv.DocumentFactID = &v
		}
		if r.LastError.Valid {
			v := r.LastError.String
			jv.LastError = &v
		}
		if r.BatchID.Valid {
			v := r.BatchID.Int64
			jv.BatchID = &v
		}
		if r.LockedUntil.Valid {
			t := r.LockedUntil.Time
			jv.LockedUntil = &t
		}
		jobs = append(jobs, jv)
	}

	return &JobListResult{
		Jobs:   jobs,
		Counts: counts,
	}, nil
}

// --- Internal helpers ---

func (s *Service) applyDeterministicFactTx(ctx context.Context, q *db.Queries, docID string, revID int64, f FactInput) error {
	if strings.TrimSpace(f.FactKey) == "" {
		return fmt.Errorf("%w: fact_key is required", ErrInvalidInput)
	}
	if f.FactType == "" {
		f.FactType = FactTypeStatement
	}
	if f.Polarity == "" {
		f.Polarity = PolarityPositive
	}
	if f.Confidence <= 0 {
		f.Confidence = 1.0
	}
	if f.Extractor == "" {
		f.Extractor = "deterministic"
	}

	var contentHash pgtype.Text
	var contentFactID pgtype.Int8
	if f.ContentHash != "" {
		cf, err := upsertContentFactTx(ctx, q, f.ContentHash, "deterministic", 1, f)
		if err != nil {
			return err
		}
		contentHash = pgtype.Text{String: f.ContentHash, Valid: true}
		contentFactID = pgtype.Int8{Int64: cf.ID, Valid: true}
	}

	fp := ComputeFactFingerprint(f)
	suppressed, err := q.IsDocumentFactSuppressed(ctx, db.IsDocumentFactSuppressedParams{
		DocumentID:       docID,
		FactKey:          f.FactKey,
		ValueFingerprint: pgtype.Text{String: fp, Valid: true},
	})
	if err != nil {
		return fmt.Errorf("check fact suppression: %w", err)
	}
	if suppressed {
		return nil
	}

	df, err := upsertActiveDocumentFactTx(ctx, q, docID, f)
	if err != nil {
		return err
	}

	var excerpt pgtype.Text
	if f.Excerpt != "" {
		excerpt = pgtype.Text{String: f.Excerpt, Valid: true}
	}
	_, err = q.InsertFactEvidence(ctx, db.InsertFactEvidenceParams{
		DocumentFactID: df.ID,
		DocumentID:     docID,
		RevisionID:     revID,
		ContentHash:    contentHash,
		ContentFactID:  contentFactID,
		ProfileName:    "deterministic",
		ProfileVersion: 1,
		Extractor:      f.Extractor,
		Excerpt:        excerpt,
	})
	if err != nil {
		return fmt.Errorf("insert deterministic evidence: %w", err)
	}
	if err := s.maybeEnqueueFactEmbeddingTx(ctx, q, docID, revID, contentHash, df); err != nil {
		return err
	}
	return nil
}

func inputFromContentFact(cf db.ContentFact) FactInput {
	f := FactInput{
		ContentHash: cf.ContentHash,
		FactKey:     cf.FactKey,
		Scope:       cf.Scope,
		FactType:    FactType(cf.FactType),
		Polarity:    Polarity(cf.Polarity),
		ValueJSON:   cf.ValueJson,
		Confidence:  cf.Confidence,
		Extractor:   cf.Extractor,
	}
	if cf.ValueText.Valid {
		v := cf.ValueText.String
		f.ValueText = &v
	}
	if cf.ValueNum.Valid {
		v := cf.ValueNum.Float64
		f.ValueNum = &v
	}
	if cf.ValueNumMax.Valid {
		v := cf.ValueNumMax.Float64
		f.ValueNumMax = &v
	}
	if cf.ValueBool.Valid {
		v := cf.ValueBool.Bool
		f.ValueBool = &v
	}
	if cf.ValueUnit.Valid {
		v := cf.ValueUnit.String
		f.ValueUnit = &v
	}
	if cf.Excerpt.Valid {
		f.Excerpt = cf.Excerpt.String
	}

	return f
}

func (s *Service) materializeContentFactToDocumentTx(ctx context.Context, q *db.Queries, docID string, revID int64, cf db.ContentFact) (bool, error) {
	suppressed, err := q.IsDocumentFactSuppressed(ctx, db.IsDocumentFactSuppressedParams{
		DocumentID:       docID,
		FactKey:          cf.FactKey,
		ValueFingerprint: pgtype.Text{String: cf.ValueFingerprint, Valid: true},
	})
	if err != nil {
		return false, fmt.Errorf("check fact suppression: %w", err)
	}
	if suppressed {
		return false, nil
	}

	f := inputFromContentFact(cf)
	df, err := upsertActiveDocumentFactTx(ctx, q, docID, f)
	if err != nil {
		return false, err
	}
	_, err = q.InsertFactEvidence(ctx, db.InsertFactEvidenceParams{
		DocumentFactID: df.ID,
		DocumentID:     docID,
		RevisionID:     revID,
		ContentHash:    pgtype.Text{String: cf.ContentHash, Valid: true},
		ContentFactID:  pgtype.Int8{Int64: cf.ID, Valid: true},
		ProfileName:    cf.ProfileName,
		ProfileVersion: cf.ProfileVersion,
		Extractor:      cf.Extractor,
		Excerpt:        cf.Excerpt,
	})
	if err != nil {
		return false, err
	}
	if err := s.maybeEnqueueFactEmbeddingTx(ctx, q, docID, revID, pgtype.Text{String: cf.ContentHash, Valid: true}, df); err != nil {
		return false, err
	}
	return true, nil
}

func (s *Service) maybeEnqueueFactEmbeddingTx(
	ctx context.Context,
	q *db.Queries,
	docID string,
	revID int64,
	contentHash pgtype.Text,
	df db.DocumentFact,
) error {
	if s.embeddingModel == "" {
		return nil
	}
	if !IsEmbeddableFactType(FactType(df.FactType)) {
		return nil
	}
	if !df.ValueText.Valid || strings.TrimSpace(df.ValueText.String) == "" {
		return nil
	}
	dims := s.embeddingDims
	if dims <= 0 {
		dims = llmclient.DefaultEmbeddingDims
	}
	var rev pgtype.Int8
	if revID > 0 {
		rev = pgtype.Int8{Int64: revID, Valid: true}
	}
	dedupeKey := fmt.Sprintf("embed_fact:%d:%s:%d", df.ID, s.embeddingModel, dims)
	if err := q.EnqueueFactEmbeddingJob(ctx, db.EnqueueFactEmbeddingJobParams{
		DocumentFactID: df.ID,
		ContentHash:    contentHash,
		DocumentID:     docID,
		RevisionID:     rev,
		Model:          s.embeddingModel,
		Dims:           dims,
		DedupeKey:      dedupeKey,
	}); err != nil {
		return fmt.Errorf("enqueue embed_fact job: %w", err)
	}
	return nil
}

func (s *Service) materializeContentFactRowToDocumentTx(ctx context.Context, q *db.Queries, docID string, revID int64, cf db.ContentFact) (bool, error) {
	return s.materializeContentFactToDocumentTx(ctx, q, docID, revID, cf)
}

func profileMatchesAnyAttachment(cfg ProfileConfig, source string, attachments []ContentInput) bool {
	for _, att := range attachments {
		if cfg.Matches(source, att.Role, att.MimeType) {
			return true
		}
	}
	return false
}

func upsertContentFactTx(ctx context.Context, q *db.Queries, contentHash, profileName string, profileVersion int32, f FactInput) (db.ContentFact, error) {
	if f.FactType == "" {
		f.FactType = FactTypeStatement
	}
	if f.Polarity == "" {
		f.Polarity = PolarityPositive
	}
	if f.Confidence <= 0 {
		f.Confidence = 1.0
	}
	if f.Extractor == "" {
		f.Extractor = "deterministic"
	}

	params := db.UpsertContentFactParams{
		ContentHash:      contentHash,
		ProfileName:      profileName,
		ProfileVersion:   profileVersion,
		FactKey:          f.FactKey,
		Scope:            strings.ToLower(strings.TrimSpace(f.Scope)),
		FactType:         string(f.FactType),
		Polarity:         string(f.Polarity),
		ValueFingerprint: ComputeFactFingerprint(f),
		ValueJson:        f.ValueJSON,
		Confidence:       f.Confidence,
		Extractor:        f.Extractor,
	}
	if f.ValueText != nil {
		params.ValueText = pgtype.Text{String: *f.ValueText, Valid: true}
	}
	if f.ValueNum != nil {
		params.ValueNum = pgtype.Float8{Float64: *f.ValueNum, Valid: true}
	}
	if f.ValueNumMax != nil {
		params.ValueNumMax = pgtype.Float8{Float64: *f.ValueNumMax, Valid: true}
	}
	if f.ValueBool != nil {
		params.ValueBool = pgtype.Bool{Bool: *f.ValueBool, Valid: true}
	}
	if f.ValueUnit != nil {
		params.ValueUnit = pgtype.Text{String: *f.ValueUnit, Valid: true}
	}
	if f.Excerpt != "" {
		params.Excerpt = pgtype.Text{String: f.Excerpt, Valid: true}
	}
	return q.UpsertContentFact(ctx, params)
}

func upsertActiveDocumentFactTx(ctx context.Context, q *db.Queries, docID string, f FactInput) (db.DocumentFact, error) {
	if f.FactType == "" {
		f.FactType = FactTypeStatement
	}
	if f.Polarity == "" {
		f.Polarity = PolarityPositive
	}
	if f.Confidence <= 0 {
		f.Confidence = 1.0
	}

	params := db.UpsertActiveDocumentFactParams{
		DocumentID:       docID,
		FactKey:          f.FactKey,
		Scope:            strings.ToLower(strings.TrimSpace(f.Scope)),
		FactType:         string(f.FactType),
		Polarity:         string(f.Polarity),
		ValueFingerprint: ComputeFactFingerprint(f),
		ValueJson:        f.ValueJSON,
		Confidence:       f.Confidence,
	}
	if f.ValueText != nil {
		params.ValueText = pgtype.Text{String: *f.ValueText, Valid: true}
	}
	if f.ValueNum != nil {
		params.ValueNum = pgtype.Float8{Float64: *f.ValueNum, Valid: true}
	}
	if f.ValueNumMax != nil {
		params.ValueNumMax = pgtype.Float8{Float64: *f.ValueNumMax, Valid: true}
	}
	if f.ValueBool != nil {
		params.ValueBool = pgtype.Bool{Bool: *f.ValueBool, Valid: true}
	}
	if f.ValueUnit != nil {
		params.ValueUnit = pgtype.Text{String: *f.ValueUnit, Valid: true}
	}
	return q.UpsertActiveDocumentFact(ctx, params)
}

func factRowToView(
	id int64, docID, factKey, scope, factType, polarity string,
	valText pgtype.Text, valNum, valNumMax pgtype.Float8, valBool pgtype.Bool, valUnit pgtype.Text,
	valJSON []byte,
	confidence float64, validFrom, validTo pgtype.Timestamptz, invalidatedReason pgtype.Text,
) FactView {
	fv := FactView{
		ID:         id,
		DocumentID: docID,
		FactKey:    factKey,
		Scope:      scope,
		FactType:   FactType(factType),
		Polarity:   Polarity(polarity),
		ValueJSON:  valJSON,
		Confidence: confidence,
		ValidFrom:  validFrom.Time,
	}
	if valText.Valid {
		v := valText.String
		fv.ValueText = &v
	}
	if valNum.Valid {
		v := valNum.Float64
		fv.ValueNum = &v
	}
	if valNumMax.Valid {
		v := valNumMax.Float64
		fv.ValueNumMax = &v
	}
	if valBool.Valid {
		v := valBool.Bool
		fv.ValueBool = &v
	}
	if valUnit.Valid {
		v := valUnit.String
		fv.ValueUnit = &v
	}
	if validTo.Valid {
		t := validTo.Time
		fv.ValidTo = &t
	}
	if invalidatedReason.Valid {
		s := invalidatedReason.String
		fv.InvalidatedReason = &s
	}
	return fv
}

func asFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case pgtype.Float8:
		return x.Float64, x.Valid
	default:
		return 0, false
	}
}

func toEventView(seq int64, eventType, documentID string, revisionID pgtype.Int8, payload []byte, createdAt pgtype.Timestamptz) EventView {
	v := EventView{
		Seq:        seq,
		EventType:  eventType,
		DocumentID: documentID,
		Payload:    payload,
		CreatedAt:  createdAt.Time,
	}
	if revisionID.Valid {
		id := revisionID.Int64
		v.RevisionID = &id
	}
	return v
}
