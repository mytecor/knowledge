package knowledge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"

	"github.com/mytecor/knowledge/backend/internal/db"
)

const maxBatchGetDocuments = 500

// AssertDocumentFacts attaches external enrichment facts (e.g. geocoder) or manual
// operator assertions/overrides to an existing document without creating a new scraper revision.
func (s *Service) AssertDocumentFacts(ctx context.Context, req AssertDocumentFactsRequest) (*AssertDocumentFactsResult, error) {
	docID := strings.TrimSpace(req.DocumentID)
	if docID == "" {
		return nil, fmt.Errorf("%w: document_id is required", ErrInvalidInput)
	}
	source := strings.TrimSpace(req.Source)
	if source == "" {
		source = "manual"
	}
	if strings.EqualFold(source, "deterministic") {
		return nil, fmt.Errorf("%w: source \"deterministic\" is reserved for revision ingestion", ErrInvalidInput)
	}

	replaceKeys := normalizeSelectorList(req.ReplaceKeys)
	overrideKeys := normalizeSelectorList(req.OverrideKeys)
	if len(req.Facts) == 0 && len(replaceKeys) == 0 && !req.ReplaceAll && len(overrideKeys) == 0 {
		return nil, fmt.Errorf("%w: at least one fact, replace_keys, replace_all, or override_keys is required", ErrInvalidInput)
	}

	assertedKeys := make([]string, 0, len(req.Facts))
	for i, f := range req.Facts {
		k := strings.TrimSpace(f.FactKey)
		if k == "" {
			return nil, fmt.Errorf("%w: facts[%d].fact_key is required", ErrInvalidInput, i)
		}
		assertedKeys = append(assertedKeys, k)
	}
	if req.Override {
		overrideKeys = normalizeSelectorList(append(overrideKeys, assertedKeys...))
		if !req.ReplaceAll {
			replaceKeys = normalizeSelectorList(append(replaceKeys, assertedKeys...))
		}
	}

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return nil, fmt.Errorf("begin assert facts tx: %w", err)
	}
	defer tx.Rollback(ctx)

	q := s.queries.WithTx(tx)
	doc, err := q.GetDocumentForUpdate(ctx, docID)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("lock document: %w", err)
	}
	if doc.DeletedAt.Valid || !doc.CurrentRevisionID.Valid {
		return nil, fmt.Errorf("%w: cannot assert facts on deleted or uninitialized document", ErrConflict)
	}

	revID := doc.CurrentRevisionID.Int64
	reason := strings.TrimSpace(req.Reason)
	if reason == "" {
		if len(overrideKeys) > 0 {
			reason = "manual_override"
		} else {
			reason = "assert_replaced"
		}
	}

	needInvalidation := false
	if req.ReplaceAll {
		revoked, err := q.RevokeEvidencesByProfileAndKeys(ctx, db.RevokeEvidencesByProfileAndKeysParams{
			RevokedReason: pgtype.Text{String: "assert_replaced", Valid: true},
			DocumentID:    docID,
			ProfileName:   source,
			FactKeys:      nil,
		})
		if err != nil {
			return nil, fmt.Errorf("revoke prior source evidences: %w", err)
		}
		if revoked > 0 {
			needInvalidation = true
		}
	} else if len(replaceKeys) > 0 {
		revoked, err := q.RevokeEvidencesByProfileAndKeys(ctx, db.RevokeEvidencesByProfileAndKeysParams{
			RevokedReason: pgtype.Text{String: "assert_replaced", Valid: true},
			DocumentID:    docID,
			ProfileName:   source,
			FactKeys:      replaceKeys,
		})
		if err != nil {
			return nil, fmt.Errorf("revoke prior source evidences by keys: %w", err)
		}
		if revoked > 0 {
			needInvalidation = true
		}
	}

	suppressions := make([]FactSuppressionView, 0, len(overrideKeys))
	if len(overrideKeys) > 0 {
		revoked, err := q.RevokeCompetingEvidencesForKeys(ctx, db.RevokeCompetingEvidencesForKeysParams{
			RevokedReason:   pgtype.Text{String: "manual_override", Valid: true},
			DocumentID:      docID,
			ExcludedProfile: source,
			FactKeys:        overrideKeys,
		})
		if err != nil {
			return nil, fmt.Errorf("revoke competing evidences: %w", err)
		}
		if revoked > 0 {
			needInvalidation = true
		}
		for _, k := range overrideKeys {
			sr, err := q.UpsertDocumentKeySuppression(ctx, db.UpsertDocumentKeySuppressionParams{
				DocumentID: docID,
				FactKey:    k,
				Reason:     reason,
				CreatedBy:  source,
			})
			if err != nil {
				return nil, fmt.Errorf("upsert override suppression for %s: %w", k, err)
			}
			suppressions = append(suppressions, suppressionRowToView(sr))
		}
	}

	applied := make([]FactView, 0, len(req.Facts))
	for _, f := range req.Facts {
		f.FactKey = strings.TrimSpace(f.FactKey)
		if f.FactType == "" {
			f.FactType = FactTypeStatement
		}
		if f.Polarity == "" {
			f.Polarity = PolarityPositive
		}
		if f.Confidence <= 0 {
			f.Confidence = 1.0
		}
		if strings.TrimSpace(f.Extractor) == "" {
			f.Extractor = source
		}

		var contentHash pgtype.Text
		if strings.TrimSpace(f.ContentHash) != "" {
			isCurrent, err := q.IsContentInCurrentRevision(ctx, db.IsContentInCurrentRevisionParams{
				ID:          docID,
				ContentHash: f.ContentHash,
			})
			if err != nil {
				return nil, fmt.Errorf("verify content hash: %w", err)
			}
			if !isCurrent {
				return nil, fmt.Errorf("%w: fact references content_hash %s not in current revision", ErrInvalidInput, f.ContentHash)
			}
			contentHash = pgtype.Text{String: f.ContentHash, Valid: true}
		}

		df, err := upsertActiveDocumentFactTx(ctx, q, docID, f)
		if err != nil {
			return nil, fmt.Errorf("upsert asserted fact %s: %w", f.FactKey, err)
		}

		var excerpt pgtype.Text
		if strings.TrimSpace(f.Excerpt) != "" {
			excerpt = pgtype.Text{String: strings.TrimSpace(f.Excerpt), Valid: true}
		}
		if _, err := q.InsertFactEvidence(ctx, db.InsertFactEvidenceParams{
			DocumentFactID: df.ID,
			DocumentID:     docID,
			RevisionID:     revID,
			ContentHash:    contentHash,
			ContentFactID:  pgtype.Int8{},
			ProfileName:    source,
			ProfileVersion: 1,
			Extractor:      f.Extractor,
			Excerpt:        excerpt,
		}); err != nil {
			return nil, fmt.Errorf("insert asserted evidence: %w", err)
		}
		if err := s.maybeEnqueueFactEmbeddingTx(ctx, q, docID, revID, contentHash, df); err != nil {
			return nil, err
		}

		applied = append(applied, factRowToView(
			df.ID, df.DocumentID, df.FactKey, df.Scope, df.FactType, df.Polarity,
			df.ValueText, df.ValueNum, df.ValueNumMax, df.ValueBool, df.ValueUnit, df.ValueJson,
			df.Confidence, df.ValidFrom, df.ValidTo, df.InvalidatedReason,
		))
	}

	invalidatedIDs := make([]int64, 0)
	if needInvalidation {
		invReason := "assert_replaced"
		if len(overrideKeys) > 0 {
			invReason = "manual_override"
		}
		invalidated, err := q.InvalidateUnsupportedDocumentFacts(ctx, db.InvalidateUnsupportedDocumentFactsParams{
			DocumentID:        docID,
			InvalidatedReason: pgtype.Text{String: invReason, Valid: true},
		})
		if err != nil {
			return nil, fmt.Errorf("invalidate unsupported facts: %w", err)
		}
		for _, row := range invalidated {
			invalidatedIDs = append(invalidatedIDs, row.ID)
		}
	}

	payload, _ := json.Marshal(map[string]any{
		"source":               source,
		"applied_count":        len(applied),
		"invalidated_fact_ids": invalidatedIDs,
		"override_keys":        overrideKeys,
	})
	evt, err := q.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
		EventType:  "facts.updated",
		DocumentID: docID,
		RevisionID: pgtype.Int8{Int64: revID, Valid: true},
		Payload:    payload,
	})
	if err != nil {
		return nil, fmt.Errorf("insert facts.updated event: %w", err)
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit assert facts tx: %w", err)
	}

	res := &AssertDocumentFactsResult{
		DocumentID:         docID,
		Source:             source,
		AppliedFacts:       applied,
		InvalidatedFactIDs: invalidatedIDs,
		EventSeq:           &evt.Seq,
	}
	if len(suppressions) > 0 {
		res.Suppressions = suppressions
	}
	return res, nil
}

// SuppressDocumentFact suppresses either a specific fact value or an entire fact_key
// on a document, immediately closing matching active facts and preventing automated
// profiles or deterministic revisions from reviving them until lifted.
func (s *Service) SuppressDocumentFact(ctx context.Context, req SuppressFactRequest) (*SuppressFactResult, error) {
	docID := strings.TrimSpace(req.DocumentID)
	if docID == "" {
		return nil, fmt.Errorf("%w: document_id is required", ErrInvalidInput)
	}
	if req.FactID == nil && strings.TrimSpace(req.FactKey) == "" {
		return nil, fmt.Errorf("%w: either fact_id or fact_key is required", ErrInvalidInput)
	}
	createdBy := strings.TrimSpace(req.CreatedBy)
	if createdBy == "" {
		createdBy = "manual"
	}
	reason := strings.TrimSpace(req.Reason)

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return nil, fmt.Errorf("begin suppress fact tx: %w", err)
	}
	defer tx.Rollback(ctx)

	q := s.queries.WithTx(tx)
	doc, err := q.GetDocumentForUpdate(ctx, docID)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("lock document: %w", err)
	}

	factKey := strings.TrimSpace(req.FactKey)
	valueFP := strings.TrimSpace(req.ValueFingerprint)
	if req.FactID != nil {
		row, err := q.GetDocumentFactByID(ctx, db.GetDocumentFactByIDParams{
			ID:         *req.FactID,
			DocumentID: docID,
		})
		if err != nil {
			if errors.Is(err, pgx.ErrNoRows) {
				return nil, ErrNotFound
			}
			return nil, fmt.Errorf("get document fact %d: %w", *req.FactID, err)
		}
		factKey = row.FactKey
		valueFP = row.ValueFingerprint
	}

	var sr db.DocumentFactSuppression
	var fpParam pgtype.Text
	if valueFP != "" {
		fpParam = pgtype.Text{String: valueFP, Valid: true}
		sr, err = q.UpsertDocumentValueSuppression(ctx, db.UpsertDocumentValueSuppressionParams{
			DocumentID:       docID,
			FactKey:          factKey,
			ValueFingerprint: fpParam,
			Reason:           reason,
			CreatedBy:        createdBy,
		})
	} else {
		sr, err = q.UpsertDocumentKeySuppression(ctx, db.UpsertDocumentKeySuppressionParams{
			DocumentID: docID,
			FactKey:    factKey,
			Reason:     reason,
			CreatedBy:  createdBy,
		})
	}
	if err != nil {
		return nil, fmt.Errorf("upsert suppression: %w", err)
	}

	revoked, err := q.RevokeEvidencesForSuppressedFact(ctx, db.RevokeEvidencesForSuppressedFactParams{
		RevokedReason:    pgtype.Text{String: "suppressed", Valid: true},
		DocumentID:       docID,
		FactKey:          factKey,
		ValueFingerprint: fpParam,
	})
	if err != nil {
		return nil, fmt.Errorf("revoke suppressed evidences: %w", err)
	}

	invalidatedIDs := make([]int64, 0)
	if revoked > 0 {
		invalidated, err := q.InvalidateUnsupportedDocumentFacts(ctx, db.InvalidateUnsupportedDocumentFactsParams{
			DocumentID:        docID,
			InvalidatedReason: pgtype.Text{String: "suppressed", Valid: true},
		})
		if err != nil {
			return nil, fmt.Errorf("invalidate suppressed facts: %w", err)
		}
		for _, row := range invalidated {
			invalidatedIDs = append(invalidatedIDs, row.ID)
		}
	}

	payload, _ := json.Marshal(map[string]any{
		"suppression_id":       sr.ID,
		"fact_key":             factKey,
		"value_fingerprint":    valueFP,
		"invalidated_fact_ids": invalidatedIDs,
	})
	evt, err := q.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
		EventType:  "facts.updated",
		DocumentID: docID,
		RevisionID: doc.CurrentRevisionID,
		Payload:    payload,
	})
	if err != nil {
		return nil, fmt.Errorf("insert suppression event: %w", err)
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit suppress fact tx: %w", err)
	}
	return &SuppressFactResult{
		Suppression:        suppressionRowToView(sr),
		InvalidatedFactIDs: invalidatedIDs,
		EventSeq:           &evt.Seq,
	}, nil
}

// LiftDocumentFactSuppression deactivates an active fact suppression on a document.
func (s *Service) LiftDocumentFactSuppression(ctx context.Context, documentID string, suppressionID int64) (*FactSuppressionView, error) {
	docID := strings.TrimSpace(documentID)
	if docID == "" || suppressionID <= 0 {
		return nil, fmt.Errorf("%w: document_id and positive suppression_id are required", ErrInvalidInput)
	}

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return nil, fmt.Errorf("begin lift suppression tx: %w", err)
	}
	defer tx.Rollback(ctx)

	q := s.queries.WithTx(tx)
	doc, err := q.GetDocumentForUpdate(ctx, docID)
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("lock document: %w", err)
	}

	sr, err := q.LiftDocumentFactSuppression(ctx, db.LiftDocumentFactSuppressionParams{
		ID:         suppressionID,
		DocumentID: docID,
	})
	if err != nil {
		if errors.Is(err, pgx.ErrNoRows) {
			return nil, ErrNotFound
		}
		return nil, fmt.Errorf("lift suppression: %w", err)
	}

	payload, _ := json.Marshal(map[string]any{
		"lifted_suppression_id": sr.ID,
		"fact_key":              sr.FactKey,
	})
	if _, err := q.InsertKnowledgeEvent(ctx, db.InsertKnowledgeEventParams{
		EventType:  "facts.updated",
		DocumentID: docID,
		RevisionID: doc.CurrentRevisionID,
		Payload:    payload,
	}); err != nil {
		return nil, fmt.Errorf("insert lift suppression event: %w", err)
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit lift suppression tx: %w", err)
	}
	view := suppressionRowToView(sr)
	return &view, nil
}

// BatchGetDocuments fetches multiple document snapshots in a single repeatable-read
// transaction using bounded set queries (avoiding N+1 round trips).
func (s *Service) BatchGetDocuments(ctx context.Context, req BatchGetDocumentsRequest) (*BatchGetDocumentsResult, error) {
	if len(req.DocumentIDs) > maxBatchGetDocuments {
		return nil, fmt.Errorf("%w: document_ids exceeds maximum batch size of %d", ErrInvalidInput, maxBatchGetDocuments)
	}
	orderedIDs := normalizeSelectorList(req.DocumentIDs)
	if len(orderedIDs) == 0 {
		return &BatchGetDocumentsResult{
			Documents:  []DocumentSnapshot{},
			MissingIDs: []string{},
		}, nil
	}

	includeContents := true
	if req.IncludeContents != nil {
		includeContents = *req.IncludeContents
	}
	includeFacts := true
	if req.IncludeFacts != nil {
		includeFacts = *req.IncludeFacts
	}
	includeEvidences := true
	if req.IncludeEvidences != nil {
		includeEvidences = *req.IncludeEvidences
	}
	factKeys := normalizeSelectorList(req.FactKeys)

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{
		IsoLevel:   pgx.RepeatableRead,
		AccessMode: pgx.ReadOnly,
	})
	if err != nil {
		return nil, fmt.Errorf("begin batch get tx: %w", err)
	}
	defer tx.Rollback(ctx)
	q := s.queries.WithTx(tx)

	docRows, err := q.ListDocumentsByIDs(ctx, orderedIDs)
	if err != nil {
		return nil, fmt.Errorf("list documents by ids: %w", err)
	}

	docsByID := make(map[string]db.Document, len(docRows))
	foundIDs := make([]string, 0, len(docRows))
	revIDs := make([]int64, 0, len(docRows))
	for _, d := range docRows {
		docsByID[d.ID] = d
		foundIDs = append(foundIDs, d.ID)
		if d.CurrentRevisionID.Valid {
			revIDs = append(revIDs, d.CurrentRevisionID.Int64)
		}
	}

	contentsByRev := make(map[int64][]ContentView)
	if (includeContents || req.IncludeProcessing) && len(revIDs) > 0 {
		cRows, err := q.ListRevisionContentsByRevisionIDs(ctx, revIDs)
		if err != nil {
			return nil, fmt.Errorf("list batch revision contents: %w", err)
		}
		for _, c := range cRows {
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
			contentsByRev[c.RevisionID] = append(contentsByRev[c.RevisionID], cv)
		}
	}

	factsByDoc := make(map[string][]FactView)
	var exportedVecs map[string][]float32
	if includeFacts && len(foundIDs) > 0 {
		var allFactIDs []int64
		switch {
		case req.IncludeHistory:
			rows, err := q.ListDocumentFactHistoryByDocIDs(ctx, db.ListDocumentFactHistoryByDocIDsParams{
				DocumentIds: foundIDs,
				FactKeys:    factKeys,
			})
			if err != nil {
				return nil, fmt.Errorf("list batch fact history: %w", err)
			}
			for _, r := range rows {
				fv := factRowToView(r.ID, r.DocumentID, r.FactKey, r.Scope, r.FactType, r.Polarity,
					r.ValueText, r.ValueNum, r.ValueNumMax, r.ValueBool, r.ValueUnit, r.ValueJson,
					r.Confidence, r.ValidFrom, r.ValidTo, r.InvalidatedReason)
				factsByDoc[r.DocumentID] = append(factsByDoc[r.DocumentID], fv)
				allFactIDs = append(allFactIDs, r.ID)
			}
		case req.AsOf != nil:
			rows, err := q.ListDocumentFactsAsOfByDocIDs(ctx, db.ListDocumentFactsAsOfByDocIDsParams{
				DocumentIds: foundIDs,
				AsOf:        pgtype.Timestamptz{Time: req.AsOf.UTC(), Valid: true},
				FactKeys:    factKeys,
			})
			if err != nil {
				return nil, fmt.Errorf("list batch facts as_of: %w", err)
			}
			for _, r := range rows {
				fv := factRowToView(r.ID, r.DocumentID, r.FactKey, r.Scope, r.FactType, r.Polarity,
					r.ValueText, r.ValueNum, r.ValueNumMax, r.ValueBool, r.ValueUnit, r.ValueJson,
					r.Confidence, r.ValidFrom, r.ValidTo, r.InvalidatedReason)
				factsByDoc[r.DocumentID] = append(factsByDoc[r.DocumentID], fv)
				allFactIDs = append(allFactIDs, r.ID)
			}
		default:
			rows, err := q.ListActiveDocumentFactsByDocIDs(ctx, db.ListActiveDocumentFactsByDocIDsParams{
				DocumentIds: foundIDs,
				FactKeys:    factKeys,
			})
			if err != nil {
				return nil, fmt.Errorf("list batch active facts: %w", err)
			}
			for _, r := range rows {
				fv := factRowToView(r.ID, r.DocumentID, r.FactKey, r.Scope, r.FactType, r.Polarity,
					r.ValueText, r.ValueNum, r.ValueNumMax, r.ValueBool, r.ValueUnit, r.ValueJson,
					r.Confidence, r.ValidFrom, r.ValidTo, r.InvalidatedReason)
				factsByDoc[r.DocumentID] = append(factsByDoc[r.DocumentID], fv)
				allFactIDs = append(allFactIDs, r.ID)
			}
		}

		if includeEvidences && len(allFactIDs) > 0 {
			evRows, err := q.ListEvidencesByDocumentFactIDs(ctx, allFactIDs)
			if err != nil {
				return nil, fmt.Errorf("list batch fact evidences: %w", err)
			}
			evByFact := make(map[int64][]FactEvidenceView)
			for _, ev := range evRows {
				evByFact[ev.DocumentFactID] = append(evByFact[ev.DocumentFactID], evidenceRowToView(ev))
			}
			for docID, fvs := range factsByDoc {
				for i := range fvs {
					fvs[i].Evidences = evByFact[fvs[i].ID]
				}
				factsByDoc[docID] = fvs
			}
		}

		if req.IncludeEmbeddings && len(allFactIDs) > 0 {
			embRows, err := q.ListFactEmbeddingsByFactIDs(ctx, db.ListFactEmbeddingsByFactIDsParams{
				FactIds: allFactIDs, KnownKeys: req.KnownEmbeddingKeys,
			})
			if err != nil {
				return nil, fmt.Errorf("list batch fact embeddings: %w", err)
			}
			refsByFact := make(map[int64][]FactEmbeddingRef, len(embRows))
			exportedVecs = make(map[string][]float32)
			for _, er := range embRows {
				if !er.DocumentFactID.Valid || !er.TextHash.Valid || er.TextHash.String == "" {
					continue
				}
				fid := er.DocumentFactID.Int64
				key := EmbeddingVectorKey(er.Model, er.Dims, er.TextHash.String)
				if _, seen := exportedVecs[key]; !seen && er.EmbeddingText != "" {
					vec, parseErr := ParseVector(er.EmbeddingText)
					if parseErr != nil || len(vec) != int(er.Dims) {
						continue
					}
					exportedVecs[key] = vec
				}
				refsByFact[fid] = append(refsByFact[fid], FactEmbeddingRef{
					Model:    er.Model,
					Dims:     er.Dims,
					TextHash: er.TextHash.String,
				})
			}
			for docID, fvs := range factsByDoc {
				for i := range fvs {
					if refs := refsByFact[fvs[i].ID]; len(refs) > 0 {
						fvs[i].Embeddings = refs
					}
				}
				factsByDoc[docID] = fvs
			}
		}
	}

	supByDoc := make(map[string][]FactSuppressionView)
	if len(foundIDs) > 0 {
		supRows, err := q.ListActiveDocumentSuppressionsByDocIDs(ctx, foundIDs)
		if err != nil {
			return nil, fmt.Errorf("list batch suppressions: %w", err)
		}
		for _, sr := range supRows {
			supByDoc[sr.DocumentID] = append(supByDoc[sr.DocumentID], suppressionRowToView(sr))
		}
	}

	var statusByDoc map[string]*ProcessingStatus
	if req.IncludeProcessing && req.AsOf == nil && !req.IncludeHistory && len(docRows) > 0 {
		activeDocs := make([]db.Document, 0, len(docRows))
		for _, d := range docRows {
			if !d.DeletedAt.Valid {
				activeDocs = append(activeDocs, d)
			}
		}
		if len(activeDocs) > 0 {
			statusByDoc, err = s.computeProcessingStatuses(ctx, q, activeDocs, contentsByRev)
			if err != nil {
				return nil, err
			}
		}
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit batch get tx: %w", err)
	}

	res := &BatchGetDocumentsResult{
		Documents:        make([]DocumentSnapshot, 0, len(foundIDs)),
		MissingIDs:       make([]string, 0),
		EmbeddingVectors: exportedVecs,
	}
	for _, id := range orderedIDs {
		doc, ok := docsByID[id]
		if !ok {
			res.MissingIDs = append(res.MissingIDs, id)
			continue
		}
		snap := DocumentSnapshot{
			DocumentID: doc.ID,
			Source:     doc.Source,
			Contents:   []ContentView{},
			Facts:      []FactView{},
		}
		if doc.CurrentRevisionID.Valid {
			revID := doc.CurrentRevisionID.Int64
			snap.CurrentRevisionID = &revID
			if includeContents {
				if cs := contentsByRev[revID]; len(cs) > 0 {
					snap.Contents = cs
				}
			}
		}
		if doc.DeletedAt.Valid {
			t := doc.DeletedAt.Time
			snap.DeletedAt = &t
		}
		if includeFacts {
			if fs := factsByDoc[doc.ID]; len(fs) > 0 {
				snap.Facts = fs
			}
		}
		if sups := supByDoc[doc.ID]; len(sups) > 0 {
			snap.Suppressions = sups
		}
		if statusByDoc != nil {
			snap.Processing = statusByDoc[doc.ID]
		}
		res.Documents = append(res.Documents, snap)
	}
	return res, nil
}

// ListDocuments returns cursor-paginated documents alongside an MVCC-safe event
// sequence watermark in the same repeatable-read snapshot for consumer bootstrapping.
func (s *Service) ListDocuments(ctx context.Context, filter ListDocumentsFilter) (*DocumentListResult, error) {
	limit := filter.Limit
	if limit <= 0 || limit > 1000 {
		limit = 100
	}
	sources := normalizeSelectorList(filter.Sources)

	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{
		IsoLevel:   pgx.RepeatableRead,
		AccessMode: pgx.ReadOnly,
	})
	if err != nil {
		return nil, fmt.Errorf("begin list documents tx: %w", err)
	}
	defer tx.Rollback(ctx)
	q := s.queries.WithTx(tx)

	watermark, err := q.GetVisibleEventWatermark(ctx)
	if err != nil {
		return nil, fmt.Errorf("get visible event watermark: %w", err)
	}

	rows, err := q.ListDocumentsCursor(ctx, db.ListDocumentsCursorParams{
		IncludeDeleted: filter.IncludeDeleted,
		Sources:        sources,
		AfterID:        strings.TrimSpace(filter.AfterID),
		LimitRows:      limit + 1,
	})
	if err != nil {
		return nil, fmt.Errorf("list documents cursor: %w", err)
	}

	if err := tx.Commit(ctx); err != nil {
		return nil, fmt.Errorf("commit list documents tx: %w", err)
	}

	hasMore := len(rows) > int(limit)
	if hasMore {
		rows = rows[:limit]
	}

	docs := make([]DocumentSummary, 0, len(rows))
	for _, r := range rows {
		ds := DocumentSummary{
			DocumentID: r.ID,
			Source:     r.Source,
			CreatedAt:  r.CreatedAt.Time,
			UpdatedAt:  r.UpdatedAt.Time,
		}
		if r.CurrentRevisionID.Valid {
			v := r.CurrentRevisionID.Int64
			ds.CurrentRevisionID = &v
		}
		if r.DeletedAt.Valid {
			t := r.DeletedAt.Time
			ds.DeletedAt = &t
		}
		docs = append(docs, ds)
	}

	var nextCursor string
	if hasMore && len(docs) > 0 {
		nextCursor = docs[len(docs)-1].DocumentID
	}

	return &DocumentListResult{
		Documents:        docs,
		NextCursor:       nextCursor,
		HasMore:          hasMore,
		SnapshotEventSeq: watermark,
	}, nil
}

func suppressionRowToView(sr db.DocumentFactSuppression) FactSuppressionView {
	v := FactSuppressionView{
		ID:         sr.ID,
		DocumentID: sr.DocumentID,
		FactKey:    sr.FactKey,
		Reason:     sr.Reason,
		CreatedBy:  sr.CreatedBy,
		Active:     sr.Active,
		CreatedAt:  sr.CreatedAt.Time,
	}
	if sr.ValueFingerprint.Valid {
		s := sr.ValueFingerprint.String
		v.ValueFingerprint = &s
	}
	if sr.LiftedAt.Valid {
		t := sr.LiftedAt.Time
		v.LiftedAt = &t
	}
	return v
}

func evidenceRowToView(ev db.FactEvidence) FactEvidenceView {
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
	return v
}
