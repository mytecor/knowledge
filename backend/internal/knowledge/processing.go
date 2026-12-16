package knowledge

import (
	"context"
	"fmt"

	"github.com/mytecor/knowledge/backend/internal/db"
)

func (s *Service) computeProcessingStatuses(
	ctx context.Context,
	q *db.Queries,
	docs []db.Document,
	contentsByRev map[int64][]ContentView,
) (map[string]*ProcessingStatus, error) {
	out := make(map[string]*ProcessingStatus, len(docs))
	if len(docs) == 0 {
		return out, nil
	}

	profiles, err := q.ListActiveExtractionProfiles(ctx)
	if err != nil {
		return nil, fmt.Errorf("list active profiles for status: %w", err)
	}
	type activeProfile struct {
		row db.ExtractionProfile
		cfg ProfileConfig
	}
	parsedProfiles := make([]activeProfile, 0, len(profiles))
	for _, p := range profiles {
		cfg, err := ParseProfileConfig(p.Config)
		if err != nil {
			continue
		}
		parsedProfiles = append(parsedProfiles, activeProfile{row: p, cfg: cfg})
	}

	docIDs := make([]string, 0, len(docs))
	hashSet := make(map[string]struct{})
	for _, d := range docs {
		docIDs = append(docIDs, d.ID)
		if d.CurrentRevisionID.Valid {
			for _, c := range contentsByRev[d.CurrentRevisionID.Int64] {
				hashSet[c.ContentHash] = struct{}{}
			}
		}
	}

	hashes := make([]string, 0, len(hashSet))
	for h := range hashSet {
		hashes = append(hashes, h)
	}

	type hashProfileKey struct {
		hash    string
		name    string
		version int32
	}
	extractedSet := make(map[hashProfileKey]struct{})
	latestJobStatus := make(map[hashProfileKey]string)
	if len(hashes) > 0 {
		extRows, err := q.ListContentExtractionsByHashes(ctx, hashes)
		if err != nil {
			return nil, fmt.Errorf("list content extractions for status: %w", err)
		}
		for _, r := range extRows {
			extractedSet[hashProfileKey{r.ContentHash, r.ProfileName, r.ProfileVersion}] = struct{}{}
		}
		jobRows, err := q.ListLatestExtractionJobsByContentHashes(ctx, hashes)
		if err != nil {
			return nil, fmt.Errorf("list latest extraction jobs for status: %w", err)
		}
		for _, r := range jobRows {
			if !r.ContentHash.Valid {
				continue
			}
			latestJobStatus[hashProfileKey{r.ContentHash.String, r.ProfileName, r.ProfileVersion}] = r.Status
		}
	}

	embProgress := make(map[string]db.GetDocumentEmbeddingProgressByDocIDsRow, len(docIDs))
	embRows, err := q.GetDocumentEmbeddingProgressByDocIDs(ctx, db.GetDocumentEmbeddingProgressByDocIDsParams{
		DocumentIds: docIDs,
		Model:       s.embeddingModel,
		Dims:        s.embeddingDims,
	})
	if err != nil {
		return nil, fmt.Errorf("get embedding progress for status: %w", err)
	}
	for _, r := range embRows {
		embProgress[r.DocumentID] = r
	}

	embFailedByDoc := make(map[string]int)
	embPendingByDoc := make(map[string]int)
	embJobRows, err := q.CountEmbeddingJobsByDocIDs(ctx, docIDs)
	if err != nil {
		return nil, fmt.Errorf("count embedding jobs for status: %w", err)
	}
	for _, r := range embJobRows {
		if !r.DocumentID.Valid {
			continue
		}
		switch r.Status {
		case "failed":
			embFailedByDoc[r.DocumentID.String] += int(r.Count)
		case "pending", "running":
			embPendingByDoc[r.DocumentID.String] += int(r.Count)
		}
	}

	for _, d := range docs {
		st := &ProcessingStatus{
			ByKind: make(map[string]ContentKindProgress),
		}
		var contents []ContentView
		if d.CurrentRevisionID.Valid {
			contents = contentsByRev[d.CurrentRevisionID.Int64]
		}

		// Group content attachments by (kind, content_hash) so duplicate attachments in a revision
		// don't double-count progress.
		type kindHashKey struct {
			kind string
			hash string
		}
		attachmentsByKey := make(map[kindHashKey][]ContentView)
		order := make([]kindHashKey, 0, len(contents))
		for _, c := range contents {
			k := kindHashKey{kind: string(c.Kind), hash: c.ContentHash}
			if _, exists := attachmentsByKey[k]; !exists {
				order = append(order, k)
			}
			attachmentsByKey[k] = append(attachmentsByKey[k], c)
		}

		totalItems := 0
		readyItems := 0
		pendingItems := 0
		failedItems := 0

		for _, kh := range order {
			atts := attachmentsByKey[kh]
			totalItems++
			kp := st.ByKind[kh.kind]
			kp.Total++

			itemReady := true
			itemPending := false
			itemFailed := false

			for _, ap := range parsedProfiles {
				if ap.row.ContentKind != "any" && ap.row.ContentKind != kh.kind {
					continue
				}
				matched := false
				for _, att := range atts {
					if ap.cfg.Matches(d.Source, att.Role, att.MimeType) {
						matched = true
						break
					}
				}
				if !matched {
					continue
				}

				hp := hashProfileKey{hash: kh.hash, name: ap.row.Name, version: ap.row.Version}
				if _, ok := extractedSet[hp]; ok {
					continue
				}
				itemReady = false
				switch latestJobStatus[hp] {
				case "failed":
					itemFailed = true
				case "pending", "running", "batched", "":
					itemPending = true
				default:
					itemPending = true
				}
			}

			switch {
			case itemReady:
				kp.Ready++
				readyItems++
			case itemPending:
				kp.Pending++
				pendingItems++
			case itemFailed:
				kp.Failed++
				failedItems++
			default:
				kp.Pending++
				pendingItems++
			}
			st.ByKind[kh.kind] = kp
		}

		for kind, kp := range st.ByKind {
			switch {
			case kp.Total == 0:
				kp.State = "none"
			case kp.Ready == kp.Total:
				kp.State = "ready"
			case kp.Ready > 0:
				kp.State = "partial"
			case kp.Failed == kp.Total:
				kp.State = "error"
			default:
				kp.State = "pending"
			}
			st.ByKind[kind] = kp
		}
		if len(st.ByKind) == 0 {
			st.ByKind = nil
		}

		ep := embProgress[d.ID]
		st.ContentsTotal = totalItems
		st.EmbeddableFacts = int(ep.EmbeddableFacts)
		st.EmbeddedFacts = int(ep.EmbeddedFacts)
		st.EmbeddingFailed = embFailedByDoc[d.ID]

		embeddingsReady := true
		if s.embeddingModel != "" && st.EmbeddableFacts > 0 {
			embeddingsReady = st.EmbeddedFacts >= st.EmbeddableFacts && embPendingByDoc[d.ID] == 0
		}

		switch {
		case totalItems == 0 && st.EmbeddableFacts == 0:
			st.State = "empty"
		case readyItems == totalItems && embeddingsReady:
			st.State = "ready"
		case (failedItems > 0 || st.EmbeddingFailed > 0) && pendingItems == 0 && embPendingByDoc[d.ID] == 0 && readyItems == 0 && st.EmbeddedFacts == 0:
			st.State = "error"
		case readyItems > 0 || st.EmbeddedFacts > 0:
			st.State = "partial"
		default:
			st.State = "pending"
		}
		out[d.ID] = st
	}
	return out, nil
}
