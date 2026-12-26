package searchcore

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgtype"
	"github.com/mytecor/knowledge/backend/internal/db"
)

// The upstream and replica have different sequences. Match on the replica's
// existing unique key so the first incremental event also preserves pre-upgrade IDs.
type factKey struct {
	document, key, fingerprint string
}

type replicaFact struct {
	id         int64
	confidence float64
	validFrom  time.Time
	links      map[string]db.ListReplicaFactsRow
}

// reconcileFacts runs under the document locks acquired by applyBatch. Snapshots
// are authoritative for these documents only, including the empty set on deletion.
func reconcileFacts(ctx context.Context, q *db.Queries, ids []string, docs []DocumentSnapshot) error {
	rows, err := q.ListReplicaFacts(ctx, ids)
	if err != nil {
		return err
	}
	existing := make(map[factKey]*replicaFact, len(rows))
	for _, r := range rows {
		k := factKey{r.DocumentID, r.FactKey, r.ValueFingerprint}
		f := existing[k]
		if f == nil {
			f = &replicaFact{id: r.ID, confidence: r.Confidence, validFrom: r.ValidFrom.Time, links: make(map[string]db.ListReplicaFactsRow)}
			existing[k] = f
		}
		if r.LinkID.Valid {
			f.links[r.Model.String] = r
		}
	}

	var writes []db.UpsertReplicaFactParams
	var newRefs [][]FactEmbeddingRef
	var links []db.UpsertReplicaLinkParams
	var removeLinks []int64
	for _, doc := range docs {
		if doc.DeletedAt != nil {
			continue
		}
		for _, f := range doc.Facts {
			if f.ValidTo != nil {
				continue
			}
			k := factKey{doc.DocumentID, f.FactKey, replicaFactFingerprint(f)}
			old := existing[k]
			delete(existing, k)
			if old == nil || old.confidence != f.Confidence || !old.validFrom.Equal(f.ValidFrom.Truncate(time.Microsecond)) {
				writes = append(writes, replicaFactParams(k, f))
				if old == nil {
					newRefs = append(newRefs, f.Embeddings)
					continue
				}
				newRefs = append(newRefs, nil)
			}
			// Embeddings may arrive or disappear independently of the fact.
			for _, ref := range f.Embeddings {
				if !validRef(ref) {
					continue
				}
				prev, ok := old.links[ref.Model]
				delete(old.links, ref.Model)
				if ok && prev.Dims.Int32 == ref.Dims && prev.TextHash.String == ref.TextHash {
					continue
				}
				links = append(links, replicaLink(doc.DocumentID, old.id, ref))
			}
			for _, link := range old.links {
				removeLinks = append(removeLinks, link.LinkID.Int64)
			}
		}
	}
	if len(existing) > 0 {
		stale := make([]int64, 0, len(existing))
		for _, f := range existing {
			stale = append(stale, f.id)
		}
		// ON DELETE CASCADE removes links, but leaves shared cache entries intact.
		if err := q.DeleteReplicaFacts(ctx, stale); err != nil {
			return err
		}
	}
	if len(removeLinks) > 0 {
		if err := q.DeleteReplicaLinks(ctx, removeLinks); err != nil {
			return err
		}
	}
	if len(writes) > 0 {
		results := q.UpsertReplicaFact(ctx, writes)
		var firstErr error
		results.QueryRow(func(i int, id int64, err error) {
			if firstErr != nil {
				return
			}
			if err != nil {
				firstErr = fmt.Errorf("upsert fact: %w", err)
				return
			}
			for _, ref := range newRefs[i] {
				if validRef(ref) {
					links = append(links, replicaLink(writes[i].DocumentID, id, ref))
				}
			}
		})
		if firstErr != nil {
			return firstErr
		}
		if err := results.Close(); err != nil {
			return err
		}
	}
	if len(links) > 0 {
		results := q.UpsertReplicaLink(ctx, links)
		var firstErr error
		results.Exec(func(_ int, err error) {
			if firstErr == nil && err != nil {
				firstErr = fmt.Errorf("upsert link: %w", err)
			}
		})
		if firstErr != nil {
			return firstErr
		}
		if err := results.Close(); err != nil {
			return err
		}
	}
	return nil
}

func validRef(ref FactEmbeddingRef) bool {
	return ref.Model != "" && ref.Dims > 0 && ref.TextHash != ""
}

func replicaLink(doc string, id int64, ref FactEmbeddingRef) db.UpsertReplicaLinkParams {
	return db.UpsertReplicaLinkParams{
		DocumentID: pgtype.Text{String: doc, Valid: true}, DocumentFactID: pgtype.Int8{Int64: id, Valid: true},
		Model: ref.Model, Dims: ref.Dims, TextHash: pgtype.Text{String: ref.TextHash, Valid: true},
	}
}

func replicaFactParams(k factKey, f FactView) db.UpsertReplicaFactParams {
	p := db.UpsertReplicaFactParams{
		DocumentID: k.document, FactKey: k.key, Scope: strings.ToLower(strings.TrimSpace(f.Scope)),
		ValueFingerprint: k.fingerprint,
		FactType:         string(f.FactType), Polarity: string(f.Polarity), Confidence: f.Confidence,
		ValidFrom: pgtype.Timestamptz{Time: f.ValidFrom, Valid: true},
	}
	if len(f.ValueJSON) > 0 {
		p.ValueJson = f.ValueJSON
	}
	if f.ValueText != nil {
		p.ValueText = pgtype.Text{String: *f.ValueText, Valid: true}
	}
	if f.ValueUnit != nil {
		p.ValueUnit = pgtype.Text{String: *f.ValueUnit, Valid: true}
	}
	if f.ValueNum != nil {
		p.ValueNum = pgtype.Float8{Float64: *f.ValueNum, Valid: true}
	}
	if f.ValueNumMax != nil {
		p.ValueNumMax = pgtype.Float8{Float64: *f.ValueNumMax, Valid: true}
	}
	if f.ValueBool != nil {
		p.ValueBool = pgtype.Bool{Bool: *f.ValueBool, Valid: true}
	}
	return p
}
