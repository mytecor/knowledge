package knowledge

import (
	"context"

	"github.com/jackc/pgx/v5/pgtype"

	"github.com/mytecor/knowledge/backend/internal/db"
)

// Drain only legacy plans saved before Depot took ownership of visual matching.
func (w *BatchExtractionWorker) applyCachedImage(ctx context.Context, b db.ExtractionBatch, item db.ExtractionBatchItem) error {
	q := w.svc.queries
	rows, err := q.ListContentFactsByHashAndProfile(ctx, db.ListContentFactsByHashAndProfileParams{
		ContentHash: item.ReusedHash.String, ProfileName: b.ProfileName, ProfileVersion: b.ProfileVersion})
	if err != nil {
		return err
	}
	facts := make([]FactInput, 0, len(rows))
	for _, row := range rows {
		f := inputFromContentFact(row)
		f.ContentHash = item.ContentHash
		facts = append(facts, f)
	}
	res, err := w.svc.ApplyContentExtraction(ctx, ApplyExtractionRequest{ContentHash: item.ContentHash, ProfileName: b.ProfileName, ProfileVersion: b.ProfileVersion, Facts: facts})
	if err != nil {
		return err
	}
	tx, err := w.svc.pool.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	q = q.WithTx(tx)
	status := "completed"
	if res.Stale {
		status = "stale"
		err = q.MarkExtractionJobStale(ctx, db.MarkExtractionJobStaleParams{ID: item.JobID, LastError: pgtype.Text{String: "content no longer in current revision", Valid: true}})
	} else {
		err = q.CompleteExtractionJob(ctx, item.JobID)
	}
	if err != nil {
		return err
	}
	if err = q.UpdateExtractionBatchItemStatus(ctx, db.UpdateExtractionBatchItemStatusParams{BatchID: b.ID, CustomID: item.CustomID, Status: status}); err != nil {
		return err
	}
	return tx.Commit(ctx)
}
