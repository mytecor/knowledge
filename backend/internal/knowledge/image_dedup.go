package knowledge

import (
	"context"
	"encoding/base64"
	"image"
	"math"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgtype"
	"golang.org/x/image/draw"
	"golang.org/x/sync/errgroup"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

// Bump when the image encoder or preprocessing changes. Text vectors use a
// different task and must never enter this cache.
const imageSpace = "embedding:image:768:v1"

type imageEncoder interface {
	FetchMediaAsDataURI(context.Context, string, string) (string, error)
	EmbedImages(context.Context, []string) ([][]float32, error)
}

func (w *BatchExtractionWorker) planImageBatch(ctx context.Context, b db.ExtractionBatch) ([]db.SetBatchImageRepresentativeParams, error) {
	p, err := w.svc.queries.GetExtractionProfile(ctx, db.GetExtractionProfileParams{Name: b.ProfileName, Version: b.ProfileVersion})
	if err != nil {
		return nil, err
	}
	cfg, err := ParseProfileConfig(p.Config)
	if err != nil || cfg.ImageDedupCosine == 0 {
		return nil, err
	}
	rows, err := w.svc.queries.BatchImageInputs(ctx, db.BatchImageInputsParams{BatchID: b.ID, Model: imageSpace})
	if err != nil {
		return nil, err
	}
	enc, ok := w.client.(imageEncoder)
	if !ok || len(rows) == 0 {
		return nil, nil
	}
	var missing []*db.BatchImageInputsRow
	for i := range rows {
		r := &rows[i]
		if _, ok := llmclient.ParseMediaSHA256Ref(r.MediaRef.String); ok && len(r.Embedding) == 0 {
			missing = append(missing, r)
		}
	}
	// No claim locks are held during media or embedding I/O.
	budget, cancel := context.WithTimeout(ctx, 20*time.Second)
	w.fillImageCache(budget, enc, missing)
	cancel()
	near, err := w.svc.queries.NearestExtractedImages(ctx, db.NearestExtractedImagesParams{
		Model: imageSpace, Threshold: cfg.ImageDedupCosine, ProfileName: b.ProfileName,
		ProfileVersion: b.ProfileVersion, BatchID: b.ID,
	})
	if err != nil {
		return nil, err
	}
	check, stop := context.WithTimeout(ctx, 10*time.Second)
	defer stop()
	thumbs := map[string]*image.RGBA{}
	same := func(a, b string) bool {
		for _, ref := range []string{a, b} {
			if _, ok := thumbs[ref]; !ok {
				thumbs[ref] = mediaThumbnail(check, enc, ref)
			}
		}
		return visuallyEqual(thumbs[a], thumbs[b])
	}
	cached := map[string]db.NearestExtractedImagesRow{}
	for _, candidate := range near {
		cached[candidate.CustomID] = candidate
	}
	var plan []db.SetBatchImageRepresentativeParams
	var remaining []db.BatchImageInputsRow
	unavailable := 0
	for _, r := range rows {
		if !validImageVector(r.Embedding) {
			unavailable++
			continue
		}
		if candidate, ok := cached[r.CustomID]; ok && same(r.MediaRef.String, candidate.MediaRef.String) {
			plan = append(plan, db.SetBatchImageRepresentativeParams{BatchID: b.ID, CustomID: r.CustomID, ReusedHash: pgtype.Text{String: candidate.ContentHash, Valid: true}})
			continue
		}
		remaining = append(remaining, r)
	}
	for id, rep := range imageRepresentatives(remaining, cfg.ImageDedupCosine, same) {
		plan = append(plan, db.SetBatchImageRepresentativeParams{BatchID: b.ID, CustomID: id, RepresentativeID: pgtype.Text{String: rep, Valid: true}})
	}
	w.logger.Info("batch image comparison", "batch", b.ID, "images", len(rows), "reused", len(plan), "unavailable", unavailable)
	return plan, ctx.Err()
}

func (w *BatchExtractionWorker) fillImageCache(ctx context.Context, enc imageEncoder, rows []*db.BatchImageInputsRow) {
	// Bound both resident image data and the serialized gateway request.
	for len(rows) > 0 && ctx.Err() == nil {
		chunk := rows[:min(8, len(rows))]
		rows = rows[len(chunk):]
		fetched := make([]string, len(chunk))
		var g errgroup.Group
		g.SetLimit(4)
		for i, r := range chunk {
			g.Go(func() error {
				uri, err := enc.FetchMediaAsDataURI(ctx, r.MediaRef.String, r.MimeType)
				if err == nil && len(uri) <= 3<<20 {
					fetched[i] = uri
				}
				return nil
			})
		}
		_ = g.Wait()
		var inputs []string
		var targets []*db.BatchImageInputsRow
		for i, uri := range fetched {
			if uri != "" {
				inputs = append(inputs, uri)
				targets = append(targets, chunk[i])
			}
		}
		if len(inputs) == 0 {
			continue
		}
		vectors, err := enc.EmbedImages(ctx, inputs)
		if err != nil || len(vectors) != len(inputs) {
			w.logger.Warn("image embeddings unavailable, preserving unmatched requests", "remaining", len(inputs)+len(rows))
			return
		}
		for i, v := range vectors {
			if !validImageVector(v) {
				continue
			}
			targets[i].Embedding = v
			if err := w.svc.queries.CacheImageEmbedding(ctx, db.CacheImageEmbeddingParams{ContentHash: targets[i].ContentHash, Model: imageSpace, Embedding: v}); err != nil {
				w.logger.Warn("image embedding cache write failed")
				return
			}
		}
	}
}

func validImageVector(v []float32) bool {
	if len(v) != llmclient.DefaultEmbeddingDims {
		return false
	}
	var norm float64
	for _, n := range v {
		norm += float64(n) * float64(n)
	}
	return math.Abs(math.Sqrt(norm)-1) <= 0.01
}

// Compare only direct representatives in this batch. Transitive chains
// (A ~ B, B ~ C) must never suppress C when A and C differ.
func imageRepresentatives(rows []db.BatchImageInputsRow, threshold float64, same func(string, string) bool) map[string]string {
	var representatives []db.BatchImageInputsRow
	matches := map[string]string{}
	for _, row := range rows {
		if !row.RevisionID.Valid || !validImageVector(row.Embedding) {
			continue
		}

		best := threshold
		for _, candidate := range representatives {
			var dot, a, b float64
			for i, v := range row.Embedding {
				x, y := float64(v), float64(candidate.Embedding[i])
				dot += x * y
				a += x * x
				b += y * y
			}
			if score := dot / math.Sqrt(a*b); score >= best && (row.RevisionID.Int64 == candidate.RevisionID.Int64 || same(row.MediaRef.String, candidate.MediaRef.String)) {
				best = score
				matches[row.CustomID] = candidate.CustomID
			}
		}
		if _, found := matches[row.CustomID]; !found {
			representatives = append(representatives, row)
		}
	}
	return matches
}

// Across revisions, require a second, independent match on a small RGB grid.
// Never persist thumbnails or follow arbitrary external URLs.
func mediaThumbnail(ctx context.Context, enc imageEncoder, ref string) *image.RGBA {
	if _, ok := llmclient.ParseMediaSHA256Ref(ref); !ok || ctx.Err() != nil {
		return nil
	}
	uri, err := enc.FetchMediaAsDataURI(ctx, ref, "")
	if err != nil {
		return nil
	}
	_, data, ok := strings.Cut(uri, ";base64,")
	if !ok {
		return nil
	}
	cfg, _, err := image.DecodeConfig(base64.NewDecoder(base64.StdEncoding, strings.NewReader(data)))
	if err != nil || cfg.Width < 32 || cfg.Height < 32 || int64(cfg.Width)*int64(cfg.Height) > 16_777_216 {
		return nil
	}
	src, _, err := image.Decode(base64.NewDecoder(base64.StdEncoding, strings.NewReader(data)))
	if err != nil {
		return nil
	}
	dst := image.NewRGBA(image.Rect(0, 0, 32, 32))
	draw.BiLinear.Scale(dst, dst.Bounds(), src, src.Bounds(), draw.Src, nil)
	return dst
}

func visuallyEqual(a, b *image.RGBA) bool {
	if a == nil || b == nil {
		return false
	}
	var d int
	for i, x := range a.Pix {
		diff := int(x) - int(b.Pix[i])
		d += diff * diff
	}
	// RMS difference of at most five levels per RGB channel.
	return d <= 32*32*3*25
}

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
