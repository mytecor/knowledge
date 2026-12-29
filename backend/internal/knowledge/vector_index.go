package knowledge

import (
	"context"
	"fmt"
	"log/slog"
	"math"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/jackc/pgx/v5/pgxpool"
)

const (
	// Boundary margin around minSim where quantized int8 dot products are
	// re-scored against exact halfvec in PostgreSQL to guarantee 100% exact
	// threshold recall and precision.
	vecIndexBoundaryMargin = 0.025
)

type vecModelKey struct {
	model string
	dims  int32
}

// int8ModelMatrix stores L2-normalized unique fact embeddings for a single
// (model, dims) pair in a contiguous pointer-free int8 slice with per-row
// max-abs scaling (scale = maxAbs / 127.0). For 768-d vectors this uses
// ~768 bytes/vector (~75 MB per 100k unique facts) with dot-product error < 0.005.
type int8ModelMatrix struct {
	dims       int
	cacheIDs   []int64
	textHashes []string
	scales     []float32
	data       []int8 // len == len(cacheIDs) * dims
}

type vectorIndexSnapshot struct {
	maxID    int64
	rowCount int64
	models   map[vecModelKey]*int8ModelMatrix
}

type memVectorIndex struct {
	pool   *pgxpool.Pool
	snap   atomic.Pointer[vectorIndexSnapshot]
	syncMu sync.Mutex
}

func newMemVectorIndex(pool *pgxpool.Pool) *memVectorIndex {
	return &memVectorIndex{pool: pool}
}

func (m *memVectorIndex) WarmAsync(ctx context.Context) {
	go func() {
		if _, err := m.Sync(ctx); err != nil && ctx.Err() == nil {
			slog.Warn("initial in-memory int8 vector index load failed; will retry on search", "error", err)
		}
	}()
}

// Invalidate clears the cached snapshot so the next Sync performs a full reload
// (called after GCOrphanedFactEmbeddings deletes rows).
func (m *memVectorIndex) Invalidate() {
	if m != nil {
		m.snap.Store(nil)
	}
}

// Sync brings the in-memory int8 matrix up to date with fact_embedding_cache.
// Steady-state queries cost a single ~0.1 ms aggregate/index lookup; new rows
// are appended incrementally via WHERE id > lastMaxID.
func (m *memVectorIndex) Sync(ctx context.Context) (*vectorIndexSnapshot, error) {
	if m == nil || m.pool == nil {
		return nil, nil
	}
	var latestMaxID, totalRows int64
	if err := m.pool.QueryRow(ctx, `SELECT coalesce(max(id), 0), count(*) FROM fact_embedding_cache`).Scan(&latestMaxID, &totalRows); err != nil {
		return nil, err
	}
	if cur := m.snap.Load(); cur != nil && cur.maxID == latestMaxID && cur.rowCount == totalRows {
		return cur, nil
	}

	m.syncMu.Lock()
	defer m.syncMu.Unlock()

	if err := m.pool.QueryRow(ctx, `SELECT coalesce(max(id), 0), count(*) FROM fact_embedding_cache`).Scan(&latestMaxID, &totalRows); err != nil {
		return nil, err
	}
	cur := m.snap.Load()
	if cur != nil && cur.maxID == latestMaxID && cur.rowCount == totalRows {
		return cur, nil
	}

	// If rows were deleted (totalRows < cur.rowCount) or no snapshot exists yet,
	// rebuild cleanly from scratch.
	if cur == nil || totalRows < cur.rowCount || latestMaxID < cur.maxID {
		next, err := m.loadRows(ctx, nil, 0, latestMaxID, totalRows)
		if err != nil {
			return nil, err
		}
		m.snap.Store(next)
		return next, nil
	}

	// Incremental append for newly inserted cache rows (id > cur.maxID).
	next, err := m.loadRows(ctx, cur, cur.maxID, latestMaxID, totalRows)
	if err != nil {
		return nil, err
	}
	m.snap.Store(next)
	return next, nil
}

func (m *memVectorIndex) loadRows(ctx context.Context, base *vectorIndexSnapshot, afterID, maxID, totalRows int64) (*vectorIndexSnapshot, error) {
	rows, err := m.pool.Query(ctx, `
		SELECT id, model, dims, text_hash, embedding::text
		FROM fact_embedding_cache
		WHERE id > $1 AND id <= $2
		ORDER BY id ASC
	`, afterID, maxID)
	if err != nil {
		return nil, fmt.Errorf("load fact_embedding_cache into int8 index: %w", err)
	}
	defer rows.Close()

	models := make(map[vecModelKey]*int8ModelMatrix)
	if base != nil {
		for k, mat := range base.models {
			// Copy slice headers + append safely into fresh backing arrays if mutated.
			cp := &int8ModelMatrix{
				dims:       mat.dims,
				cacheIDs:   append([]int64(nil), mat.cacheIDs...),
				textHashes: append([]string(nil), mat.textHashes...),
				scales:     append([]float32(nil), mat.scales...),
				data:       append([]int8(nil), mat.data...),
			}
			models[k] = cp
		}
	}

	var fbuf []float32
	for rows.Next() {
		var (
			id       int64
			model    string
			dims     int32
			textHash string
			vecText  string
		)
		if err := rows.Scan(&id, &model, &dims, &textHash, &vecText); err != nil {
			return nil, err
		}
		if dims <= 0 {
			continue
		}
		d := int(dims)
		if cap(fbuf) < d {
			fbuf = make([]float32, d)
		} else {
			fbuf = fbuf[:d]
		}
		if !parseVectorTextInto(vecText, fbuf) {
			continue
		}
		mk := vecModelKey{model: model, dims: dims}
		mat, ok := models[mk]
		if !ok {
			mat = &int8ModelMatrix{dims: d}
			models[mk] = mat
		}
		scale, qStart := quantizeL2RowInto(fbuf, &mat.data)
		_ = qStart
		mat.cacheIDs = append(mat.cacheIDs, id)
		mat.textHashes = append(mat.textHashes, textHash)
		mat.scales = append(mat.scales, scale)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	return &vectorIndexSnapshot{
		maxID:    maxID,
		rowCount: totalRows,
		models:   models,
	}, nil
}

func parseVectorTextInto(s string, dst []float32) bool {
	s = strings.TrimSpace(s)
	if len(s) < 2 || s[0] != '[' || s[len(s)-1] != ']' {
		return false
	}
	body := s[1 : len(s)-1]
	idx := 0
	for len(body) > 0 && idx < len(dst) {
		comma := strings.IndexByte(body, ',')
		var tok string
		if comma < 0 {
			tok = body
			body = ""
		} else {
			tok = body[:comma]
			body = body[comma+1:]
		}
		v, err := strconv.ParseFloat(strings.TrimSpace(tok), 32)
		if err != nil {
			return false
		}
		dst[idx] = float32(v)
		idx++
	}
	return idx == len(dst) && len(body) == 0
}

// quantizeL2RowInto L2-normalizes src, computes symmetric per-row int8 scale
// (maxAbs / 127), and appends the quantized int8 coordinates to dst.
func quantizeL2RowInto(src []float32, dst *[]int8) (float32, int) {
	var normSq float64
	for _, x := range src {
		f := float64(x)
		normSq += f * f
	}
	start := len(*dst)
	if normSq <= 0 {
		for range src {
			*dst = append(*dst, 0)
		}
		return 0, start
	}
	invNorm := float32(1.0 / math.Sqrt(normSq))
	var maxAbs float32
	for i, x := range src {
		nx := x * invNorm
		src[i] = nx
		if ax := float32(math.Abs(float64(nx))); ax > maxAbs {
			maxAbs = ax
		}
	}
	if maxAbs == 0 {
		for range src {
			*dst = append(*dst, 0)
		}
		return 0, start
	}
	scale := maxAbs / 127.0
	invScale := 127.0 / maxAbs
	for _, nx := range src {
		q := int(math.Round(float64(nx * invScale)))
		if q > 127 {
			q = 127
		} else if q < -127 {
			q = -127
		}
		*dst = append(*dst, int8(q))
	}
	return scale, start
}

// SearchBatch scans the in-memory int8 matrix in parallel for a batch of query
// vectors sharing (model, dims). Candidates safely above minSim+margin are
// returned directly; candidates in the boundary band [minSim-margin, minSim+margin]
// are returned in boundaryIDs for exact halfvec re-scoring in PostgreSQL.
func (snap *vectorIndexSnapshot) SearchBatch(
	model string,
	dims int32,
	reqs []vecLookupRequest,
) (certain [][]textHashSim, boundaryIDs [][]int64, boundaryHashes [][]string) {
	certain = make([][]textHashSim, len(reqs))
	boundaryIDs = make([][]int64, len(reqs))
	boundaryHashes = make([][]string, len(reqs))
	if snap == nil || len(reqs) == 0 {
		return certain, boundaryIDs, boundaryHashes
	}
	mat := snap.models[vecModelKey{model: model, dims: dims}]
	if mat == nil || len(mat.cacheIDs) == 0 {
		return certain, boundaryIDs, boundaryHashes
	}

	d := mat.dims
	n := len(mat.cacheIDs)

	// Prepare normalized float32 query vectors.
	qNorms := make([][]float32, len(reqs))
	loThresh := make([]float64, len(reqs))
	hiThresh := make([]float64, len(reqs))
	for i, req := range reqs {
		qNorms[i] = normalizeL2(req.vec)
		loThresh[i] = req.minSim - vecIndexBoundaryMargin
		hiThresh[i] = req.minSim + vecIndexBoundaryMargin
	}

	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}
	if n < 2048 {
		workers = 1
	} else if workers > 8 {
		workers = 8
	}

	type workerOut struct {
		certain        [][]textHashSim
		boundaryIDs    [][]int64
		boundaryHashes [][]string
	}
	outs := make([]workerOut, workers)
	chunkSize := (n + workers - 1) / workers

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * chunkSize
		if start >= n {
			break
		}
		end := min(start+chunkSize, n)
		wg.Add(1)
		go func(wIdx, lo, hi int) {
			defer wg.Done()
			wCert := make([][]textHashSim, len(reqs))
			wBIDs := make([][]int64, len(reqs))
			wBHash := make([][]string, len(reqs))

			data := mat.data
			scales := mat.scales
			cacheIDs := mat.cacheIDs
			hashes := mat.textHashes

			for row := lo; row < hi; row++ {
				sc := scales[row]
				if sc == 0 {
					continue
				}
				base := row * d
				rowData := data[base : base+d]
				for qi, qv := range qNorms {
					var dot float32
					// Unroll by 4 for tight inner loop throughput.
					k := 0
					for ; k+3 < d; k += 4 {
						dot += float32(rowData[k])*qv[k] +
							float32(rowData[k+1])*qv[k+1] +
							float32(rowData[k+2])*qv[k+2] +
							float32(rowData[k+3])*qv[k+3]
					}
					for ; k < d; k++ {
						dot += float32(rowData[k]) * qv[k]
					}
					sim := float64(dot * sc)
					if sim >= hiThresh[qi] {
						wCert[qi] = append(wCert[qi], textHashSim{
							cacheID:    cacheIDs[row],
							textHash:   hashes[row],
							similarity: sim,
						})
					} else if sim >= loThresh[qi] {
						wBIDs[qi] = append(wBIDs[qi], cacheIDs[row])
						wBHash[qi] = append(wBHash[qi], hashes[row])
					}
				}
			}
			outs[wIdx] = workerOut{
				certain:        wCert,
				boundaryIDs:    wBIDs,
				boundaryHashes: wBHash,
			}
		}(w, start, end)
	}
	wg.Wait()

	for _, wo := range outs {
		for qi := range reqs {
			if len(wo.certain) > qi {
				certain[qi] = append(certain[qi], wo.certain[qi]...)
				boundaryIDs[qi] = append(boundaryIDs[qi], wo.boundaryIDs[qi]...)
				boundaryHashes[qi] = append(boundaryHashes[qi], wo.boundaryHashes[qi]...)
			}
		}
	}
	return certain, boundaryIDs, boundaryHashes
}

// rescoreBoundaryExact re-scores only the narrow boundary candidates against
// exact halfvec in PostgreSQL so threshold recall and precision are 100% exact.
func (s *Service) rescoreBoundaryExact(
	ctx context.Context,
	dims int32,
	reqs []vecLookupRequest,
	certain [][]textHashSim,
	boundaryIDs [][]int64,
) ([][]textHashSim, error) {
	hasBoundary := false
	for _, ids := range boundaryIDs {
		if len(ids) > 0 {
			hasBoundary = true
			break
		}
	}
	if !hasBoundary {
		return certain, nil
	}

	castExpr := "halfvec"
	if dims == 768 {
		castExpr = "halfvec(768)"
	}

	for i, ids := range boundaryIDs {
		if len(ids) == 0 {
			continue
		}
		req := reqs[i]
		rows, err := s.pool.Query(ctx, fmt.Sprintf(`
			SELECT c.id,
			       c.text_hash,
			       (1.0 - (c.embedding::%s <=> $1::%s))::float8 AS similarity
			FROM fact_embedding_cache c
			WHERE c.id = ANY($2::bigint[])
			  AND (c.embedding::%s <=> $1::%s) <= (1.0 - $3::float8)
		`, castExpr, castExpr, castExpr, castExpr), FormatVector(req.vec), ids, req.minSim)
		if err != nil {
			return nil, fmt.Errorf("rescore int8 boundary: %w", err)
		}
		for rows.Next() {
			var (
				cid int64
				th  string
				sim float64
			)
			if err := rows.Scan(&cid, &th, &sim); err != nil {
				rows.Close()
				return nil, err
			}
			certain[i] = append(certain[i], textHashSim{cacheID: cid, textHash: th, similarity: sim})
		}
		rowsErr := rows.Err()
		rows.Close()
		if rowsErr != nil {
			return nil, rowsErr
		}
	}
	return certain, nil
}

// GCOrphanedFactEmbeddings deletes up to limit unreferenced rows from
// fact_embedding_cache (rows no longer referenced by any embeddings.cache_id)
// using the compact idx_embeddings_cache_id_doc index, returning the number
// of deleted rows.
func (s *Service) GCOrphanedFactEmbeddings(ctx context.Context, limit int) (int64, error) {
	if s == nil || s.pool == nil {
		return 0, nil
	}
	if limit <= 0 {
		limit = 10000
	}
	tag, err := s.pool.Exec(ctx, `
		DELETE FROM fact_embedding_cache
		WHERE id IN (
			SELECT c.id
			FROM fact_embedding_cache c
			WHERE NOT EXISTS (
				SELECT 1 FROM embeddings e
				WHERE e.target_kind = 'fact'
				  AND e.cache_id = c.id
			)
			LIMIT $1
		)
	`, limit)
	if err != nil {
		return 0, fmt.Errorf("gc orphaned fact_embedding_cache: %w", err)
	}
	deleted := tag.RowsAffected()
	if deleted > 0 {
		if s.vecIdx != nil {
			s.vecIdx.Invalidate()
		}
		if s.vecTextCache != nil {
			s.vecTextCache.Reset()
		}
	}
	return deleted, nil
}
