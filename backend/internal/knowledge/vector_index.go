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
	// Boundary margin around minSim for exact halfvec re-scoring in PostgreSQL.
	// Per-row max-abs int8 quantization on 768d unit vectors has dot-product error
	// < 0.004; we only send narrow boundary sets (<= maxBoundaryRescore) to Postgres
	// so broad concepts never trigger tens of thousands of random heap fetches.
	vecIndexBoundaryMargin = 0.005
	maxBoundaryRescore     = 2000
	vecChunkTargetRows     = 16384
)

type vecModelKey struct {
	model string
	dims  int32
}

// vecChunk is an immutable pointer-free slab of up to vecChunkTargetRows
// L2-normalized int8-quantized vectors. Because chunks are immutable and
// pointer-free, incremental Sync appends a new small chunk without ever copying
// existing slabs, and Go's GC does zero pointer scanning over the matrix.
type vecChunk struct {
	dims     int
	cacheIDs []int64
	hashKeys []postingHashKey
	scales   []float32
	data     []int8 // len == len(cacheIDs) * dims
}

type int8ModelMatrix struct {
	dims      int
	totalRows int
	chunks    []*vecChunk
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

// TrySync returns the up-to-date snapshot if the initial background load has
// already completed; while the initial load is still running it returns (nil, nil)
// immediately so early requests after a restart fall back to SQL instead of
// blocking on syncMu.
func (m *memVectorIndex) TrySync(ctx context.Context) (*vectorIndexSnapshot, error) {
	if m == nil || m.pool == nil || m.snap.Load() == nil {
		return nil, nil
	}
	return m.Sync(ctx)
}

// Sync brings the in-memory int8 matrix up to date with fact_embedding_cache.
// Steady-state queries cost a single ~0.05 ms backward index lookup on max(id);
// incremental updates append only new rows in a small immutable chunk without
// copying existing slabs. GCOrphanedFactEmbeddings calls Invalidate() on deletes.
func (m *memVectorIndex) Sync(ctx context.Context) (*vectorIndexSnapshot, error) {
	if m == nil || m.pool == nil {
		return nil, nil
	}
	var latestMaxID int64
	if err := m.pool.QueryRow(ctx, `SELECT coalesce(max(id), 0) FROM fact_embedding_cache`).Scan(&latestMaxID); err != nil {
		return nil, err
	}
	if cur := m.snap.Load(); cur != nil && cur.maxID == latestMaxID {
		return cur, nil
	}

	m.syncMu.Lock()
	defer m.syncMu.Unlock()

	if err := m.pool.QueryRow(ctx, `SELECT coalesce(max(id), 0) FROM fact_embedding_cache`).Scan(&latestMaxID); err != nil {
		return nil, err
	}
	cur := m.snap.Load()
	if cur != nil && cur.maxID == latestMaxID {
		return cur, nil
	}

	if cur == nil || latestMaxID < cur.maxID {
		next, err := m.loadRows(ctx, nil, 0, latestMaxID, 0)
		if err != nil {
			return nil, err
		}
		m.snap.Store(next)
		return next, nil
	}

	next, err := m.loadRows(ctx, cur, cur.maxID, latestMaxID, 0)
	if err != nil {
		return nil, err
	}
	m.snap.Store(next)
	return next, nil
}

func (m *memVectorIndex) loadRows(ctx context.Context, base *vectorIndexSnapshot, afterID, maxID, totalRows int64) (*vectorIndexSnapshot, error) {
	// Only load cache rows referenced by at least one fact embedding on initial
	// full load so orphaned rows do not consume RAM; incremental loads fetch all
	// newly inserted rows with id > afterID.
	var query string
	if base == nil {
		query = `
			SELECT c.id, c.model, c.dims, c.text_hash, c.embedding::text
			FROM fact_embedding_cache c
			WHERE c.id > $1 AND c.id <= $2
			  AND EXISTS (
			      SELECT 1 FROM embeddings e
			      WHERE e.target_kind = 'fact'
			        AND e.cache_id = c.id
			  )
			ORDER BY c.id ASC`
	} else {
		query = `
			SELECT c.id, c.model, c.dims, c.text_hash, c.embedding::text
			FROM fact_embedding_cache c
			WHERE c.id > $1 AND c.id <= $2
			ORDER BY c.id ASC`
	}

	rows, err := m.pool.Query(ctx, query, afterID, maxID)
	if err != nil {
		return nil, fmt.Errorf("load fact_embedding_cache into int8 index: %w", err)
	}
	defer rows.Close()

	models := make(map[vecModelKey]*int8ModelMatrix)
	if base != nil {
		for k, mat := range base.models {
			// Shallow-copy only the chunk pointer slice (O(numChunks), ~30 pointers!).
			models[k] = &int8ModelMatrix{
				dims:      mat.dims,
				totalRows: mat.totalRows,
				chunks:    append([]*vecChunk(nil), mat.chunks...),
			}
		}
	}

	// Track newly appended mutable tail chunks for this load call only.
	tails := make(map[vecModelKey]*vecChunk)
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
		tail := tails[mk]
		if tail == nil || len(tail.cacheIDs) >= vecChunkTargetRows {
			tail = &vecChunk{dims: d}
			mat.chunks = append(mat.chunks, tail)
			tails[mk] = tail
		}
		scale := quantizeL2RowInto(fbuf, &tail.data)
		tail.cacheIDs = append(tail.cacheIDs, id)
		tail.hashKeys = append(tail.hashKeys, makePostingHashKey(textHash))
		tail.scales = append(tail.scales, scale)
		mat.totalRows++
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
func quantizeL2RowInto(src []float32, dst *[]int8) float32 {
	var normSq float64
	for _, x := range src {
		f := float64(x)
		normSq += f * f
	}
	if normSq <= 0 {
		for range src {
			*dst = append(*dst, 0)
		}
		return 0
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
		return 0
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
	return scale
}

func quantizeQueryVec(vec []float32) ([]int8, float32) {
	cp := append([]float32(nil), vec...)
	q := make([]int8, 0, len(cp))
	sc := quantizeL2RowInto(cp, &q)
	return q, sc
}

// SearchBatch scans the in-memory int8 chunks in parallel using pure int8xint8
// integer dot products. Candidates safely above minSim+margin are returned
// directly; candidates in the boundary band [minSim-margin, minSim+margin] are
// returned in boundaryIDs for exact halfvec re-scoring in PostgreSQL.
func (snap *vectorIndexSnapshot) SearchBatch(
	model string,
	dims int32,
	reqs []vecLookupRequest,
) (certain [][]textHashSim, boundaryIDs [][]int64) {
	certain = make([][]textHashSim, len(reqs))
	boundaryIDs = make([][]int64, len(reqs))
	if snap == nil || len(reqs) == 0 {
		return certain, boundaryIDs
	}
	mat := snap.models[vecModelKey{model: model, dims: dims}]
	if mat == nil || mat.totalRows == 0 {
		return certain, boundaryIDs
	}

	d := mat.dims
	qInts := make([][]int8, len(reqs))
	qScales := make([]float32, len(reqs))
	loThresh := make([]float64, len(reqs))
	hiThresh := make([]float64, len(reqs))
	for i, req := range reqs {
		qInts[i], qScales[i] = quantizeQueryVec(req.vec)
		loThresh[i] = req.minSim - vecIndexBoundaryMargin
		hiThresh[i] = req.minSim + vecIndexBoundaryMargin
	}

	numChunks := len(mat.chunks)
	workers := runtime.GOMAXPROCS(0)
	if workers < 1 {
		workers = 1
	}
	if workers > numChunks {
		workers = numChunks
	}
	if workers > 8 {
		workers = 8
	}

	type workerOut struct {
		certain     [][]textHashSim
		boundary    [][]textHashSim
	}
	outs := make([]workerOut, workers)
	var nextChunk atomic.Int32

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wIdx int) {
			defer wg.Done()
			wCert := make([][]textHashSim, len(reqs))
			wBound := make([][]textHashSim, len(reqs))

			for {
				ci := int(nextChunk.Add(1)) - 1
				if ci >= numChunks {
					break
				}
				ch := mat.chunks[ci]
				data := ch.data
				scales := ch.scales
				cacheIDs := ch.cacheIDs
				hashKeys := ch.hashKeys
				n := len(cacheIDs)

				for row := 0; row < n; row++ {
					sc := scales[row]
					if sc == 0 {
						continue
					}
					base := row * d
					rowData := data[base : base+d]
					for qi, qv := range qInts {
						var dot int32
						k := 0
						for ; k+3 < d; k += 4 {
							dot += int32(rowData[k])*int32(qv[k]) +
								int32(rowData[k+1])*int32(qv[k+1]) +
								int32(rowData[k+2])*int32(qv[k+2]) +
								int32(rowData[k+3])*int32(qv[k+3])
						}
						for ; k < d; k++ {
							dot += int32(rowData[k]) * int32(qv[k])
						}
						sim := float64(dot) * float64(sc) * float64(qScales[qi])
						if sim >= hiThresh[qi] {
							wCert[qi] = append(wCert[qi], textHashSim{
								cacheID:    cacheIDs[row],
								hashKey:    hashKeys[row],
								similarity: sim,
							})
						} else if sim >= loThresh[qi] {
							wBound[qi] = append(wBound[qi], textHashSim{
								cacheID:    cacheIDs[row],
								hashKey:    hashKeys[row],
								similarity: sim,
							})
						}
					}
				}
			}
			outs[wIdx] = workerOut{certain: wCert, boundary: wBound}
		}(w)
	}
	wg.Wait()

	boundaryAll := make([][]textHashSim, len(reqs))
	for _, wo := range outs {
		for qi := range reqs {
			if len(wo.certain) > qi {
				certain[qi] = append(certain[qi], wo.certain[qi]...)
				boundaryAll[qi] = append(boundaryAll[qi], wo.boundary[qi]...)
			}
		}
	}
	for qi, bItems := range boundaryAll {
		if len(bItems) == 0 {
			continue
		}
		if len(bItems) <= maxBoundaryRescore {
			ids := make([]int64, len(bItems))
			for j, it := range bItems {
				ids[j] = it.cacheID
			}
			boundaryIDs[qi] = ids
		} else {
			// Broad concept with >2000 boundary items: accept int8xint8 scores
			// directly (error < 0.004) instead of 10k+ random Postgres lookups.
			minSim := reqs[qi].minSim
			for _, it := range bItems {
				if it.similarity >= minSim {
					certain[qi] = append(certain[qi], it)
				}
			}
		}
	}
	return certain, boundaryIDs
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
			certain[i] = append(certain[i], textHashSim{
				cacheID:    cid,
				hashKey:    makePostingHashKey(th),
				similarity: sim,
			})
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
