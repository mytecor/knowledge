package searchcore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"knowledge/backend/internal/knowledge"
)

// CursorStore persists the monotonic upstream event sequence for a Projector.
type CursorStore interface {
	GetCursor(ctx context.Context) (int64, error)
	SetCursor(ctx context.Context, seq int64) error
}

// PostgresCursorStore stores a Projector cursor in a lightweight table in the replica DB.
type PostgresCursorStore struct {
	pool         *pgxpool.Pool
	consumerName string
}

// NewPostgresCursorStore creates a Postgres-backed CursorStore for consumerName.
func NewPostgresCursorStore(pool *pgxpool.Pool, consumerName string) *PostgresCursorStore {
	if strings.TrimSpace(consumerName) == "" {
		consumerName = "default"
	}
	return &PostgresCursorStore{pool: pool, consumerName: strings.TrimSpace(consumerName)}
}

func (s *PostgresCursorStore) ensureTable(ctx context.Context) error {
	_, err := s.pool.Exec(ctx, `
		CREATE TABLE IF NOT EXISTS searchcore_sync_state (
			consumer_name TEXT PRIMARY KEY,
			last_event_seq BIGINT NOT NULL DEFAULT 0,
			updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
		)
	`)
	return err
}

func (s *PostgresCursorStore) GetCursor(ctx context.Context) (int64, error) {
	if err := s.ensureTable(ctx); err != nil {
		return 0, err
	}
	var seq int64
	err := s.pool.QueryRow(ctx, `
		SELECT last_event_seq FROM searchcore_sync_state WHERE consumer_name = $1
	`, s.consumerName).Scan(&seq)
	if err == pgx.ErrNoRows {
		return 0, nil
	}
	return seq, err
}

func (s *PostgresCursorStore) SetCursor(ctx context.Context, seq int64) error {
	if err := s.ensureTable(ctx); err != nil {
		return err
	}
	_, err := s.pool.Exec(ctx, `
		INSERT INTO searchcore_sync_state (consumer_name, last_event_seq, updated_at)
		VALUES ($1, $2, now())
		ON CONFLICT (consumer_name) DO UPDATE
		SET last_event_seq = GREATEST(searchcore_sync_state.last_event_seq, EXCLUDED.last_event_seq),
		    updated_at = now()
	`, s.consumerName, seq)
	return err
}

// ProjectorConfig configures unidirectional pull replication from an upstream
// knowledge HTTP API into a local read-only searchcore PostgreSQL/pgvector DB.
type ProjectorConfig struct {
	UpstreamURL      string
	ReadOnlyAPIKey   string
	HTTPClient       *http.Client
	Sources          []string
	BatchSize        int
	IncludeContents  bool
	CursorStore      CursorStore
	OnDocumentSynced func(ctx context.Context, snap DocumentSnapshot, vectors map[string][]float32) error
}

// SyncStats reports work performed by a single SyncOnce call.
type SyncStats struct {
	Bootstrapped bool
	EventsSeen   int
	DocsSynced   int
	CursorBefore int64
	CursorAfter  int64
}

// Projector pulls active documents, facts, and deduplicated halfvec embeddings
// unidirectionally from an upstream knowledge server into a local replica DB.
type Projector struct {
	pool      *pgxpool.Pool
	cfg       ProjectorConfig
	base      string
	client    *http.Client
	cursor    CursorStore
	sourceSet map[string]struct{}
}

// NewProjector constructs a unidirectional read-only search index Projector.
func NewProjector(pool *pgxpool.Pool, cfg ProjectorConfig) *Projector {
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 45 * time.Second}
	}
	if cfg.BatchSize <= 0 || cfg.BatchSize > 200 {
		cfg.BatchSize = 100
	}
	cursor := cfg.CursorStore
	if cursor == nil {
		cursor = NewPostgresCursorStore(pool, "searchcore-projector")
	}
	var sourceSet map[string]struct{}
	if len(cfg.Sources) > 0 {
		sourceSet = make(map[string]struct{}, len(cfg.Sources))
		for _, s := range cfg.Sources {
			if trimmed := strings.TrimSpace(s); trimmed != "" {
				sourceSet[trimmed] = struct{}{}
			}
		}
	}
	return &Projector{
		pool:      pool,
		cfg:       cfg,
		base:      strings.TrimRight(strings.TrimSpace(cfg.UpstreamURL), "/"),
		client:    client,
		cursor:    cursor,
		sourceSet: sourceSet,
	}
}

// Run continuously polls upstream knowledge until ctx is cancelled, draining full
// event pages immediately before waiting pollInterval for the next poll.
func (p *Projector) Run(ctx context.Context, pollInterval time.Duration, onError func(error)) error {
	if pollInterval <= 0 {
		pollInterval = 2 * time.Second
	}
	for {
		stats, err := p.SyncOnce(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if onError != nil {
				onError(err)
			}
		} else if stats.EventsSeen >= p.cfg.BatchSize {
			// More upstream events may already be queued; drain immediately.
			continue
		}

		timer := time.NewTimer(pollInterval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
	}
}

// SyncOnce executes either an initial MVCC-safe bootstrap (when cursor == 0)
// or one incremental cursor event batch from upstream knowledge.
func (p *Projector) SyncOnce(ctx context.Context) (SyncStats, error) {
	cur, err := p.cursor.GetCursor(ctx)
	if err != nil {
		return SyncStats{}, fmt.Errorf("read projector cursor: %w", err)
	}
	stats := SyncStats{CursorBefore: cur, CursorAfter: cur}

	if cur == 0 {
		if err := p.bootstrap(ctx, &stats); err != nil {
			return stats, err
		}
		return stats, nil
	}

	page, err := p.fetchEvents(ctx, cur, p.cfg.BatchSize)
	if err != nil {
		return stats, err
	}
	stats.EventsSeen = len(page.Events)
	if len(page.Events) == 0 {
		return stats, nil
	}

	seen := make(map[string]struct{}, len(page.Events))
	docIDs := make([]string, 0, len(page.Events))
	maxSeq := cur
	for _, ev := range page.Events {
		if ev.Seq > maxSeq {
			maxSeq = ev.Seq
		}
		if id := strings.TrimSpace(ev.DocumentID); id != "" {
			if _, dup := seen[id]; !dup {
				seen[id] = struct{}{}
				docIDs = append(docIDs, id)
			}
		}
	}

	if len(docIDs) > 0 {
		synced, err := p.syncDocumentIDs(ctx, docIDs)
		if err != nil {
			return stats, err
		}
		stats.DocsSynced = synced
	}
	if err := p.cursor.SetCursor(ctx, maxSeq); err != nil {
		return stats, fmt.Errorf("advance projector cursor: %w", err)
	}
	stats.CursorAfter = maxSeq
	return stats, nil
}

func (p *Projector) bootstrap(ctx context.Context, stats *SyncStats) error {
	stats.Bootstrapped = true
	var watermark int64
	afterID := ""
	for {
		page, err := p.fetchDocumentPage(ctx, afterID, p.cfg.BatchSize)
		if err != nil {
			return err
		}
		if watermark == 0 {
			watermark = page.SnapshotEventSeq
		}
		if len(page.Documents) == 0 {
			break
		}
		ids := make([]string, 0, len(page.Documents))
		for _, d := range page.Documents {
			ids = append(ids, d.DocumentID)
		}
		synced, err := p.syncDocumentIDs(ctx, ids)
		if err != nil {
			return err
		}
		stats.DocsSynced += synced
		if !page.HasMore || page.NextCursor == "" {
			break
		}
		afterID = page.NextCursor
	}
	if watermark > 0 {
		if err := p.cursor.SetCursor(ctx, watermark); err != nil {
			return fmt.Errorf("persist bootstrap cursor: %w", err)
		}
		stats.CursorAfter = watermark
	}
	return nil
}

func (p *Projector) syncDocumentIDs(ctx context.Context, docIDs []string) (int, error) {
	synced := 0
	for start := 0; start < len(docIDs); start += p.cfg.BatchSize {
		end := min(start+p.cfg.BatchSize, len(docIDs))
		chunk := docIDs[start:end]
		batch, err := p.fetchDocumentsBatch(ctx, chunk)
		if err != nil {
			return synced, err
		}
		if len(p.sourceSet) > 0 {
			filtered := make([]DocumentSnapshot, 0, len(batch.Documents))
			for _, snap := range batch.Documents {
				if _, ok := p.sourceSet[snap.Source]; ok {
					filtered = append(filtered, snap)
				}
			}
			batch.Documents = filtered
		}
		if len(batch.Documents) == 0 {
			continue
		}
		if err := p.applyBatch(ctx, batch); err != nil {
			return synced, err
		}
		for _, snap := range batch.Documents {
			synced++
			if p.cfg.OnDocumentSynced != nil {
				if err := p.cfg.OnDocumentSynced(ctx, snap, batch.EmbeddingVectors); err != nil {
					return synced, err
				}
			}
		}
	}
	return synced, nil
}

// ApplyBatch persists a BatchGetDocumentsResult into the local replica PostgreSQL
// database so searchcore.Engine can query it directly with full HNSW and 3VL parity.
func (p *Projector) applyBatch(ctx context.Context, batch *BatchGetDocumentsResult) error {
	tx, err := p.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return fmt.Errorf("begin replica batch tx: %w", err)
	}
	defer tx.Rollback(ctx)

	// 1. Upsert deduplicated fact vectors referenced by batch facts into fact_embedding_cache.
	// Looking up vectors through each FactEmbeddingRef avoids delimiter parsing when model names
	// (e.g. "embeddinggemma:300m") or text_hash values (e.g. "vec:<sha256>") contain colons.
	upsertedCache := make(map[string]struct{}, len(batch.EmbeddingVectors))
	for _, snap := range batch.Documents {
		if snap.DeletedAt != nil {
			continue
		}
		for _, f := range snap.Facts {
			if f.ValidTo != nil {
				continue
			}
			for _, ref := range f.Embeddings {
				if ref.Model == "" || ref.Dims <= 0 || ref.TextHash == "" {
					continue
				}
				key := EmbeddingVectorKey(ref.Model, ref.Dims, ref.TextHash)
				if _, done := upsertedCache[key]; done {
					continue
				}
				vec, ok := batch.EmbeddingVectors[key]
				if !ok || len(vec) != int(ref.Dims) {
					continue
				}
				if _, err := tx.Exec(ctx, `
					INSERT INTO fact_embedding_cache (model, dims, text_hash, embedding)
					VALUES ($1, $2, $3, $4::text::halfvec)
					ON CONFLICT (model, dims, text_hash) DO UPDATE
					SET embedding = EXCLUDED.embedding, created_at = now()
				`, ref.Model, ref.Dims, ref.TextHash, knowledge.FormatVector(vec)); err != nil {
					return fmt.Errorf("upsert replica fact_embedding_cache: %w", err)
				}
				upsertedCache[key] = struct{}{}
			}
		}
	}

	// 2. Upsert each document's active state, active facts, and embedding links.
	for _, snap := range batch.Documents {
		if _, err := tx.Exec(ctx, `
			INSERT INTO documents (id, source, deleted_at, updated_at)
			VALUES ($1, $2, $3, now())
			ON CONFLICT (id) DO UPDATE
			SET source = EXCLUDED.source,
			    deleted_at = EXCLUDED.deleted_at,
			    updated_at = now()
		`, snap.DocumentID, snap.Source, snap.DeletedAt); err != nil {
			return fmt.Errorf("upsert replica document %s: %w", snap.DocumentID, err)
		}

		// Replace active facts for this document (cascades embeddings & evidences).
		if _, err := tx.Exec(ctx, `DELETE FROM document_facts WHERE document_id = $1`, snap.DocumentID); err != nil {
			return fmt.Errorf("clear replica facts for %s: %w", snap.DocumentID, err)
		}

		if snap.DeletedAt != nil {
			continue
		}

		for _, f := range snap.Facts {
			if f.ValidTo != nil {
				continue
			}
			fp := replicaFactFingerprint(f)
			var localFactID int64
			if err := tx.QueryRow(ctx, `
				INSERT INTO document_facts (
					document_id, fact_key, fact_type, polarity, value_fingerprint,
					value_text, value_num, value_bool, value_unit, value_json,
					confidence, valid_from
				)
				VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
				ON CONFLICT (document_id, fact_key, value_fingerprint) WHERE valid_to IS NULL DO UPDATE
				SET confidence = EXCLUDED.confidence
				RETURNING id
			`,
				snap.DocumentID,
				f.FactKey,
				string(f.FactType),
				string(f.Polarity),
				fp,
				f.ValueText,
				f.ValueNum,
				f.ValueBool,
				f.ValueUnit,
				nullableJSONBytes(f.ValueJSON),
				f.Confidence,
				f.ValidFrom,
			).Scan(&localFactID); err != nil {
				return fmt.Errorf("insert replica fact %s/%s: %w", snap.DocumentID, f.FactKey, err)
			}

			for _, ref := range f.Embeddings {
				if ref.Model == "" || ref.Dims <= 0 || ref.TextHash == "" {
					continue
				}
				if _, err := tx.Exec(ctx, `
					INSERT INTO embeddings (target_kind, document_id, document_fact_id, model, dims, text_hash, embedding)
					VALUES ('fact', $1, $2, $3, $4, $5, NULL)
					ON CONFLICT (document_fact_id, model) WHERE document_fact_id IS NOT NULL DO UPDATE
					SET dims = EXCLUDED.dims, text_hash = EXCLUDED.text_hash, embedding = NULL
				`, snap.DocumentID, localFactID, ref.Model, ref.Dims, ref.TextHash); err != nil {
					return fmt.Errorf("insert replica embedding link %s/%d: %w", snap.DocumentID, localFactID, err)
				}
			}
		}
	}

	return tx.Commit(ctx)
}

func (p *Projector) doJSON(ctx context.Context, method, fullURL string, reqBody any, dst any) error {
	var bodyReader io.Reader
	if reqBody != nil {
		raw, err := json.Marshal(reqBody)
		if err != nil {
			return err
		}
		bodyReader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, fullURL, bodyReader)
	if err != nil {
		return err
	}
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if p.cfg.ReadOnlyAPIKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.cfg.ReadOnlyAPIKey)
	}
	resp, err := p.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("upstream %s %s HTTP %d: %s", method, fullURL, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 64<<20)).Decode(dst)
}

func (p *Projector) fetchDocumentPage(ctx context.Context, afterID string, limit int) (*DocumentListResult, error) {
	q := url.Values{}
	q.Set("limit", strconv.Itoa(limit))
	if afterID != "" {
		q.Set("after_id", afterID)
	}
	for _, s := range p.cfg.Sources {
		if trimmed := strings.TrimSpace(s); trimmed != "" {
			q.Add("source", trimmed)
		}
	}
	var out DocumentListResult
	if err := p.doJSON(ctx, http.MethodGet, p.base+"/v1/documents?"+q.Encode(), nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (p *Projector) fetchEvents(ctx context.Context, after int64, limit int) (*EventPage, error) {
	q := url.Values{}
	q.Set("after", strconv.FormatInt(after, 10))
	q.Set("limit", strconv.Itoa(limit))
	var out EventPage
	if err := p.doJSON(ctx, http.MethodGet, p.base+"/v1/events?"+q.Encode(), nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (p *Projector) fetchDocumentsBatch(ctx context.Context, ids []string) (*BatchGetDocumentsResult, error) {
	includeContents := p.cfg.IncludeContents
	includeFacts := true
	includeEvidences := false
	req := BatchGetDocumentsRequest{
		DocumentIDs:       ids,
		IncludeContents:   &includeContents,
		IncludeFacts:      &includeFacts,
		IncludeEvidences:  &includeEvidences,
		IncludeEmbeddings: true,
	}
	var out BatchGetDocumentsResult
	if err := p.doJSON(ctx, http.MethodPost, p.base+"/v1/documents/batch", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func replicaFactFingerprint(f FactView) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%s|%s|", f.FactType, f.Polarity, f.FactKey)
	if f.ValueText != nil {
		h.Write([]byte("t:" + *f.ValueText))
	}
	if f.ValueNum != nil {
		fmt.Fprintf(h, "|n:%.12g", *f.ValueNum)
	}
	if f.ValueBool != nil {
		fmt.Fprintf(h, "|b:%v", *f.ValueBool)
	}
	if f.ValueUnit != nil {
		h.Write([]byte("|u:" + *f.ValueUnit))
	}
	if len(f.ValueJSON) > 0 {
		h.Write([]byte("|j:"))
		h.Write(f.ValueJSON)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func nullableJSONBytes(raw json.RawMessage) any {
	if len(raw) == 0 {
		return nil
	}
	return []byte(raw)
}
