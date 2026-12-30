package knowledge

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/jackc/pgx/v5/pgxpool"
)

const (
	postingsOverlayRebuildThreshold = 500
	postingsSmallSnapshotDocCutoff  = 5000
)

type postingHashKey [2]uint64

func makePostingHashKey(textHash string) postingHashKey {
	if len(textHash) == 64 {
		var buf [16]byte
		if decodeHex16(&buf, textHash[:32]) {
			return postingHashKey{
				binary.LittleEndian.Uint64(buf[0:8]),
				binary.LittleEndian.Uint64(buf[8:16]),
			}
		}
	}
	sum := sha256.Sum256([]byte(textHash))
	return postingHashKey{
		binary.LittleEndian.Uint64(sum[0:8]),
		binary.LittleEndian.Uint64(sum[8:16]),
	}
}

func decodeHex16(dst *[16]byte, s string) bool {
	for i := 0; i < 16; i++ {
		hi, ok1 := fromHexChar(s[i*2])
		lo, ok2 := fromHexChar(s[i*2+1])
		if !ok1 || !ok2 {
			return false
		}
		dst[i] = (hi << 4) | lo
	}
	return true
}

func fromHexChar(c byte) (byte, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	default:
		return 0, false
	}
}

func packPosting(docIdx uint32, factKeyIdx uint16, isNeg bool) uint64 {
	v := uint64(docIdx) | (uint64(factKeyIdx) << 32)
	if isNeg {
		v |= 1 << 48
	}
	return v
}

type postingsModelKey struct {
	model string
	dims  int32
}

type modelPostingsCSR struct {
	hashToSlot map[postingHashKey]uint32
	offsets    []uint32
	postings   []uint64
}

type overlayPosting struct {
	docID      string
	source     string
	factKey    string
	isNegative bool
}

// postingsSnapshot is an immutable in-memory inverted index over active
// search_fact_postings rows. Base data is stored in flat pointer-free CSR
// slices (~45 MB for 2.8M postings) plus a small per-document overlay for
// recent mutations between periodic full rebuilds.
type postingsSnapshot struct {
	seq          int64
	docIDs       []string
	docIDToIdx   map[string]uint32
	docSourceIdx []uint16
	sources      []string
	factKeys     []string
	models       map[postingsModelKey]*modelPostingsCSR

	overlayDocs    map[string]struct{}
	replacedMask   []uint64
	overlayByModel map[postingsModelKey]map[postingHashKey][]overlayPosting
}

type memPostingsIndex struct {
	pool   *pgxpool.Pool
	snap   atomic.Pointer[postingsSnapshot]
	syncMu sync.Mutex
}

func newMemPostingsIndex(pool *pgxpool.Pool) *memPostingsIndex {
	return &memPostingsIndex{pool: pool}
}

const currentPostingsSchemaVersion = "postings_schema_v2"

// EnsurePostingsSchema idempotently creates the search_fact_postings and
// search_postings_changelog tables, maintenance triggers, and runs a one-time
// backfill for active fact embeddings.
func EnsurePostingsSchema(ctx context.Context, pool *pgxpool.Pool) error {
	if pool == nil {
		return nil
	}
	// Fast path: skip trigger/table DDL once the current postings schema version
	// and initial backfill are recorded, so Blue-Green slot startups never take
	// ACCESS EXCLUSIVE locks on embeddings, document_facts, search_fact_postings,
	// or documents while a live slot is serving traffic.
	var stateTableExists bool
	if err := pool.QueryRow(ctx, `
		SELECT EXISTS (
			SELECT 1 FROM information_schema.tables
			WHERE table_schema = current_schema()
			  AND table_name = 'search_schema_state'
		)
	`).Scan(&stateTableExists); err == nil && stateTableExists {
		var appliedCount int
		if err := pool.QueryRow(ctx, `
			SELECT count(*)::int
			FROM search_schema_state
			WHERE key IN ($1, 'fact_postings_backfilled_v1')
		`, currentPostingsSchemaVersion).Scan(&appliedCount); err == nil && appliedCount == 2 {
			return nil
		}
	}

	const ddl = `
		CREATE TABLE IF NOT EXISTS search_schema_state (
			key TEXT PRIMARY KEY,
			applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
		);

		CREATE TABLE IF NOT EXISTS search_fact_postings (
			document_fact_id BIGINT NOT NULL,
			model TEXT NOT NULL,
			dims INT NOT NULL,
			text_hash TEXT NOT NULL,
			document_id TEXT NOT NULL,
			fact_key TEXT NOT NULL,
			is_negative BOOLEAN NOT NULL,
			PRIMARY KEY (document_fact_id, model)
		);

		CREATE INDEX IF NOT EXISTS idx_search_fact_postings_lookup
			ON search_fact_postings (model, dims, text_hash)
			INCLUDE (document_id, fact_key, is_negative);

		CREATE OR REPLACE FUNCTION search_sync_fact_postings_from_emb()
		RETURNS TRIGGER AS $fn$
		BEGIN
			IF TG_OP = 'DELETE' THEN
				DELETE FROM search_fact_postings
				WHERE document_fact_id = OLD.document_fact_id
				  AND model = OLD.model;
				RETURN OLD;
			END IF;

			IF NEW.target_kind <> 'fact' OR NEW.document_fact_id IS NULL OR NEW.text_hash IS NULL OR NEW.document_id IS NULL THEN
				IF TG_OP = 'UPDATE' AND OLD.document_fact_id IS NOT NULL THEN
					DELETE FROM search_fact_postings
					WHERE document_fact_id = OLD.document_fact_id
					  AND model = OLD.model;
				END IF;
				RETURN NEW;
			END IF;

			INSERT INTO search_fact_postings (
				document_fact_id, model, dims, text_hash, document_id, fact_key, is_negative
			)
			SELECT df.id, NEW.model, NEW.dims, NEW.text_hash, df.document_id, df.fact_key, (df.polarity = 'negative')
			FROM document_facts df
			WHERE df.id = NEW.document_fact_id
			  AND df.valid_to IS NULL
			ON CONFLICT (document_fact_id, model) DO UPDATE
			SET dims = EXCLUDED.dims,
			    text_hash = EXCLUDED.text_hash,
			    document_id = EXCLUDED.document_id,
			    fact_key = EXCLUDED.fact_key,
			    is_negative = EXCLUDED.is_negative;

			RETURN NEW;
		END;
		$fn$ LANGUAGE plpgsql;

		CREATE OR REPLACE FUNCTION search_sync_fact_postings_from_fact()
		RETURNS TRIGGER AS $fn$
		BEGIN
			IF TG_OP = 'DELETE' THEN
				DELETE FROM search_fact_postings WHERE document_fact_id = OLD.id;
				INSERT INTO search_postings_changelog (document_id) VALUES (OLD.document_id);
				RETURN OLD;
			END IF;

			IF NEW.valid_to IS NOT NULL THEN
				DELETE FROM search_fact_postings WHERE document_fact_id = NEW.id;
				INSERT INTO search_postings_changelog (document_id) VALUES (NEW.document_id);
				RETURN NEW;
			END IF;

			IF TG_OP = 'UPDATE' AND OLD.valid_to IS NOT NULL AND NEW.valid_to IS NULL THEN
				INSERT INTO search_fact_postings (
					document_fact_id, model, dims, text_hash, document_id, fact_key, is_negative
				)
				SELECT NEW.id, e.model, e.dims, e.text_hash, NEW.document_id, NEW.fact_key, (NEW.polarity = 'negative')
				FROM embeddings e
				WHERE e.document_fact_id = NEW.id
				  AND e.target_kind = 'fact'
				  AND e.text_hash IS NOT NULL
				ON CONFLICT (document_fact_id, model) DO UPDATE
				SET dims = EXCLUDED.dims,
				    text_hash = EXCLUDED.text_hash,
				    document_id = EXCLUDED.document_id,
				    fact_key = EXCLUDED.fact_key,
				    is_negative = EXCLUDED.is_negative;
				INSERT INTO search_postings_changelog (document_id) VALUES (NEW.document_id);
			ELSIF TG_OP = 'UPDATE' AND (
				OLD.fact_key IS DISTINCT FROM NEW.fact_key OR
				OLD.polarity IS DISTINCT FROM NEW.polarity OR
				OLD.document_id IS DISTINCT FROM NEW.document_id OR
				OLD.value_num IS DISTINCT FROM NEW.value_num OR
				OLD.value_text IS DISTINCT FROM NEW.value_text OR
				OLD.value_bool IS DISTINCT FROM NEW.value_bool OR
				OLD.value_unit IS DISTINCT FROM NEW.value_unit
			) THEN
				UPDATE search_fact_postings
				SET document_id = NEW.document_id,
				    fact_key = NEW.fact_key,
				    is_negative = (NEW.polarity = 'negative')
				WHERE document_fact_id = NEW.id;
				INSERT INTO search_postings_changelog (document_id) VALUES (NEW.document_id);
			END IF;

			RETURN NEW;
		END;
		$fn$ LANGUAGE plpgsql;

		DROP TRIGGER IF EXISTS trg_search_fact_postings_emb ON embeddings;
		CREATE TRIGGER trg_search_fact_postings_emb
			AFTER INSERT OR UPDATE OR DELETE ON embeddings
			FOR EACH ROW
			EXECUTE FUNCTION search_sync_fact_postings_from_emb();

		DROP TRIGGER IF EXISTS trg_search_fact_postings_fact ON document_facts;
		CREATE TRIGGER trg_search_fact_postings_fact
			AFTER UPDATE OR DELETE ON document_facts
			FOR EACH ROW
			EXECUTE FUNCTION search_sync_fact_postings_from_fact();

		CREATE TABLE IF NOT EXISTS search_postings_changelog (
			seq BIGSERIAL PRIMARY KEY,
			document_id TEXT NOT NULL,
			created_at TIMESTAMPTZ NOT NULL DEFAULT now()
		);

		CREATE OR REPLACE FUNCTION search_log_postings_ins()
		RETURNS TRIGGER AS $fn$
		BEGIN
			INSERT INTO search_postings_changelog (document_id) VALUES (NEW.document_id);
			RETURN NEW;
		END;
		$fn$ LANGUAGE plpgsql;

		CREATE OR REPLACE FUNCTION search_log_postings_upd()
		RETURNS TRIGGER AS $fn$
		BEGIN
			INSERT INTO search_postings_changelog (document_id) VALUES (NEW.document_id);
			IF OLD.document_id IS DISTINCT FROM NEW.document_id THEN
				INSERT INTO search_postings_changelog (document_id) VALUES (OLD.document_id);
			END IF;
			RETURN NEW;
		END;
		$fn$ LANGUAGE plpgsql;

		CREATE OR REPLACE FUNCTION search_log_postings_del()
		RETURNS TRIGGER AS $fn$
		BEGIN
			INSERT INTO search_postings_changelog (document_id) VALUES (OLD.document_id);
			RETURN OLD;
		END;
		$fn$ LANGUAGE plpgsql;

		DROP TRIGGER IF EXISTS trg_search_postings_changelog_ins ON search_fact_postings;
		CREATE TRIGGER trg_search_postings_changelog_ins
			AFTER INSERT ON search_fact_postings
			FOR EACH ROW
			EXECUTE FUNCTION search_log_postings_ins();

		DROP TRIGGER IF EXISTS trg_search_postings_changelog_upd ON search_fact_postings;
		CREATE TRIGGER trg_search_postings_changelog_upd
			AFTER UPDATE ON search_fact_postings
			FOR EACH ROW
			EXECUTE FUNCTION search_log_postings_upd();

		DROP TRIGGER IF EXISTS trg_search_postings_changelog_del ON search_fact_postings;
		CREATE TRIGGER trg_search_postings_changelog_del
			AFTER DELETE ON search_fact_postings
			FOR EACH ROW
			EXECUTE FUNCTION search_log_postings_del();

		CREATE OR REPLACE FUNCTION search_log_postings_doc_change()
		RETURNS TRIGGER AS $fn$
		BEGIN
			IF TG_OP = 'DELETE' THEN
				INSERT INTO search_postings_changelog (document_id) VALUES (OLD.id);
				RETURN OLD;
			END IF;
			IF OLD.deleted_at IS DISTINCT FROM NEW.deleted_at OR OLD.source IS DISTINCT FROM NEW.source THEN
				INSERT INTO search_postings_changelog (document_id) VALUES (NEW.id);
			END IF;
			RETURN NEW;
		END;
		$fn$ LANGUAGE plpgsql;

		DROP TRIGGER IF EXISTS trg_search_postings_changelog_doc ON documents;
		CREATE TRIGGER trg_search_postings_changelog_doc
			AFTER UPDATE OR DELETE ON documents
			FOR EACH ROW
			EXECUTE FUNCTION search_log_postings_doc_change();

		DO $bf$
		BEGIN
			PERFORM pg_advisory_xact_lock(hashtext('search_fact_postings_backfill_v1'));
			IF NOT EXISTS (SELECT 1 FROM search_schema_state WHERE key = 'fact_postings_backfilled_v1') THEN
				INSERT INTO search_fact_postings (
					document_fact_id, model, dims, text_hash, document_id, fact_key, is_negative
				)
				SELECT df.id, e.model, e.dims, e.text_hash, df.document_id, df.fact_key, (df.polarity = 'negative')
				FROM embeddings e
				JOIN document_facts df ON df.id = e.document_fact_id
				WHERE e.target_kind = 'fact'
				  AND e.text_hash IS NOT NULL
				  AND df.valid_to IS NULL
				ON CONFLICT (document_fact_id, model) DO NOTHING;

				INSERT INTO search_schema_state (key) VALUES ('fact_postings_backfilled_v1')
				ON CONFLICT (key) DO NOTHING;
			END IF;

			INSERT INTO search_schema_state (key) VALUES ('` + currentPostingsSchemaVersion + `')
			ON CONFLICT (key) DO NOTHING;
		END
		$bf$;
	`
	if _, err := pool.Exec(ctx, ddl); err != nil {
		return fmt.Errorf("ensure search postings schema: %w", err)
	}
	return nil
}

// WarmAsync triggers the initial snapshot load in the background.
func (m *memPostingsIndex) WarmAsync(ctx context.Context) {
	go func() {
		if _, err := m.Sync(ctx); err != nil && ctx.Err() == nil {
			slog.Warn("initial in-memory postings index load failed; will retry on search", "error", err)
		}
	}()
}

// Sync brings the in-memory snapshot up to date with search_postings_changelog.
func (m *memPostingsIndex) Sync(ctx context.Context) (*postingsSnapshot, error) {
	if m == nil || m.pool == nil {
		return nil, nil
	}
	var latestSeq int64
	if err := m.pool.QueryRow(ctx, `SELECT coalesce(max(seq), 0) FROM search_postings_changelog`).Scan(&latestSeq); err != nil {
		return nil, err
	}
	if cur := m.snap.Load(); cur != nil && cur.seq == latestSeq {
		return cur, nil
	}

	m.syncMu.Lock()
	defer m.syncMu.Unlock()

	if err := m.pool.QueryRow(ctx, `SELECT coalesce(max(seq), 0) FROM search_postings_changelog`).Scan(&latestSeq); err != nil {
		return nil, err
	}
	cur := m.snap.Load()
	if cur != nil && cur.seq == latestSeq {
		return cur, nil
	}

	if cur == nil || len(cur.docIDs) < postingsSmallSnapshotDocCutoff {
		next, err := m.buildFullSnapshot(ctx, latestSeq)
		if err != nil {
			return nil, err
		}
		m.snap.Store(next)
		m.pruneChangelogBestEffort(ctx, latestSeq)
		return next, nil
	}

	rows, err := m.pool.Query(ctx, `
		SELECT DISTINCT document_id
		FROM search_postings_changelog
		WHERE seq > $1 AND seq <= $2
	`, cur.seq, latestSeq)
	if err != nil {
		return nil, fmt.Errorf("read postings changelog: %w", err)
	}
	var changedDocs []string
	for rows.Next() {
		var docID string
		if err := rows.Scan(&docID); err != nil {
			rows.Close()
			return nil, err
		}
		changedDocs = append(changedDocs, docID)
	}
	rowsErr := rows.Err()
	rows.Close()
	if rowsErr != nil {
		return nil, rowsErr
	}

	if len(changedDocs) == 0 {
		next := *cur
		next.seq = latestSeq
		m.snap.Store(&next)
		return &next, nil
	}

	if len(cur.overlayDocs)+len(changedDocs) >= postingsOverlayRebuildThreshold {
		next, err := m.buildFullSnapshot(ctx, latestSeq)
		if err != nil {
			return nil, err
		}
		m.snap.Store(next)
		m.pruneChangelogBestEffort(ctx, latestSeq)
		return next, nil
	}

	next, err := m.applyOverlayDelta(ctx, cur, changedDocs, latestSeq)
	if err != nil {
		return nil, err
	}
	m.snap.Store(next)
	return next, nil
}

func (m *memPostingsIndex) pruneChangelogBestEffort(ctx context.Context, upToSeq int64) {
	if upToSeq <= 0 {
		return
	}
	_, _ = m.pool.Exec(ctx, `
		DELETE FROM search_postings_changelog
		WHERE seq < $1
		  AND created_at < now() - interval '10 minutes'
	`, upToSeq)
}

func (m *memPostingsIndex) buildFullSnapshot(ctx context.Context, seq int64) (*postingsSnapshot, error) {
	rows, err := m.pool.Query(ctx, `
		SELECT p.model, p.dims, p.document_id, p.text_hash, p.fact_key, p.is_negative, d.source
		FROM search_fact_postings p
		JOIN documents d ON d.id = p.document_id
		WHERE d.deleted_at IS NULL
	`)
	if err != nil {
		return nil, fmt.Errorf("load search_fact_postings snapshot: %w", err)
	}
	defer rows.Close()

	type rawEntry struct {
		modelIdx uint8
		hashSlot uint32
		packed   uint64
	}
	type modelAcc struct {
		key        postingsModelKey
		hashToSlot map[postingHashKey]uint32
		counts     []uint32
	}

	docIDs := make([]string, 0, 1024)
	docIDToIdx := make(map[string]uint32, 1024)
	docSourceIdx := make([]uint16, 0, 1024)
	sources := make([]string, 0, 8)
	sourceToIdx := make(map[string]uint16, 8)
	factKeys := make([]string, 0, 64)
	factKeyToIdx := make(map[string]uint16, 64)

	modelList := make([]*modelAcc, 0, 2)
	modelToIdx := make(map[postingsModelKey]uint8, 2)
	raw := make([]rawEntry, 0, 4096)

	for rows.Next() {
		var (
			model    string
			dims     int32
			docID    string
			textHash string
			factKey  string
			isNeg    bool
			source   string
		)
		if err := rows.Scan(&model, &dims, &docID, &textHash, &factKey, &isNeg, &source); err != nil {
			return nil, fmt.Errorf("scan postings snapshot row: %w", err)
		}

		srcIdx, ok := sourceToIdx[source]
		if !ok {
			srcIdx = uint16(len(sources))
			sources = append(sources, source)
			sourceToIdx[source] = srcIdx
		}

		docIdx, ok := docIDToIdx[docID]
		if !ok {
			docIdx = uint32(len(docIDs))
			docIDs = append(docIDs, docID)
			docIDToIdx[docID] = docIdx
			docSourceIdx = append(docSourceIdx, srcIdx)
		}

		fkIdx, ok := factKeyToIdx[factKey]
		if !ok {
			fkIdx = uint16(len(factKeys))
			factKeys = append(factKeys, factKey)
			factKeyToIdx[factKey] = fkIdx
		}

		mk := postingsModelKey{model: model, dims: dims}
		mIdx, ok := modelToIdx[mk]
		if !ok {
			mIdx = uint8(len(modelList))
			modelToIdx[mk] = mIdx
			modelList = append(modelList, &modelAcc{
				key:        mk,
				hashToSlot: make(map[postingHashKey]uint32, 1024),
				counts:     make([]uint32, 0, 1024),
			})
		}
		ma := modelList[mIdx]
		hk := makePostingHashKey(textHash)
		slot, ok := ma.hashToSlot[hk]
		if !ok {
			slot = uint32(len(ma.counts))
			ma.hashToSlot[hk] = slot
			ma.counts = append(ma.counts, 0)
		}
		ma.counts[slot]++

		raw = append(raw, rawEntry{
			modelIdx: mIdx,
			hashSlot: slot,
			packed:   packPosting(docIdx, fkIdx, isNeg),
		})
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate postings snapshot: %w", err)
	}

	models := make(map[postingsModelKey]*modelPostingsCSR, len(modelList))
	cursors := make([][]uint32, len(modelList))
	for i, ma := range modelList {
		offsets := make([]uint32, len(ma.counts)+1)
		var total uint32
		for s, cnt := range ma.counts {
			offsets[s] = total
			total += cnt
		}
		offsets[len(ma.counts)] = total
		csr := &modelPostingsCSR{
			hashToSlot: ma.hashToSlot,
			offsets:    offsets,
			postings:   make([]uint64, total),
		}
		models[ma.key] = csr
		cur := make([]uint32, len(ma.counts))
		copy(cur, offsets[:len(ma.counts)])
		cursors[i] = cur
		ma.counts = nil
	}

	for _, e := range raw {
		csr := models[modelList[e.modelIdx].key]
		pos := cursors[e.modelIdx][e.hashSlot]
		csr.postings[pos] = e.packed
		cursors[e.modelIdx][e.hashSlot] = pos + 1
	}

	return &postingsSnapshot{
		seq:          seq,
		docIDs:       docIDs,
		docIDToIdx:   docIDToIdx,
		docSourceIdx: docSourceIdx,
		sources:      sources,
		factKeys:     factKeys,
		models:       models,
	}, nil
}

func (m *memPostingsIndex) applyOverlayDelta(ctx context.Context, cur *postingsSnapshot, changedDocs []string, latestSeq int64) (*postingsSnapshot, error) {
	changedSet := make(map[string]struct{}, len(changedDocs))
	for _, id := range changedDocs {
		changedSet[id] = struct{}{}
	}

	overlayDocs := make(map[string]struct{}, len(cur.overlayDocs)+len(changedDocs))
	for id := range cur.overlayDocs {
		overlayDocs[id] = struct{}{}
	}
	for _, id := range changedDocs {
		overlayDocs[id] = struct{}{}
	}

	maskLen := (len(cur.docIDs) + 63) / 64
	var replacedMask []uint64
	if maskLen > 0 {
		replacedMask = make([]uint64, maskLen)
		copy(replacedMask, cur.replacedMask)
		for _, id := range changedDocs {
			if idx, ok := cur.docIDToIdx[id]; ok {
				replacedMask[idx>>6] |= 1 << (idx & 63)
			}
		}
	}

	overlayByModel := make(map[postingsModelKey]map[postingHashKey][]overlayPosting, len(cur.overlayByModel)+1)
	for mk, byHash := range cur.overlayByModel {
		dstByHash := make(map[postingHashKey][]overlayPosting, len(byHash))
		for hk, list := range byHash {
			var kept []overlayPosting
			for _, op := range list {
				if _, dirty := changedSet[op.docID]; dirty {
					continue
				}
				kept = append(kept, op)
			}
			if len(kept) > 0 {
				dstByHash[hk] = kept
			}
		}
		if len(dstByHash) > 0 {
			overlayByModel[mk] = dstByHash
		}
	}

	rows, err := m.pool.Query(ctx, `
		SELECT p.model, p.dims, p.document_id, p.text_hash, p.fact_key, p.is_negative, d.source
		FROM search_fact_postings p
		JOIN documents d ON d.id = p.document_id
		WHERE p.document_id = ANY($1::text[])
		  AND d.deleted_at IS NULL
	`, changedDocs)
	if err != nil {
		return nil, fmt.Errorf("load delta postings: %w", err)
	}
	defer rows.Close()

	for rows.Next() {
		var (
			model    string
			dims     int32
			docID    string
			textHash string
			factKey  string
			isNeg    bool
			source   string
		)
		if err := rows.Scan(&model, &dims, &docID, &textHash, &factKey, &isNeg, &source); err != nil {
			return nil, fmt.Errorf("scan delta postings: %w", err)
		}
		mk := postingsModelKey{model: model, dims: dims}
		byHash, ok := overlayByModel[mk]
		if !ok {
			byHash = make(map[postingHashKey][]overlayPosting)
			overlayByModel[mk] = byHash
		}
		hk := makePostingHashKey(textHash)
		byHash[hk] = append(byHash[hk], overlayPosting{
			docID:      docID,
			source:     source,
			factKey:    factKey,
			isNegative: isNeg,
		})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	next := *cur
	next.seq = latestSeq
	next.overlayDocs = overlayDocs
	next.replacedMask = replacedMask
	next.overlayByModel = overlayByModel
	return &next, nil
}

// EvalGroupIDsOnly evaluates one or more vector predicates sharing (model, dims,
// factKeys, factKeyPrefix) directly against the immutable in-memory CSR snapshot.
func (snap *postingsSnapshot) EvalGroupIDsOnly(
	model string,
	dims int32,
	factKeys []string,
	factKeyPrefix string,
	items []vecEvalBatchItem,
	scope searchScope,
) []evalSet {
	out := make([]evalSet, len(items))
	if snap == nil || len(items) == 0 {
		for i := range out {
			out[i] = evalSet{docs: map[string]evalOutcome{}, defaultState: MatchUnknown}
		}
		return out
	}

	mk := postingsModelKey{model: model, dims: dims}
	csr := snap.models[mk]
	ovModel := snap.overlayByModel[mk]
	if csr == nil && len(ovModel) == 0 {
		for i := range out {
			out[i] = evalSet{docs: map[string]evalOutcome{}, defaultState: MatchUnknown}
		}
		return out
	}

	numDocs := len(snap.docIDs)
	hasCand := len(scope.candidateDocIDs) > 0
	var candMask []uint64
	var candSet map[string]struct{}
	if hasCand {
		if numDocs > 0 {
			candMask = make([]uint64, (numDocs+63)/64)
			for _, id := range scope.candidateDocIDs {
				if idx, ok := snap.docIDToIdx[id]; ok {
					candMask[idx>>6] |= 1 << (idx & 63)
				}
			}
		}
		if len(ovModel) > 0 {
			candSet = make(map[string]struct{}, len(scope.candidateDocIDs))
			for _, id := range scope.candidateDocIDs {
				candSet[id] = struct{}{}
			}
		}
	}

	hasSources := len(scope.sources) > 0
	var sourceAllowed []bool
	var sourceSet map[string]struct{}
	if hasSources {
		sourceSet = make(map[string]struct{}, len(scope.sources))
		for _, src := range scope.sources {
			sourceSet[src] = struct{}{}
		}
		sourceAllowed = make([]bool, len(snap.sources))
		for i, src := range snap.sources {
			_, sourceAllowed[i] = sourceSet[src]
		}
	}

	hasFactKeyFilter := len(factKeys) > 0 || factKeyPrefix != ""
	var factKeySet map[string]struct{}
	if len(factKeys) > 0 {
		factKeySet = make(map[string]struct{}, len(factKeys))
		for _, k := range factKeys {
			factKeySet[k] = struct{}{}
		}
	}
	factKeyMatch := func(fk string) bool {
		if len(factKeySet) > 0 {
			if _, ok := factKeySet[fk]; !ok {
				return false
			}
		}
		if factKeyPrefix != "" && !strings.HasPrefix(fk, factKeyPrefix) {
			return false
		}
		return true
	}

	var factKeyAllowed []bool
	if hasFactKeyFilter {
		factKeyAllowed = make([]bool, len(snap.factKeys))
		for i, fk := range snap.factKeys {
			factKeyAllowed[i] = factKeyMatch(fk)
		}
	}

	replacedMask := snap.replacedMask
	hasReplaced := len(replacedMask) > 0

	const (
		stateNone uint8 = 0
		stateNeg  uint8 = 1
		statePos  uint8 = 2
	)
	states := make([]uint8, numDocs)
	scores := make([]float64, numDocs)
	touched := make([]uint32, 0, 1024)

	for i, item := range items {
		for _, idx := range touched {
			states[idx] = stateNone
			scores[idx] = 0
		}
		touched = touched[:0]

		var ovDocs map[string]evalOutcome
		if len(ovModel) > 0 {
			ovDocs = make(map[string]evalOutcome)
		}

		for _, mt := range item.matched {
			hk := mt.hashKey
			if hk == (postingHashKey{}) {
				hk = makePostingHashKey(mt.textHash)
			}
			if csr != nil {
				if slot, ok := csr.hashToSlot[hk]; ok {
					start := csr.offsets[slot]
					end := csr.offsets[slot+1]
					for _, entry := range csr.postings[start:end] {
						docIdx := uint32(entry)
						if hasCand && (candMask[docIdx>>6]&(1<<(docIdx&63))) == 0 {
							continue
						}
						if hasReplaced && (replacedMask[docIdx>>6]&(1<<(docIdx&63))) != 0 {
							continue
						}
						if hasFactKeyFilter && !factKeyAllowed[uint16(entry>>32)] {
							continue
						}
						if hasSources && !sourceAllowed[snap.docSourceIdx[docIdx]] {
							continue
						}
						isNeg := (entry >> 48) != 0
						prev := states[docIdx]
						if prev == stateNone {
							touched = append(touched, docIdx)
							if isNeg {
								states[docIdx] = stateNeg
							} else {
								states[docIdx] = statePos
								scores[docIdx] = mt.similarity
							}
						} else if !isNeg && (prev != statePos || mt.similarity > scores[docIdx]) {
							states[docIdx] = statePos
							scores[docIdx] = mt.similarity
						}
					}
				}
			}

			if len(ovModel) > 0 {
				for _, op := range ovModel[hk] {
					if hasCand {
						if _, ok := candSet[op.docID]; !ok {
							continue
						}
					}
					if hasSources {
						if _, ok := sourceSet[op.source]; !ok {
							continue
						}
					}
					if hasFactKeyFilter && !factKeyMatch(op.factKey) {
						continue
					}
					st := MatchMatched
					if op.isNegative {
						st = MatchNotMatched
					}
					prev, exists := ovDocs[op.docID]
					if !exists {
						if st == MatchMatched {
							ovDocs[op.docID] = evalOutcome{state: st, score: mt.similarity, positiveMatches: 1}
						} else {
							ovDocs[op.docID] = evalOutcome{state: st}
						}
					} else if st == MatchMatched && (prev.state != MatchMatched || mt.similarity > prev.score) {
						prev.state = MatchMatched
						prev.score = mt.similarity
						prev.positiveMatches = 1
						ovDocs[op.docID] = prev
					}
				}
			}
		}

		resDocs := make(map[string]evalOutcome, len(touched)+len(ovDocs))
		for _, docIdx := range touched {
			if states[docIdx] == statePos {
				resDocs[snap.docIDs[docIdx]] = evalOutcome{
					state:           MatchMatched,
					score:           scores[docIdx],
					positiveMatches: 1,
				}
			} else {
				resDocs[snap.docIDs[docIdx]] = evalOutcome{
					state: MatchNotMatched,
				}
			}
		}
		for docID, ev := range ovDocs {
			resDocs[docID] = ev
		}
		out[i] = evalSet{docs: resDocs, defaultState: MatchUnknown}
	}
	return out
}

const (
	denseUnknown    uint8 = 0
	denseNotMatched uint8 = 1
	denseMatched    uint8 = 2
)

func denseStateToMatchState(st uint8) MatchState {
	switch st {
	case denseMatched:
		return MatchMatched
	case denseNotMatched:
		return MatchNotMatched
	default:
		return MatchUnknown
	}
}

func denseKleeneAnd(a, b uint8) uint8 {
	if a == denseNotMatched || b == denseNotMatched {
		return denseNotMatched
	}
	if a == denseMatched && b == denseMatched {
		return denseMatched
	}
	return denseUnknown
}

func denseKleeneOr(a, b uint8) uint8 {
	if a == denseMatched || b == denseMatched {
		return denseMatched
	}
	if a == denseNotMatched && b == denseNotMatched {
		return denseNotMatched
	}
	return denseUnknown
}

func denseKleeneNot(a uint8) uint8 {
	switch a {
	case denseMatched:
		return denseNotMatched
	case denseNotMatched:
		return denseMatched
	default:
		return denseUnknown
	}
}

func denseExcludeNot(a uint8) uint8 {
	if a == denseMatched {
		return denseNotMatched
	}
	return denseMatched
}

type denseEvalResult struct {
	states       []uint8
	scores       []float64
	posMatches   []uint16
	defaultState uint8
	ov           evalSet
}

func isPureVectorConditionTree(c *Condition) bool {
	if c == nil {
		return false
	}
	switch {
	case len(c.And) > 0:
		for _, ch := range c.And {
			if !isPureVectorConditionTree(ch) {
				return false
			}
		}
		return true
	case len(c.Or) > 0:
		for _, ch := range c.Or {
			if !isPureVectorConditionTree(ch) {
				return false
			}
		}
		return true
	case c.Not != nil:
		return isPureVectorConditionTree(c.Not)
	case c.Vector != nil:
		kind := strings.TrimSpace(c.Vector.TargetKind)
		if kind != "" && kind != "fact" {
			return false
		}
		return strings.TrimSpace(c.Vector.Model) != "" && len(c.Vector.Vector) > 0
	default:
		return false
	}
}

func (snap *postingsSnapshot) evalDenseTree(
	cond *Condition,
	prefetchedVecs map[string][]textHashSim,
	scope searchScope,
) (res denseEvalResult, activeMask []uint64) {
	numDocs := len(snap.docIDs)
	hasCand := len(scope.candidateDocIDs) > 0
	var candSet map[string]struct{}

	hasSources := len(scope.sources) > 0
	var sourceSet map[string]struct{}
	var sourceAllowed []bool
	if hasSources {
		sourceSet = make(map[string]struct{}, len(scope.sources))
		for _, src := range scope.sources {
			sourceSet[src] = struct{}{}
		}
		sourceAllowed = make([]bool, len(snap.sources))
		for i, src := range snap.sources {
			_, sourceAllowed[i] = sourceSet[src]
		}
	}

	hasOverlay := len(snap.overlayDocs) > 0
	if numDocs > 0 {
		maskLen := (numDocs + 63) / 64
		activeMask = make([]uint64, maskLen)
		if hasCand {
			for _, id := range scope.candidateDocIDs {
				if idx, ok := snap.docIDToIdx[id]; ok {
					activeMask[idx>>6] |= 1 << (idx & 63)
				}
			}
		} else {
			for i := range activeMask {
				activeMask[i] = ^uint64(0)
			}
			if rem := numDocs & 63; rem != 0 {
				activeMask[maskLen-1] = (uint64(1) << rem) - 1
			}
		}
		if len(snap.replacedMask) > 0 {
			for i := range activeMask {
				activeMask[i] &^= snap.replacedMask[i]
			}
		}
		if hasSources {
			for idx := 0; idx < numDocs; idx++ {
				if (activeMask[idx>>6]&(1<<(idx&63))) != 0 && !sourceAllowed[snap.docSourceIdx[idx]] {
					activeMask[idx>>6] &^= 1 << (idx & 63)
				}
			}
		}
	}
	if hasCand && hasOverlay {
		candSet = make(map[string]struct{}, len(scope.candidateDocIDs))
		for _, id := range scope.candidateDocIDs {
			candSet[id] = struct{}{}
		}
	}

	var evalNode func(c *Condition) denseEvalResult
	evalNode = func(c *Condition) denseEvalResult {
		switch {
		case c.Vector != nil:
			v := c.Vector
			states := make([]uint8, numDocs)
			scores := make([]float64, numDocs)
			posMatches := make([]uint16, numDocs)
			var ovMap map[string]evalOutcome
			if hasOverlay {
				ovMap = make(map[string]evalOutcome)
			}

			dims := int32(len(v.Vector))
			vk := vecTextCacheKey(v.Model, dims, v.MinSimilarity, v.Vector)
			matched := prefetchedVecs[vk]
			mk := postingsModelKey{model: v.Model, dims: dims}
			csr := snap.models[mk]
			ovModel := snap.overlayByModel[mk]
			if len(matched) == 0 || (csr == nil && len(ovModel) == 0) {
				return denseEvalResult{
					states:       states,
					scores:       scores,
					posMatches:   posMatches,
					defaultState: denseUnknown,
					ov:           evalSet{docs: ovMap, defaultState: MatchUnknown},
				}
			}

			factKeys := normalizeSelectorList(v.FactKeys)
			factKeyPrefix := strings.TrimSpace(v.FactKeyPrefix)
			hasFactKeyFilter := len(factKeys) > 0 || factKeyPrefix != ""
			var factKeySet map[string]struct{}
			if len(factKeys) > 0 {
				factKeySet = make(map[string]struct{}, len(factKeys))
				for _, k := range factKeys {
					factKeySet[k] = struct{}{}
				}
			}
			factKeyMatch := func(fk string) bool {
				if len(factKeySet) > 0 {
					if _, ok := factKeySet[fk]; !ok {
						return false
					}
				}
				if factKeyPrefix != "" && !strings.HasPrefix(fk, factKeyPrefix) {
					return false
				}
				return true
			}
			var factKeyAllowed []bool
			if hasFactKeyFilter {
				factKeyAllowed = make([]bool, len(snap.factKeys))
				for i, fk := range snap.factKeys {
					factKeyAllowed[i] = factKeyMatch(fk)
				}
			}

			for _, mt := range matched {
				hk := mt.hashKey
				if hk == (postingHashKey{}) {
					hk = makePostingHashKey(mt.textHash)
				}
				if csr != nil {
					if slot, ok := csr.hashToSlot[hk]; ok {
						start := csr.offsets[slot]
						end := csr.offsets[slot+1]
						for _, entry := range csr.postings[start:end] {
							docIdx := uint32(entry)
							if (activeMask[docIdx>>6] & (1 << (docIdx & 63))) == 0 {
								continue
							}
							if hasFactKeyFilter && !factKeyAllowed[uint16(entry>>32)] {
								continue
							}
							isNeg := (entry >> 48) != 0
							prev := states[docIdx]
							if prev == denseUnknown {
								if isNeg {
									states[docIdx] = denseNotMatched
								} else {
									states[docIdx] = denseMatched
									scores[docIdx] = mt.similarity
									posMatches[docIdx] = 1
								}
							} else if !isNeg && (prev != denseMatched || mt.similarity > scores[docIdx]) {
								states[docIdx] = denseMatched
								scores[docIdx] = mt.similarity
								posMatches[docIdx] = 1
							}
						}
					}
				}

				if len(ovModel) > 0 {
					for _, op := range ovModel[hk] {
						if hasCand {
							if _, ok := candSet[op.docID]; !ok {
								continue
							}
						}
						if hasSources {
							if _, ok := sourceSet[op.source]; !ok {
								continue
							}
						}
						if hasFactKeyFilter && !factKeyMatch(op.factKey) {
							continue
						}
						st := MatchMatched
						if op.isNegative {
							st = MatchNotMatched
						}
						prev, exists := ovMap[op.docID]
						if !exists {
							if st == MatchMatched {
								ovMap[op.docID] = evalOutcome{state: st, score: mt.similarity, positiveMatches: 1}
							} else {
								ovMap[op.docID] = evalOutcome{state: st}
							}
						} else if st == MatchMatched && (prev.state != MatchMatched || mt.similarity > prev.score) {
							prev.state = MatchMatched
							prev.score = mt.similarity
							prev.positiveMatches = 1
							ovMap[op.docID] = prev
						}
					}
				}
			}

			return denseEvalResult{
				states:       states,
				scores:       scores,
				posMatches:   posMatches,
				defaultState: denseUnknown,
				ov:           evalSet{docs: ovMap, defaultState: MatchUnknown},
			}

		case c.Not != nil:
			ch := evalNode(c.Not)
			negFn := denseKleeneNot
			ovNegFn := kleeneNot
			if scope.notMode == NotModeExclude {
				negFn = denseExcludeNot
				ovNegFn = excludeNot
			}
			for i := 0; i < numDocs; i++ {
				orig := ch.states[i]
				neg := negFn(orig)
				ch.states[i] = neg
				ch.posMatches[i] = 0
				if neg == denseMatched && orig != ch.defaultState {
					ch.scores[i] = 1.0
				} else {
					ch.scores[i] = 0
				}
			}
			ch.defaultState = negFn(ch.defaultState)
			if hasOverlay {
				ovRes := make(map[string]evalOutcome, len(ch.ov.docs))
				for docID, out := range ch.ov.docs {
					neg := ovNegFn(out.state)
					sc := 0.0
					if neg == MatchMatched {
						sc = 1.0
					}
					ovRes[docID] = evalOutcome{state: neg, score: sc}
				}
				ch.ov = evalSet{docs: ovRes, defaultState: ovNegFn(ch.ov.defaultState)}
			}
			return ch

		case len(c.And) > 0:
			if len(c.And) == 1 {
				return evalNode(c.And[0])
			}
			children := make([]denseEvalResult, len(c.And))
			for i, ch := range c.And {
				children[i] = evalNode(ch)
			}
			out := children[0]
			def := denseMatched
			for _, ch := range children {
				def = denseKleeneAnd(def, ch.defaultState)
			}
			out.defaultState = def
			for i := 0; i < numDocs; i++ {
				if (activeMask[i>>6] & (1 << (i & 63))) == 0 {
					out.states[i] = def
					out.scores[i] = 0
					out.posMatches[i] = 0
					continue
				}
				comb := denseMatched
				var scoreSum float64
				var scoreCount int
				var pos uint16
				for _, ch := range children {
					st := ch.states[i]
					comb = denseKleeneAnd(comb, st)
					if st == denseMatched && ch.scores[i] > 0 {
						scoreSum += ch.scores[i]
						scoreCount++
					}
					pos += ch.posMatches[i]
				}
				if comb == denseNotMatched {
					out.states[i] = denseNotMatched
					out.scores[i] = 0
					out.posMatches[i] = 0
					continue
				}
				sc := 0.0
				if comb == denseMatched {
					if scoreCount > 0 {
						sc = scoreSum / float64(scoreCount)
					} else {
						sc = 1.0
					}
				} else if scoreCount > 0 {
					sc = scoreSum / float64(scoreCount)
				}
				out.states[i] = comb
				out.scores[i] = sc
				out.posMatches[i] = pos
			}
			if hasOverlay {
				ovChildren := make([]evalSet, len(children))
				for i, ch := range children {
					ovChildren[i] = ch.ov
				}
				out.ov = combineAndSets(ovChildren, false, true)
			}
			return out

		case len(c.Or) > 0:
			if len(c.Or) == 1 {
				return evalNode(c.Or[0])
			}
			children := make([]denseEvalResult, len(c.Or))
			for i, ch := range c.Or {
				children[i] = evalNode(ch)
			}
			out := children[0]
			def := denseNotMatched
			for _, ch := range children {
				def = denseKleeneOr(def, ch.defaultState)
			}
			out.defaultState = def
			for i := 0; i < numDocs; i++ {
				if (activeMask[i>>6] & (1 << (i & 63))) == 0 {
					out.states[i] = def
					out.scores[i] = 0
					out.posMatches[i] = 0
					continue
				}
				comb := denseNotMatched
				var maxScore float64
				var maxPos uint16
				for _, ch := range children {
					st := ch.states[i]
					sc := ch.scores[i]
					if st == denseMatched && sc == 0 && ch.defaultState == denseMatched {
						sc = 1.0
					}
					comb = denseKleeneOr(comb, st)
					if st == denseMatched && sc > maxScore {
						maxScore = sc
					}
					if st != denseNotMatched {
						if ch.posMatches[i] > maxPos {
							maxPos = ch.posMatches[i]
						}
						if st == denseUnknown && sc > maxScore {
							maxScore = sc
						}
					}
				}
				if comb == denseNotMatched {
					out.states[i] = denseNotMatched
					out.scores[i] = 0
					out.posMatches[i] = 0
					continue
				}
				out.states[i] = comb
				out.scores[i] = maxScore
				out.posMatches[i] = maxPos
			}
			if hasOverlay {
				ovDocsMap := make(map[string]struct{})
				ovDef := MatchNotMatched
				for _, ch := range children {
					ovDef = kleeneOr(ovDef, ch.ov.defaultState)
					for id := range ch.ov.docs {
						ovDocsMap[id] = struct{}{}
					}
				}
				ovRes := make(map[string]evalOutcome, len(ovDocsMap))
				for docID := range ovDocsMap {
					comb := MatchNotMatched
					maxSc := 0.0
					maxPos := 0
					for _, ch := range children {
						o, ok := ch.ov.docs[docID]
						if !ok {
							o = evalOutcome{state: ch.ov.defaultState}
							if ch.ov.defaultState == MatchMatched {
								o.score = 1.0
							}
						}
						comb = kleeneOr(comb, o.state)
						if o.state == MatchMatched && o.score > maxSc {
							maxSc = o.score
						}
						if o.state != MatchNotMatched {
							if o.positiveMatches > maxPos {
								maxPos = o.positiveMatches
							}
							if o.state == MatchUnknown && o.score > maxSc {
								maxSc = o.score
							}
						}
					}
					if comb == MatchNotMatched {
						maxPos = 0
						maxSc = 0
					}
					ovRes[docID] = evalOutcome{state: comb, score: maxSc, positiveMatches: maxPos}
				}
				out.ov = evalSet{docs: ovRes, defaultState: ovDef}
			}
			return out

		default:
			return denseEvalResult{
				states:       make([]uint8, numDocs),
				scores:       make([]float64, numDocs),
				posMatches:   make([]uint16, numDocs),
				defaultState: denseUnknown,
			}
		}
	}

	return evalNode(cond), activeMask
}

// EvalTreeIDsOnly evaluates a pure boolean tree of VectorPredicates directly
// over dense uint32 document-index arrays and returns SearchHits.
func (snap *postingsSnapshot) EvalTreeIDsOnly(
	cond *Condition,
	prefetchedVecs map[string][]textHashSim,
	scope searchScope,
	includePartial bool,
	includeUnknown bool,
) (hits []SearchHit, fullCount, partialCount int, defaultState MatchState, ovDocs map[string]evalOutcome) {
	res, activeMask := snap.evalDenseTree(cond, prefetchedVecs, scope)
	defaultState = denseStateToMatchState(res.defaultState)
	ovDocs = res.ov.docs

	numDocs := len(snap.docIDs)
	hits = make([]SearchHit, 0, 1024)
	for i := 0; i < numDocs; i++ {
		if (activeMask[i>>6] & (1 << (i & 63))) == 0 {
			continue
		}
		st := res.states[i]
		sc := res.scores[i]
		pm := int(res.posMatches[i])
		switch {
		case st == denseMatched:
			fullCount++
			if sc == 0 && res.defaultState == denseMatched {
				sc = 1.0
			}
			hits = append(hits, SearchHit{
				DocumentID:      snap.docIDs[i],
				State:           MatchMatched,
				Score:           sc,
				PositiveMatches: pm,
			})
		case includePartial && st == denseUnknown && pm > 0:
			partialCount++
			hits = append(hits, SearchHit{
				DocumentID:      snap.docIDs[i],
				State:           MatchUnknown,
				Score:           sc,
				Partial:         true,
				PositiveMatches: pm,
			})
		case includeUnknown && st == denseUnknown:
			hits = append(hits, SearchHit{
				DocumentID:      snap.docIDs[i],
				State:           MatchUnknown,
				Score:           sc,
				PositiveMatches: pm,
			})
		}
	}

	for docID, out := range ovDocs {
		switch {
		case out.state == MatchMatched:
			fullCount++
			hits = append(hits, SearchHit{
				DocumentID:      docID,
				State:           MatchMatched,
				Score:           out.score,
				PositiveMatches: out.positiveMatches,
			})
		case includePartial && out.state == MatchUnknown && out.positiveMatches > 0:
			partialCount++
			hits = append(hits, SearchHit{
				DocumentID:      docID,
				State:           MatchUnknown,
				Score:           out.score,
				Partial:         true,
				PositiveMatches: out.positiveMatches,
			})
		case includeUnknown && out.state == MatchUnknown:
			hits = append(hits, SearchHit{
				DocumentID:      docID,
				State:           MatchUnknown,
				Score:           out.score,
				PositiveMatches: out.positiveMatches,
			})
		}
	}

	return hits, fullCount, partialCount, defaultState, ovDocs
}

// EvalTreeToEvalSet evaluates a pure vector boolean subtree over the dense CSR
// index (optionally narrowed by Phase-1 structural candidateDocIDs) and returns
// an evalSet ready for combination with structural branches in hybrid queries.
func (snap *postingsSnapshot) EvalTreeToEvalSet(
	cond *Condition,
	prefetchedVecs map[string][]textHashSim,
	scope searchScope,
) evalSet {
	res, activeMask := snap.evalDenseTree(cond, prefetchedVecs, scope)
	defState := denseStateToMatchState(res.defaultState)
	numDocs := len(snap.docIDs)
	docs := make(map[string]evalOutcome, len(res.ov.docs)+256)

	for i := 0; i < numDocs; i++ {
		if (activeMask[i>>6] & (1 << (i & 63))) == 0 {
			continue
		}
		st := res.states[i]
		pm := int(res.posMatches[i])
		sc := res.scores[i]
		// Skip entries identical to defaultState with no partial score/matches.
		if st == res.defaultState && pm == 0 && sc == 0 {
			continue
		}
		if st == denseMatched && sc == 0 && res.defaultState == denseMatched {
			sc = 1.0
		}
		docs[snap.docIDs[i]] = evalOutcome{
			state:           denseStateToMatchState(st),
			score:           sc,
			positiveMatches: pm,
		}
	}
	for docID, out := range res.ov.docs {
		docs[docID] = out
	}
	return evalSet{docs: docs, defaultState: defState}
}
