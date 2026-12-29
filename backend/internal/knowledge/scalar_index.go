package knowledge

import (
	"context"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/jackc/pgx/v5/pgxpool"
)

const (
	scalarFlagHasNum  uint8 = 1 << 0
	scalarFlagHasText uint8 = 1 << 1
	scalarFlagHasBool uint8 = 1 << 2
	scalarFlagBoolVal uint8 = 1 << 3
	scalarFlagIsNeg   uint8 = 1 << 4
)

// scalarRow is a compact 24-byte pointer-free representation of one active
// non-statement document_facts row (number, string, or bool).
type scalarRow struct {
	docIdx  uint32
	textIdx uint32 // index into snapshot.texts (normalized lower+trimmed)
	numVal  float64
	conf    float32
	unitIdx uint16 // index into snapshot.units (normalized lower+trimmed)
	flags   uint8
	_       uint8
}

type scalarOverlayRow struct {
	docID      string
	source     string
	factKey    string
	isNeg      bool
	hasNum     bool
	numVal     float64
	hasText    bool
	normText   string
	hasBool    bool
	boolVal    bool
	normUnit   string
	confidence float64
}

type scalarIndexSnapshot struct {
	maxFactID    int64
	changelogSeq int64
	docIDs       []string
	docIDToIdx   map[string]uint32
	docSourceIdx []uint16
	sources      []string
	units        []string // index 0 = ""
	texts        []string // index 0 = ""
	byKey        map[string][]scalarRow

	replacedMask []uint64
	overlayDocs  map[string]struct{}
	overlayByKey map[string][]scalarOverlayRow
}

type memScalarIndex struct {
	pool   *pgxpool.Pool
	snap   atomic.Pointer[scalarIndexSnapshot]
	syncMu sync.Mutex
}

func newMemScalarIndex(pool *pgxpool.Pool) *memScalarIndex {
	return &memScalarIndex{pool: pool}
}

func (m *memScalarIndex) WarmAsync(ctx context.Context) {
	go func() {
		if _, err := m.Sync(ctx); err != nil && ctx.Err() == nil {
			slog.Warn("initial in-memory scalar index load failed; will retry on search", "error", err)
		}
	}()
}

// TrySync returns the up-to-date snapshot if the initial background load has
// finished; while the initial load is still running it returns (nil, nil)
// immediately so incoming queries fall back to SQL instead of stalling.
func (m *memScalarIndex) TrySync(ctx context.Context) (*scalarIndexSnapshot, error) {
	if m == nil || m.pool == nil || m.snap.Load() == nil {
		return nil, nil
	}
	return m.Sync(ctx)
}

// Sync brings the in-memory scalar fact snapshot up to date with PostgreSQL.
func (m *memScalarIndex) Sync(ctx context.Context) (*scalarIndexSnapshot, error) {
	if m == nil || m.pool == nil {
		return nil, nil
	}
	maxFactID, changelogSeq, err := m.readWatermarks(ctx)
	if err != nil {
		return nil, err
	}
	if cur := m.snap.Load(); cur != nil && cur.maxFactID == maxFactID && cur.changelogSeq == changelogSeq {
		return cur, nil
	}

	m.syncMu.Lock()
	defer m.syncMu.Unlock()

	maxFactID, changelogSeq, err = m.readWatermarks(ctx)
	if err != nil {
		return nil, err
	}
	cur := m.snap.Load()
	if cur != nil && cur.maxFactID == maxFactID && cur.changelogSeq == changelogSeq {
		return cur, nil
	}

	if cur == nil || len(cur.docIDs) < postingsSmallSnapshotDocCutoff || maxFactID < cur.maxFactID || changelogSeq < cur.changelogSeq {
		next, err := m.buildFullSnapshot(ctx, maxFactID, changelogSeq)
		if err != nil {
			return nil, err
		}
		m.snap.Store(next)
		return next, nil
	}

	changedDocs, err := m.listChangedDocs(ctx, cur.maxFactID, maxFactID, cur.changelogSeq, changelogSeq)
	if err != nil {
		return nil, err
	}
	if len(changedDocs) == 0 {
		next := *cur
		next.maxFactID = maxFactID
		next.changelogSeq = changelogSeq
		m.snap.Store(&next)
		return &next, nil
	}
	if len(cur.overlayDocs)+len(changedDocs) >= postingsOverlayRebuildThreshold {
		next, err := m.buildFullSnapshot(ctx, maxFactID, changelogSeq)
		if err != nil {
			return nil, err
		}
		m.snap.Store(next)
		return next, nil
	}
	next, err := m.applyOverlayDelta(ctx, cur, changedDocs, maxFactID, changelogSeq)
	if err != nil {
		return nil, err
	}
	m.snap.Store(next)
	return next, nil
}

func (m *memScalarIndex) readWatermarks(ctx context.Context) (maxFactID, changelogSeq int64, err error) {
	err = m.pool.QueryRow(ctx, `
		SELECT coalesce((SELECT max(id) FROM document_facts), 0),
		       coalesce((SELECT max(seq) FROM search_postings_changelog), 0)
	`).Scan(&maxFactID, &changelogSeq)
	return maxFactID, changelogSeq, err
}

func (m *memScalarIndex) listChangedDocs(ctx context.Context, prevFactID, maxFactID, prevSeq, maxSeq int64) ([]string, error) {
	rows, err := m.pool.Query(ctx, `
		SELECT DISTINCT document_id FROM (
			SELECT document_id FROM document_facts WHERE id > $1 AND id <= $2
			UNION
			SELECT document_id FROM search_postings_changelog WHERE seq > $3 AND seq <= $4
		) u
	`, prevFactID, maxFactID, prevSeq, maxSeq)
	if err != nil {
		return nil, fmt.Errorf("list scalar index changed docs: %w", err)
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		out = append(out, id)
	}
	return out, rows.Err()
}

func (m *memScalarIndex) buildFullSnapshot(ctx context.Context, maxFactID, changelogSeq int64) (*scalarIndexSnapshot, error) {
	rows, err := m.pool.Query(ctx, `
		SELECT df.document_id, d.source, df.fact_key, df.polarity,
		       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
		FROM document_facts df
		JOIN documents d ON d.id = df.document_id
		WHERE df.valid_to IS NULL
		  AND df.fact_type <> 'statement'
		  AND d.deleted_at IS NULL
	`)
	if err != nil {
		return nil, fmt.Errorf("load scalar index snapshot: %w", err)
	}
	defer rows.Close()

	docIDs := make([]string, 0, 1024)
	docIDToIdx := make(map[string]uint32, 1024)
	docSourceIdx := make([]uint16, 0, 1024)
	sources := make([]string, 0, 8)
	sourceToIdx := make(map[string]uint16, 8)
	units := []string{""}
	unitToIdx := map[string]uint16{"": 0}
	texts := []string{""}
	textToIdx := map[string]uint32{"": 0}
	byKey := make(map[string][]scalarRow, 64)

	for rows.Next() {
		var (
			docID, source, factKey, polarity string
			valText, valUnit                 *string
			valNum                           *float64
			valBool                          *bool
			conf                             float64
		)
		if err := rows.Scan(&docID, &source, &factKey, &polarity, &valText, &valNum, &valBool, &valUnit, &conf); err != nil {
			return nil, err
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

		var r scalarRow
		r.docIdx = docIdx
		r.conf = float32(conf)
		if Polarity(polarity) == PolarityNegative {
			r.flags |= scalarFlagIsNeg
		}
		if valNum != nil {
			r.flags |= scalarFlagHasNum
			r.numVal = *valNum
		}
		if valBool != nil {
			r.flags |= scalarFlagHasBool
			if *valBool {
				r.flags |= scalarFlagBoolVal
			}
		}
		if valText != nil {
			r.flags |= scalarFlagHasText
			norm := strings.ToLower(strings.TrimSpace(*valText))
			tIdx, ok := textToIdx[norm]
			if !ok {
				tIdx = uint32(len(texts))
				texts = append(texts, norm)
				textToIdx[norm] = tIdx
			}
			r.textIdx = tIdx
		}
		if valUnit != nil {
			uNorm := strings.ToLower(strings.TrimSpace(*valUnit))
			uIdx, ok := unitToIdx[uNorm]
			if !ok {
				uIdx = uint16(len(units))
				units = append(units, uNorm)
				unitToIdx[uNorm] = uIdx
			}
			r.unitIdx = uIdx
		}
		byKey[factKey] = append(byKey[factKey], r)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	return &scalarIndexSnapshot{
		maxFactID:    maxFactID,
		changelogSeq: changelogSeq,
		docIDs:       docIDs,
		docIDToIdx:   docIDToIdx,
		docSourceIdx: docSourceIdx,
		sources:      sources,
		units:        units,
		texts:        texts,
		byKey:        byKey,
	}, nil
}

func (m *memScalarIndex) applyOverlayDelta(ctx context.Context, cur *scalarIndexSnapshot, changedDocs []string, maxFactID, changelogSeq int64) (*scalarIndexSnapshot, error) {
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

	overlayByKey := make(map[string][]scalarOverlayRow, len(cur.overlayByKey)+4)
	for fk, list := range cur.overlayByKey {
		var kept []scalarOverlayRow
		for _, row := range list {
			if _, dirty := changedSet[row.docID]; dirty {
				continue
			}
			kept = append(kept, row)
		}
		if len(kept) > 0 {
			overlayByKey[fk] = kept
		}
	}

	rows, err := m.pool.Query(ctx, `
		SELECT df.document_id, d.source, df.fact_key, df.polarity,
		       df.value_text, df.value_num, df.value_bool, df.value_unit, df.confidence
		FROM document_facts df
		JOIN documents d ON d.id = df.document_id
		WHERE df.document_id = ANY($1::text[])
		  AND df.valid_to IS NULL
		  AND df.fact_type <> 'statement'
		  AND d.deleted_at IS NULL
	`, changedDocs)
	if err != nil {
		return nil, fmt.Errorf("load scalar delta: %w", err)
	}
	defer rows.Close()

	for rows.Next() {
		var (
			docID, source, factKey, polarity string
			valText, valUnit                 *string
			valNum                           *float64
			valBool                          *bool
			conf                             float64
		)
		if err := rows.Scan(&docID, &source, &factKey, &polarity, &valText, &valNum, &valBool, &valUnit, &conf); err != nil {
			return nil, err
		}
		orow := scalarOverlayRow{
			docID:      docID,
			source:     source,
			factKey:    factKey,
			isNeg:      Polarity(polarity) == PolarityNegative,
			confidence: conf,
		}
		if valNum != nil {
			orow.hasNum = true
			orow.numVal = *valNum
		}
		if valBool != nil {
			orow.hasBool = true
			orow.boolVal = *valBool
		}
		if valText != nil {
			orow.hasText = true
			orow.normText = strings.ToLower(strings.TrimSpace(*valText))
		}
		if valUnit != nil {
			orow.normUnit = strings.ToLower(strings.TrimSpace(*valUnit))
		}
		overlayByKey[factKey] = append(overlayByKey[factKey], orow)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	next := *cur
	next.maxFactID = maxFactID
	next.changelogSeq = changelogSeq
	next.replacedMask = replacedMask
	next.overlayDocs = overlayDocs
	next.overlayByKey = overlayByKey
	return &next, nil
}

// EvalFactPredicateIDsOnly evaluates a typed FactKey predicate (including
// FallbackFactKeys and UnitConversions) directly in memory in <1-2 ms.
func (snap *scalarIndexSnapshot) EvalFactPredicateIDsOnly(c *Condition, scope searchScope) evalSet {
	op := strings.ToLower(strings.TrimSpace(c.Op))
	if op == "" {
		op = "eq"
	}
	unit := strings.ToLower(strings.TrimSpace(c.Unit))
	convFactors := resolveUnitConversions(scope.unitConversions, unit)
	fallbackKeys := normalizeSelectorList(c.FallbackFactKeys)
	hasFallbacks := len(fallbackKeys) > 0
	useUnitAwareEval := unit != "" && len(convFactors) > 0
	useGroupedEval := useUnitAwareEval || hasFallbacks

	allKeys := []string{c.FactKey}
	if hasFallbacks {
		for _, k := range fallbackKeys {
			if k != c.FactKey {
				allKeys = append(allKeys, k)
			}
		}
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
		if len(snap.overlayByKey) > 0 {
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

	hasReplaced := len(snap.replacedMask) > 0

	applyEval := func(res map[string]evalOutcome, docID string, isNeg bool, conf float64, valText *string, valNum *float64, valBool *bool) {
		satisfied := matchFactValue(op, c.Value, valText, valNum, valBool)
		var state MatchState
		if satisfied {
			if isNeg {
				state = MatchNotMatched
			} else {
				state = MatchMatched
			}
		} else {
			if isNeg {
				return
			}
			state = MatchNotMatched
		}
		prev, exists := res[docID]
		if !exists {
			if state == MatchMatched {
				res[docID] = evalOutcome{state: MatchMatched, score: conf, positiveMatches: 1}
			} else {
				res[docID] = evalOutcome{state: MatchNotMatched}
			}
			return
		}
		if state == MatchMatched {
			prev.state = MatchMatched
			prev.positiveMatches = 1
			if conf > prev.score {
				prev.score = conf
			}
			res[docID] = prev
		}
	}

	res := make(map[string]evalOutcome)

	if !useGroupedEval {
		// Fast single-key, single-unit path: zero intermediate grouping map.
		for _, r := range snap.byKey[c.FactKey] {
			docIdx := r.docIdx
			if hasCand && (candMask[docIdx>>6]&(1<<(docIdx&63))) == 0 {
				continue
			}
			if hasReplaced && (snap.replacedMask[docIdx>>6]&(1<<(docIdx&63))) != 0 {
				continue
			}
			if hasSources && !sourceAllowed[snap.docSourceIdx[docIdx]] {
				continue
			}
			if unit != "" && snap.units[r.unitIdx] != unit {
				continue
			}
			var vt *string
			var vn *float64
			var vb *bool
			if (r.flags & scalarFlagHasText) != 0 {
				s := snap.texts[r.textIdx]
				vt = &s
			}
			if (r.flags & scalarFlagHasNum) != 0 {
				n := r.numVal
				vn = &n
			}
			if (r.flags & scalarFlagHasBool) != 0 {
				b := (r.flags & scalarFlagBoolVal) != 0
				vb = &b
			}
			applyEval(res, snap.docIDs[docIdx], (r.flags&scalarFlagIsNeg) != 0, float64(r.conf), vt, vn, vb)
		}
		for _, orow := range snap.overlayByKey[c.FactKey] {
			if hasCand {
				if _, ok := candSet[orow.docID]; !ok {
					continue
				}
			}
			if hasSources {
				if _, ok := sourceSet[orow.source]; !ok {
					continue
				}
			}
			if unit != "" && orow.normUnit != unit {
				continue
			}
			var vt *string
			var vn *float64
			var vb *bool
			if orow.hasText {
				s := orow.normText
				vt = &s
			}
			if orow.hasNum {
				n := orow.numVal
				vn = &n
			}
			if orow.hasBool {
				b := orow.boolVal
				vb = &b
			}
			applyEval(res, orow.docID, orow.isNeg, orow.confidence, vt, vn, vb)
		}
		return evalSet{docs: res, defaultState: MatchUnknown}
	}

	// Grouped path for UnitConversions and/or FallbackFactKeys.
	type groupedRow struct {
		factKey  string
		isNeg    bool
		conf     float64
		hasText  bool
		normText string
		hasNum   bool
		numVal   float64
		hasBool  bool
		boolVal  bool
		normUnit string
	}
	byDoc := make(map[string][]groupedRow)
	for _, fk := range allKeys {
		for _, r := range snap.byKey[fk] {
			docIdx := r.docIdx
			if hasCand && (candMask[docIdx>>6]&(1<<(docIdx&63))) == 0 {
				continue
			}
			if hasReplaced && (snap.replacedMask[docIdx>>6]&(1<<(docIdx&63))) != 0 {
				continue
			}
			if hasSources && !sourceAllowed[snap.docSourceIdx[docIdx]] {
				continue
			}
			u := snap.units[r.unitIdx]
			if useUnitAwareEval {
				if u != unit {
					if _, ok := convFactors[u]; !ok {
						continue
					}
				}
			} else if unit != "" && u != unit {
				continue
			}
			docID := snap.docIDs[docIdx]
			byDoc[docID] = append(byDoc[docID], groupedRow{
				factKey:  fk,
				isNeg:    (r.flags & scalarFlagIsNeg) != 0,
				conf:     float64(r.conf),
				hasText:  (r.flags & scalarFlagHasText) != 0,
				normText: snap.texts[r.textIdx],
				hasNum:   (r.flags & scalarFlagHasNum) != 0,
				numVal:   r.numVal,
				hasBool:  (r.flags & scalarFlagHasBool) != 0,
				boolVal:  (r.flags & scalarFlagBoolVal) != 0,
				normUnit: u,
			})
		}
		for _, orow := range snap.overlayByKey[fk] {
			if hasCand {
				if _, ok := candSet[orow.docID]; !ok {
					continue
				}
			}
			if hasSources {
				if _, ok := sourceSet[orow.source]; !ok {
					continue
				}
			}
			if useUnitAwareEval {
				if orow.normUnit != unit {
					if _, ok := convFactors[orow.normUnit]; !ok {
						continue
					}
				}
			} else if unit != "" && orow.normUnit != unit {
				continue
			}
			byDoc[orow.docID] = append(byDoc[orow.docID], groupedRow{
				factKey:  fk,
				isNeg:    orow.isNeg,
				conf:     orow.confidence,
				hasText:  orow.hasText,
				normText: orow.normText,
				hasNum:   orow.hasNum,
				numVal:   orow.numVal,
				hasBool:  orow.hasBool,
				boolVal:  orow.boolVal,
				normUnit: orow.normUnit,
			})
		}
	}

	evalGrouped := func(docID string, r groupedRow, effectiveNum *float64) {
		var vt *string
		var vb *bool
		if r.hasText {
			s := r.normText
			vt = &s
		}
		if r.hasBool {
			b := r.boolVal
			vb = &b
		}
		applyEval(res, docID, r.isNeg, r.conf, vt, effectiveNum, vb)
	}

	for docID, docRows := range byDoc {
		hasCanonical := false
		if hasFallbacks {
			for _, r := range docRows {
				if r.factKey == c.FactKey {
					hasCanonical = true
					break
				}
			}
		}
		if !useUnitAwareEval {
			for _, r := range docRows {
				if hasCanonical && r.factKey != c.FactKey {
					continue
				}
				var vn *float64
				if r.hasNum {
					n := r.numVal
					vn = &n
				}
				evalGrouped(docID, r, vn)
			}
			continue
		}
		var nativeRows, convertedRows []groupedRow
		for _, r := range docRows {
			if hasCanonical && r.factKey != c.FactKey {
				continue
			}
			if r.normUnit == unit {
				nativeRows = append(nativeRows, r)
			} else if _, ok := convFactors[r.normUnit]; ok {
				convertedRows = append(convertedRows, r)
			}
		}
		if len(nativeRows) > 0 {
			for _, r := range nativeRows {
				var vn *float64
				if r.hasNum {
					n := r.numVal
					vn = &n
				}
				evalGrouped(docID, r, vn)
			}
			continue
		}
		for _, r := range convertedRows {
			if !r.hasNum {
				continue
			}
			converted := r.numVal * convFactors[r.normUnit]
			evalGrouped(docID, r, &converted)
		}
	}
	return evalSet{docs: res, defaultState: MatchUnknown}
}
