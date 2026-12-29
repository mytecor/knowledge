package knowledge

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

const smallCandidateCutoff = 500

// normalizeCondition algebraically simplifies a boolean Condition tree before
// execution while preserving exact Kleene K3 and exclude semantics:
//   - flattens nested AND(A, AND(B, C)) -> AND(A, B, C) and OR(A, OR(B, C)) -> OR(A, B, C)
//   - unwraps single-child AND/OR nodes
//   - eliminates double negation NOT(NOT(A)) -> A in Kleene mode (not in exclude mode,
//     where excludeNot(excludeNot(unknown)) == not_matched != unknown)
//   - deduplicates identical leaf predicates within an AND or OR list
func normalizeCondition(c *Condition, notMode string) *Condition {
	if c == nil {
		return nil
	}
	switch {
	case len(c.And) > 0:
		flat := make([]*Condition, 0, len(c.And))
		for _, ch := range c.And {
			norm := normalizeCondition(ch, notMode)
			if norm == nil {
				continue
			}
			if len(norm.And) > 0 {
				flat = append(flat, norm.And...)
			} else {
				flat = append(flat, norm)
			}
		}
		flat = dedupeConditionLeaves(flat)
		if len(flat) == 0 {
			return c
		}
		if len(flat) == 1 {
			return flat[0]
		}
		return &Condition{And: flat}

	case len(c.Or) > 0:
		flat := make([]*Condition, 0, len(c.Or))
		for _, ch := range c.Or {
			norm := normalizeCondition(ch, notMode)
			if norm == nil {
				continue
			}
			if len(norm.Or) > 0 {
				flat = append(flat, norm.Or...)
			} else {
				flat = append(flat, norm)
			}
		}
		flat = dedupeConditionLeaves(flat)
		if len(flat) == 0 {
			return c
		}
		if len(flat) == 1 {
			return flat[0]
		}
		return &Condition{Or: flat}

	case c.Not != nil:
		inner := normalizeCondition(c.Not, notMode)
		if inner != nil && inner.Not != nil && notMode == NotModeKleene {
			return inner.Not
		}
		return &Condition{Not: inner}

	default:
		return c
	}
}

func dedupeConditionLeaves(children []*Condition) []*Condition {
	if len(children) <= 1 {
		return children
	}
	seen := make(map[string]struct{}, len(children))
	out := make([]*Condition, 0, len(children))
	for _, ch := range children {
		if key, ok := conditionLeafDedupeKey(ch); ok {
			if _, dup := seen[key]; dup {
				continue
			}
			seen[key] = struct{}{}
		}
		out = append(out, ch)
	}
	return out
}

func conditionLeafDedupeKey(c *Condition) (string, bool) {
	if c == nil || len(c.And) > 0 || len(c.Or) > 0 || c.Not != nil {
		return "", false
	}
	if c.ContentHash != "" {
		return "ch:" + c.ContentHash, true
	}
	if c.FactKey != "" {
		op := strings.ToLower(strings.TrimSpace(c.Op))
		if op == "" {
			op = "eq"
		}
		valJSON, err := json.Marshal(c.Value)
		if err != nil {
			return "", false
		}
		return fmt.Sprintf("fk:%s|%v|%s|%s|%s", c.FactKey, c.FallbackFactKeys, op, strings.ToLower(strings.TrimSpace(c.Unit)), string(valJSON)), true
	}
	if c.Vector != nil {
		v := c.Vector
		kind := strings.TrimSpace(v.TargetKind)
		if kind == "" {
			kind = "fact"
		}
		keys := normalizeSelectorList(v.FactKeys)
		slices.Sort(keys)
		h := sha256.New()
		h.Write([]byte(kind))
		h.Write([]byte{0})
		h.Write([]byte(v.Model))
		h.Write([]byte{0})
		h.Write([]byte(strings.TrimSpace(v.FactKeyPrefix)))
		h.Write([]byte{0})
		for _, k := range keys {
			h.Write([]byte(k))
			h.Write([]byte{0})
		}
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(v.MinSimilarity))
		h.Write(buf[:])
		var fbuf [4]byte
		for _, f := range v.Vector {
			binary.LittleEndian.PutUint32(fbuf[:], math.Float32bits(f))
			h.Write(fbuf[:])
		}
		return "vec:" + hex.EncodeToString(h.Sum(nil)), true
	}
	return "", false
}

// resolveUnitConversions returns multiplicative factors (fromUnitLower -> factor)
// that convert a stored fact value into targetUnit. Supports both direct entries
// (conversions[from][target] = rate) and inverse entries (conversions[target][to] = rate).
func resolveUnitConversions(conversions map[string]map[string]float64, targetUnit string) map[string]float64 {
	target := strings.ToLower(strings.TrimSpace(targetUnit))
	if target == "" || len(conversions) == 0 {
		return nil
	}
	factors := make(map[string]float64)
	for fromRaw, targets := range conversions {
		from := strings.ToLower(strings.TrimSpace(fromRaw))
		if from == "" {
			continue
		}
		for toRaw, rate := range targets {
			if rate <= 0 || math.IsNaN(rate) || math.IsInf(rate, 0) {
				continue
			}
			to := strings.ToLower(strings.TrimSpace(toRaw))
			if to == "" || to == from {
				continue
			}
			if to == target {
				factors[from] = rate
			} else if from == target {
				if _, exists := factors[to]; !exists {
					factors[to] = 1.0 / rate
				}
			}
		}
	}
	if len(factors) == 0 {
		return nil
	}
	return factors
}

func formatNumericEvidence(factKey string, val float64, unit *string) string {
	num := strconv.FormatFloat(val, 'f', -1, 64)
	if unit != nil && strings.TrimSpace(*unit) != "" {
		return fmt.Sprintf("%s: %s %s", factKey, num, strings.TrimSpace(*unit))
	}
	return fmt.Sprintf("%s: %s", factKey, num)
}

// canPushdownStructuralAndSQL reports whether a list of positive structural leaves
// can be evaluated as a single PostgreSQL INTERSECT query (only when exactFilterOnly
// and idsOnly are true, so we don't need per-leaf MatchedEvidence or unknown states).
func canPushdownStructuralAndSQL(leaves []*Condition, scope searchScope) bool {
	if !scope.exactFilterOnly || !scope.idsOnly || len(leaves) < 2 {
		return false
	}
	for _, c := range leaves {
		if c == nil || c.FactKey == "" || len(c.FallbackFactKeys) > 0 || c.Value == nil || len(c.And) > 0 || len(c.Or) > 0 || c.Not != nil || c.Vector != nil || c.ContentHash != "" {
			return false
		}
		unit := strings.TrimSpace(c.Unit)
		if unit != "" && len(resolveUnitConversions(scope.unitConversions, unit)) > 0 {
			return false
		}
		op := strings.ToLower(strings.TrimSpace(c.Op))
		if op == "" {
			op = "eq"
		}
		if _, ok := buildSQLValuePushdown(op, c.Value, func(any) string { return "$1" }); !ok {
			return false
		}
	}
	return true
}

// evalStructuralAndSQL executes multiple exact FactKey predicates in a single
// PostgreSQL INTERSECT query so Postgres chooses join/index order and returns
// only surviving document_ids across the network.
func (s *Service) evalStructuralAndSQL(ctx context.Context, leaves []*Condition, scope searchScope) (evalSet, error) {
	var args []any
	addArg := func(v any) string {
		args = append(args, v)
		return fmt.Sprintf("$%d", len(args))
	}

	var sourcesParam, candParam, asOfParam string
	needDocJoin := len(scope.sources) > 0
	if len(scope.sources) > 0 {
		sourcesParam = addArg(scope.sources)
	}
	useCandCTE := len(scope.candidateDocIDs) > smallCandidateCutoff
	if len(scope.candidateDocIDs) > 0 {
		candParam = addArg(scope.candidateDocIDs)
	}
	if scope.asOf != nil {
		asOfParam = addArg(*scope.asOf)
	}

	var prefixSQL string
	if useCandCTE {
		candWhere := "d.deleted_at IS NULL"
		if scope.asOf != nil {
			candWhere = "TRUE"
		}
		if sourcesParam != "" {
			candWhere += " AND d.source = ANY(" + sourcesParam + "::text[])"
		}
		prefixSQL = `WITH cand AS MATERIALIZED (
			SELECT d.id AS document_id
			FROM unnest(` + candParam + `::text[]) AS u(document_id)
			JOIN documents d ON d.id = u.document_id
			WHERE ` + candWhere + `
		) `
	}

	branches := make([]string, 0, len(leaves))
	for _, c := range leaves {
		op := strings.ToLower(strings.TrimSpace(c.Op))
		if op == "" {
			op = "eq"
		}
		pushClause, _ := buildSQLValuePushdown(op, c.Value, addArg)

		clauses := []string{
			"df.fact_key = " + addArg(c.FactKey),
			"df.polarity = 'positive'",
			pushClause,
		}
		if unit := strings.TrimSpace(c.Unit); unit != "" {
			clauses = append(clauses, "LOWER(df.value_unit) = LOWER("+addArg(unit)+")")
		}
		if asOfParam != "" {
			clauses = append(clauses, "df.valid_from <= "+asOfParam, "(df.valid_to IS NULL OR df.valid_to > "+asOfParam+")")
		} else {
			clauses = append(clauses, "df.valid_to IS NULL")
		}
		if !useCandCTE && candParam != "" {
			clauses = append(clauses, "df.document_id = ANY("+candParam+"::text[])")
		}

		fromSQL := "FROM document_facts df"
		if useCandCTE {
			fromSQL += " JOIN cand ON cand.document_id = df.document_id"
		} else if needDocJoin {
			fromSQL += " JOIN documents d ON d.id = df.document_id"
			clauses = append(clauses, "d.source = ANY("+sourcesParam+"::text[])")
			if asOfParam == "" {
				clauses = append(clauses, "d.deleted_at IS NULL")
			}
		}

		branches = append(branches, "SELECT df.document_id "+fromSQL+" WHERE "+strings.Join(clauses, " AND "))
	}

	query := prefixSQL + strings.Join(branches, "\nINTERSECT\n")
	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return evalSet{}, fmt.Errorf("query structural AND: %w", err)
	}
	defer rows.Close()

	res := make(map[string]evalOutcome)
	for rows.Next() {
		var docID string
		if err := rows.Scan(&docID); err != nil {
			return evalSet{}, err
		}
		res[docID] = evalOutcome{
			state:           MatchMatched,
			score:           1.0,
			positiveMatches: len(leaves),
		}
	}
	if err := rows.Err(); err != nil {
		return evalSet{}, err
	}
	return evalSet{docs: res, defaultState: MatchUnknown}, nil
}
