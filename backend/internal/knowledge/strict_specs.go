package knowledge

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"golang.org/x/text/unicode/norm"
)

// NumericUnit describes one comparable set of values. Aliases may change scale
// within this set but cannot relabel a different dimension as this unit.
type NumericUnit struct {
	Unit    string      `json:"unit"`
	Aliases []UnitAlias `json:"aliases,omitempty"`
	Min     *float64    `json:"min,omitempty"`
	Max     *float64    `json:"max,omitempty"`
	Integer bool        `json:"integer,omitempty"`
}

func validateStrictSpecs(cfg ProfileConfig) error {
	if cfg.NormalizedExtractor() != ExtractorLLM || !cfg.RequireVerbatimExcerpt || len(cfg.FactSpecs) == 0 || len(cfg.AllowedScopes) == 0 ||
		(cfg.ResponseFormat != "" && cfg.ResponseFormat != "json_schema") {
		return fmt.Errorf("strict_fact_specs requires an LLM JSON schema, verbatim excerpts, allowed_scopes and fact_specs")
	}
	keys := make(map[string]bool)
	for i, sp := range cfg.FactSpecs {
		if sp.Key == "" || sp.Key != strings.ToLower(strings.TrimSpace(sp.Key)) || keys[sp.Key] ||
			(sp.Scope != "" && !slices.Contains(cfg.AllowedScopes, sp.Scope)) ||
			(sp.FactType != FactTypeNumber && sp.FactType != FactTypeString) ||
			(sp.Min != nil && sp.Max != nil && *sp.Min > *sp.Max) {
			return fmt.Errorf("invalid or duplicate strict fact spec %q", sp.Key)
		}
		keys[sp.Key] = true
		if sp.DateKey != "" {
			if sp.FactType != FactTypeString || len(sp.Enum) == 0 || keys[sp.DateKey] || sp.DateKey != strings.ToLower(strings.TrimSpace(sp.DateKey)) {
				return fmt.Errorf("invalid or duplicate date_key for %q", sp.Key)
			}
			keys[sp.DateKey] = true
		}
		if sp.ExcerptPattern != "" {
			re, err := regexp.Compile(sp.ExcerptPattern)
			if err != nil {
				return fmt.Errorf("invalid excerpt_pattern for %q: %w", sp.Key, err)
			}
			cfg.FactSpecs[i].excerptRE = re
		}
		if sp.Unit != "" || len(sp.UnitAliases) > 0 || (len(sp.Units) > 0 && (sp.FactType != FactTypeNumber || sp.Min != nil || sp.Max != nil || sp.Integer)) {
			return fmt.Errorf("use units with separate bounds for %q", sp.Key)
		}
		units := make(map[string]bool)
		for _, u := range sp.Units {
			if u.Min != nil && u.Max != nil && *u.Min > *u.Max {
				return fmt.Errorf("invalid unit bounds for %q", sp.Key)
			}
			for _, alias := range append(slices.Clone(u.Aliases), UnitAlias{From: u.Unit}) {
				k := strings.ToLower(strings.TrimSpace(alias.From))
				if k == "" || units[k] || alias.Scale < 0 {
					return fmt.Errorf("invalid or ambiguous unit %q for %q", k, sp.Key)
				}
				units[k] = true
			}
		}
	}
	return nil
}

// The compact schema has no duplicate subject, fact type, or JSON copy of
// the value. Derive the type from the one populated value field on import.
func typedFactsJSONSchema(cfg ProfileConfig) map[string]any {
	keys := make([]string, len(cfg.FactSpecs))
	for i, sp := range cfg.FactSpecs {
		keys[i] = sp.Key
	}
	item := map[string]any{
		"type": "object", "additionalProperties": false,
		"required": []string{"fact_key", "scope", "polarity", "excerpt", "confidence"},
		"properties": map[string]any{
			"fact_key":      map[string]any{"type": "string", "enum": keys},
			"scope":         map[string]any{"type": "string", "enum": cfg.AllowedScopes},
			"polarity":      map[string]any{"type": "string", "enum": []string{"positive", "negative"}},
			"excerpt":       map[string]any{"type": "string"},
			"confidence":    map[string]any{"type": "number"},
			"value_num":     map[string]any{"type": []string{"number", "null"}},
			"value_num_max": map[string]any{"type": []string{"number", "null"}},
			"value_unit":    map[string]any{"type": []string{"string", "null"}},
			"value_text":    map[string]any{"type": []string{"string", "null"}},
		},
	}
	return map[string]any{"type": "json_schema", "json_schema": map[string]any{
		"name": "knowledge_facts_extraction", "strict": true,
		"schema": map[string]any{"type": "object", "additionalProperties": false, "required": []string{"facts"},
			"properties": map[string]any{"facts": map[string]any{"type": "array", "items": item}}},
	}}
}

// ParseProfileOutput is shared by online and batch imports. A failed strict
// extraction must not replace working evidence with an empty cached result.
func ParseProfileOutput(cfg ProfileConfig, raw, source string) ([]FactInput, error) {
	ext := cfg.NormalizedExtractor()
	if !cfg.StrictFactSpecs {
		facts, err := ParseExtractorOutput(ext, raw)
		if err != nil {
			return nil, err
		}
		if cfg.RequireVerbatimExcerpt && ext == ExtractorLLM {
			facts = FilterVerbatimExcerptFacts(facts, source)
		}
		return NormalizeAndValidateFacts(facts, cfg), nil
	}
	var env canonicalFactsEnvelope
	if err := json.Unmarshal([]byte(stripMarkdownJSONFence(raw)), &env); err != nil {
		return nil, fmt.Errorf("decode typed facts: %w", err)
	}
	if env.Facts == nil {
		return nil, fmt.Errorf("missing facts array")
	}
	facts := make([]FactInput, 0, len(env.Facts))
	for _, it := range env.Facts {
		if it.Confidence == nil || it.Excerpt == nil {
			continue
		}
		excerpt := exactExcerpt(source, *it.Excerpt)
		if excerpt == "" {
			continue
		}
		facts = append(facts, FactInput{FactKey: it.FactKey, Scope: derefString(it.Scope), Polarity: it.Polarity, ValueText: it.ValueText,
			ValueNum: it.ValueNum, ValueNumMax: it.ValueNumMax, ValueUnit: it.ValueUnit, Confidence: *it.Confidence, Excerpt: excerpt, Extractor: ext})
	}
	facts = NormalizeAndValidateFacts(facts, cfg)
	if len(facts) == 0 && len(env.Facts) > 0 {
		return nil, fmt.Errorf("no valid supported facts among %d candidates", len(env.Facts))
	}
	return facts, nil
}

// Recover the original span when the only discrepancy is whitespace,
// Markdown emphasis or letter styling. Never store the model's rewrite.
// Ambiguous matches, edits inside tokens and non-contiguous quotes fail.
func exactExcerpt(source, quote string) string {
	quote = strings.TrimSpace(quote)
	if quote == "" || strings.Contains(source, quote) {
		return quote
	}
	words := strings.Fields(quote)
	rawTokens := strings.Fields(source)
	if len(words) < 2 || len(words) > len(rawTokens) {
		return ""
	}
	match := -1
	for i, w := range words {
		words[i] = excerptToken(w)
	}
	tokens := make([]string, len(rawTokens))
	for i, tok := range rawTokens {
		tokens[i] = excerptToken(tok)
	}
	for start := 0; start <= len(tokens)-len(words); start++ {
		ok := true
		for i, w := range words {
			if w != tokens[start+i] {
				ok = false
				break
			}
		}
		if ok {
			if match >= 0 {
				return ""
			}
			match = start
		}
	}
	if match < 0 {
		return ""
	}
	offset, begin := 0, 0
	for i, tok := range rawTokens[:match+len(words)] {
		offset += strings.Index(source[offset:], tok)
		if i == match {
			begin = offset
		}
		offset += len(tok)
	}
	return source[begin:offset]
}

// Normalize mathematical letter styles and composed accents only for
// matching. A full compatibility fold would conflate 5² and 52.
func excerptToken(s string) string {
	s = strings.TrimSuffix(strings.TrimPrefix(s, "**"), "**")
	s = strings.Map(func(r rune) rune {
		if r >= 0x1d400 && r <= 0x1d7ff {
			for _, plain := range norm.NFKC.String(string(r)) {
				return plain
			}
		}
		return r
	}, s)
	return norm.NFC.String(s)
}

func normalizeStrictFacts(facts []FactInput, cfg ProfileConfig) []FactInput {
	specs := make(map[string]FactSpec, len(cfg.FactSpecs))
	for _, sp := range cfg.FactSpecs {
		specs[sp.Key] = sp
	}
	out := make([]FactInput, 0, len(facts))
	seen := make(map[string]int)
	type group struct{ key, scope, unit string }
	groupOf := func(f FactInput) group { return group{f.FactKey, f.Scope, derefString(f.ValueUnit)} }
	counts := make(map[group]int)
	for _, f := range facts {
		f.FactKey = strings.ToLower(strings.TrimSpace(f.FactKey))
		sp, ok := specs[f.FactKey]
		if !ok || !(f.Confidence > 0 && f.Confidence <= 1) || (f.Polarity != PolarityPositive && f.Polarity != PolarityNegative) {
			continue
		}
		if sp.ExcerptPattern != "" {
			re := sp.excerptRE
			if re == nil {
				re, _ = regexp.Compile(sp.ExcerptPattern)
			}
			if re == nil || !re.MatchString(f.Excerpt) {
				continue
			}
		}
		f.Scope = strings.ToLower(strings.TrimSpace(f.Scope))
		if sp.Scope != "" {
			f.Scope = sp.Scope
		}
		if !slices.Contains(cfg.AllowedScopes, f.Scope) {
			continue
		}
		hasNumber := f.ValueNum != nil
		hasText := strings.TrimSpace(derefString(f.ValueText)) != ""
		if hasNumber == hasText {
			continue
		}
		f.ValueBool, f.ValueJSON = nil, nil
		if f.ValueNum != nil {
			f, ok = strictNumber(f, sp)
		} else {
			f, ok = strictString(f, sp)
		}
		if !ok || cfg.RequireEnglishValues && (!IsEnglishValue(f.FactKey) || !IsEnglishValue(f.Scope) || !IsEnglishValue(derefString(f.ValueText)) || !IsEnglishValue(derefString(f.ValueUnit))) {
			continue
		}
		id := f.FactKey + ":" + ComputeFactFingerprint(f)
		if i, dup := seen[id]; dup {
			if f.Confidence > out[i].Confidence {
				out[i] = f
			}
			continue
		}
		seen[id] = len(out)
		out = append(out, f)
		if sp.UniquePerUnit {
			counts[groupOf(f)]++
		}
	}
	// Conflicting scalar values often belong to separate offers. A range
	// is already one fact. Independent currencies remain distinguishable.
	return slices.DeleteFunc(out, func(f FactInput) bool { return counts[groupOf(f)] > 1 })
}

func strictNumber(f FactInput, sp FactSpec) (FactInput, bool) {
	if sp.FactType != FactTypeNumber || f.Polarity != PolarityPositive {
		return f, false
	}
	f.FactType = FactTypeNumber
	f.ValueText = nil
	// Count fields have no units. Dimensional fields must explicitly match
	// one declared canonical unit or a scale alias for it.
	raw := strings.ToLower(strings.TrimSpace(derefString(f.ValueUnit)))
	f.ValueUnit = nil
	if len(sp.Units) > 0 {
		if raw == "" {
			return f, false
		}
		for _, u := range sp.Units {
			if strings.EqualFold(raw, u.Unit) || slices.ContainsFunc(u.Aliases, func(a UnitAlias) bool { return strings.EqualFold(strings.TrimSpace(a.From), raw) }) {
				sp.Unit, sp.UnitAliases, sp.Min, sp.Max, sp.Integer = u.Unit, u.Aliases, u.Min, u.Max, u.Integer
				f.ValueUnit = &raw
				break
			}
		}
		if f.ValueUnit == nil {
			return f, false
		}
	}
	f, ok := applyFactSpec(f, sp)
	if !ok {
		return f, false
	}
	for _, n := range []*float64{f.ValueNum, f.ValueNumMax} {
		if n == nil {
			continue
		}
		if math.IsInf(*n, 0) || math.IsNaN(*n) {
			return f, false
		}
		if sp.Integer {
			// Scaling e.g. 8.2 million can be one ULP from an integer.
			rounded := math.Round(*n)
			if *n != rounded && (len(sp.Units) == 0 || math.Nextafter(*n, rounded) != rounded) {
				return f, false
			}
			*n = rounded
		}
	}
	return f, true
}

func strictString(f FactInput, sp FactSpec) (FactInput, bool) {
	if sp.FactType != FactTypeString && len(sp.Enum) == 0 || f.ValueNumMax != nil {
		return f, false
	}
	v := strings.TrimSpace(*f.ValueText)
	if prefix, rest, found := strings.Cut(v, "|"); found && strings.EqualFold(strings.ReplaceAll(strings.TrimSpace(prefix), " ", "_"), sp.Key) {
		v = strings.TrimSpace(rest)
	}
	if mapped, ok := sp.ValueAliases[strings.ToLower(v)]; ok {
		v = mapped
	}
	if v == "" || strings.Contains(v, "|") || strings.EqualFold(strings.ReplaceAll(v, " ", "_"), sp.Key) {
		return f, false
	}
	if sp.DateKey != "" && strings.Contains(v, "-") {
		// A date without a year is recurring calendar notation, not a
		// promise that the listing refers to the current or next year.
		date := v
		if strings.HasPrefix(v, "--") {
			date = "2000" + v[1:]
		} else if len(v) != 10 || !strings.Contains(f.Excerpt, v[:4]) {
			return f, false
		}
		parsed, err := time.Parse(time.DateOnly, date)
		if err != nil || f.Polarity != PolarityPositive || !containsDay(f.Excerpt, parsed.Day()) {
			return f, false
		}
		f.FactKey = sp.DateKey
		sp.Enum = nil
	}
	f.FactType, f.ValueText, f.ValueUnit = FactTypeString, &v, nil
	f, ok := applyFactSpec(f, sp)
	if !ok {
		return f, false
	}
	if len(sp.NegativeValues) > 0 {
		if slices.Contains(sp.NegativeValues, strings.ToLower(*f.ValueText)) {
			f.Polarity = PolarityNegative
		} else if len(sp.Enum) > 0 && f.Polarity == PolarityNegative {
			return f, false
		}
	}
	return f, true
}

// Require a numeric day in the quote, allowing leading zeroes and ordinals.
func containsDay(excerpt string, day int) bool {
	for _, digits := range strings.FieldsFunc(excerpt, func(r rune) bool { return r < '0' || r > '9' }) {
		if n, err := strconv.Atoi(digits); err == nil && n == day {
			return true
		}
	}
	return false
}
