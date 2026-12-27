package knowledge

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

const (
	ExtractorLLM       = "llm"
	ExtractorVLM       = "vlm"
	ExtractorJSONRules = "json_rules"
)

// ProfileConfig is the expected JSON config inside extraction_profiles.config.
type ProfileConfig struct {
	PreferNewDocuments     bool       `json:"prefer_new_documents,omitempty"`
	Extractor              string     `json:"extractor"`                // "llm" (default) | "vlm" | "json_rules"
	ExecutionMode          string     `json:"execution_mode,omitempty"` // "" (inherit) | "sync" | "batch"
	Sources                []string   `json:"sources,omitempty"`
	Roles                  []string   `json:"roles,omitempty"`
	MimeTypes              []string   `json:"mime_types,omitempty"`
	Model                  string     `json:"model,omitempty"`
	SystemPrompt           string     `json:"system_prompt,omitempty"`
	UserPrompt             string     `json:"user_prompt,omitempty"`
	RetryUserPrompt        string     `json:"retry_user_prompt,omitempty"`
	ResponseFormat         string     `json:"response_format,omitempty"` // "json_schema" (default) | "compact_json_schema" | "json_object"
	Temperature            *float64   `json:"temperature,omitempty"`
	MaxTokens              int        `json:"max_tokens,omitempty"`
	RequireVerbatimExcerpt bool       `json:"require_verbatim_excerpt,omitempty"`
	RequireEnglishValues   bool       `json:"require_english_values,omitempty"`
	FactSpecs              []FactSpec `json:"fact_specs,omitempty"`
	StrictFactSpecs        bool       `json:"strict_fact_specs,omitempty"`
	AllowedScopes          []string   `json:"allowed_scopes,omitempty"`
	InlineImage            bool       `json:"inline_image,omitempty"`
	ImageDetail            string     `json:"image_detail,omitempty"` // "auto" | "low" | "high"
	ImageMaxDim            int        `json:"image_max_dim,omitempty"`
	Rules                  []JSONRule `json:"rules,omitempty"`
}

// UnitAlias maps a raw unit string to a canonical unit with an optional multiplicative scale.
type UnitAlias struct {
	From  string  `json:"from"`
	Scale float64 `json:"scale,omitempty"` // defaults to 1
}

// FactSpec declares validation and normalization rules for a canonical fact_key.
type FactSpec struct {
	Key            string        `json:"key"`
	Scope          string        `json:"scope,omitempty"`
	FactType       FactType      `json:"fact_type,omitempty"` // optional restriction
	Unit           string        `json:"unit,omitempty"`      // canonical unit for numeric facts
	UnitAliases    []UnitAlias   `json:"unit_aliases,omitempty"`
	Enum           []string      `json:"enum,omitempty"` // allowed lowercase string values
	Min            *float64      `json:"min,omitempty"`
	Max            *float64      `json:"max,omitempty"`
	Units          []NumericUnit `json:"units,omitempty"` // alternatives, each with its own dimension and bounds
	Integer        bool          `json:"integer,omitempty"`
	UniquePerUnit  bool          `json:"unique_per_unit,omitempty"`
	DateKey        string        `json:"date_key,omitempty"`        // canonical output key for calendar values in an enum field
	ExcerptPattern string        `json:"excerpt_pattern,omitempty"` // optional support check, never used to generate facts
	excerptRE      *regexp.Regexp
	ValueAliases   map[string]string `json:"value_aliases,omitempty"`
	NegativeValues []string          `json:"negative_values,omitempty"`
}

// JSONRule maps a JSON path (dot notation with optional [*] array wildcard)
// from a json content unit into a normalized FactInput.
type JSONRule struct {
	Path       string   `json:"path,omitempty"`
	FactKey    string   `json:"fact_key"`
	FactType   FactType `json:"fact_type,omitempty"`
	Polarity   Polarity `json:"polarity,omitempty"`
	Unit       string   `json:"unit,omitempty"`
	UnitPath   string   `json:"unit_path,omitempty"`
	Confidence float64  `json:"confidence,omitempty"`
}

// NormalizedExtractor returns the effective extractor type (defaults to "llm").
func (c ProfileConfig) NormalizedExtractor() string {
	ext := strings.ToLower(strings.TrimSpace(c.Extractor))
	if ext == "" {
		return ExtractorLLM
	}
	return ext
}

// NormalizedSources returns trimmed, non-empty source selectors (nil when unrestricted).
func (c ProfileConfig) NormalizedSources() []string {
	return normalizeSelectorList(c.Sources)
}

// NormalizedRoles returns trimmed, non-empty role selectors (nil when unrestricted).
func (c ProfileConfig) NormalizedRoles() []string {
	return normalizeSelectorList(c.Roles)
}

// NormalizedMimeTypes returns trimmed, non-empty MIME type selectors (nil when unrestricted).
func (c ProfileConfig) NormalizedMimeTypes() []string {
	return normalizeSelectorList(c.MimeTypes)
}

// Matches reports whether this profile applies to content with the given document source,
// revision content role, and MIME type.
func (c ProfileConfig) Matches(source, role, mimeType string) bool {
	if sources := c.NormalizedSources(); len(sources) > 0 {
		if !containsExact(sources, strings.TrimSpace(source)) {
			return false
		}
	}
	if roles := c.NormalizedRoles(); len(roles) > 0 {
		r := strings.TrimSpace(role)
		if r == "" {
			r = "default"
		}
		if !containsExact(roles, r) {
			return false
		}
	}
	if mimes := c.NormalizedMimeTypes(); len(mimes) > 0 {
		if !containsExact(mimes, strings.TrimSpace(mimeType)) {
			return false
		}
	}
	return true
}

func normalizeSelectorList(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	out := make([]string, 0, len(in))
	seen := make(map[string]struct{}, len(in))
	for _, raw := range in {
		v := strings.TrimSpace(raw)
		if v == "" {
			continue
		}
		if _, ok := seen[v]; ok {
			continue
		}
		seen[v] = struct{}{}
		out = append(out, v)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func containsExact(list []string, target string) bool {
	for _, item := range list {
		if item == target {
			return true
		}
	}
	return false
}

// ParseProfileConfig decodes extraction_profiles.config JSON.
func ParseProfileConfig(raw json.RawMessage) (ProfileConfig, error) {
	var cfg ProfileConfig
	if len(raw) == 0 {
		return cfg, nil
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return ProfileConfig{}, fmt.Errorf("%w: parse profile config: %v", ErrInvalidInput, err)
	}
	switch ext := cfg.NormalizedExtractor(); ext {
	case ExtractorLLM, ExtractorVLM, ExtractorJSONRules:
	default:
		return ProfileConfig{}, fmt.Errorf("%w: unsupported profile extractor %q (expected llm, vlm, or json_rules)", ErrInvalidInput, ext)
	}
	if em := strings.ToLower(strings.TrimSpace(cfg.ExecutionMode)); em != "" && em != "sync" && em != "batch" {
		return ProfileConfig{}, fmt.Errorf("%w: invalid execution_mode %q (expected sync or batch)", ErrInvalidInput, cfg.ExecutionMode)
	}
	if cfg.MaxTokens < 0 {
		return ProfileConfig{}, fmt.Errorf("%w: max_tokens must be non-negative", ErrInvalidInput)
	}
	if cfg.ImageMaxDim < 0 {
		return ProfileConfig{}, fmt.Errorf("%w: image_max_dim must be non-negative", ErrInvalidInput)
	}
	if cfg.StrictFactSpecs {
		if err := validateStrictSpecs(cfg); err != nil {
			return ProfileConfig{}, fmt.Errorf("%w: %v", ErrInvalidInput, err)
		}
	}
	return cfg, nil
}

// FilterVerbatimExcerptFacts keeps only facts whose non-empty Excerpt appears verbatim
// inside sourceText, guarding against LLM hallucinations when require_verbatim_excerpt is enabled.
func FilterVerbatimExcerptFacts(facts []FactInput, sourceText string) []FactInput {
	if len(facts) == 0 {
		return facts
	}
	out := make([]FactInput, 0, len(facts))
	for _, f := range facts {
		ex := strings.TrimSpace(f.Excerpt)
		if ex == "" || !strings.Contains(sourceText, ex) {
			continue
		}
		f.Excerpt = ex
		out = append(out, f)
	}
	return out
}

// IsEnglishValue reports whether s contains only ASCII/English characters and common
// typographic punctuation (no Cyrillic, Vietnamese diacritics, CJK, or other non-Latin scripts).
// Excerpts are intentionally NOT checked by this function because they must match source text verbatim.
func IsEnglishValue(s string) bool {
	for _, r := range s {
		if r <= 0x7F {
			continue
		}
		// Allow common typographic punctuation and unit symbols (–, —, ·, °, ², ³, ₫, €, £, ™, …).
		switch r {
		case '–', '—', '·', '°', '²', '³', '₫', '€', '£', '¥', '‘', '’', '“', '”', '…', '×', '±', '\u00A0':
			continue
		}
		if unicode.IsLetter(r) {
			return false
		}
	}
	return true
}

func jsonStringsAreEnglish(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return true
	}
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return true
	}
	var walk func(any) bool
	walk = func(node any) bool {
		switch x := node.(type) {
		case string:
			return IsEnglishValue(x)
		case []any:
			for _, elem := range x {
				if !walk(elem) {
					return false
				}
			}
		case map[string]any:
			for k, val := range x {
				if !IsEnglishValue(k) || !walk(val) {
					return false
				}
			}
		}
		return true
	}
	return walk(v)
}

// NormalizeAndValidateFacts enforces ProfileConfig.RequireEnglishValues and FactSpecs
// (canonical units, unit conversions, enum checks, numeric bounds, and default scopes).
// Excerpts are preserved untouched in the source language.
func NormalizeAndValidateFacts(facts []FactInput, cfg ProfileConfig) []FactInput {
	if cfg.StrictFactSpecs {
		return normalizeStrictFacts(facts, cfg)
	}
	if len(facts) == 0 || (!cfg.RequireEnglishValues && len(cfg.FactSpecs) == 0) {
		return facts
	}
	specsByKey := make(map[string]FactSpec, len(cfg.FactSpecs))
	for _, sp := range cfg.FactSpecs {
		k := strings.ToLower(strings.TrimSpace(sp.Key))
		if k != "" {
			specsByKey[k] = sp
		}
	}

	out := make([]FactInput, 0, len(facts))
	for _, f := range facts {
		f.FactKey = strings.TrimSpace(f.FactKey)
		f.Scope = strings.ToLower(strings.TrimSpace(f.Scope))
		// Normalize legacy "fact:<scope>" into clean scope when present.
		if strings.HasPrefix(f.FactKey, "fact:") && f.Scope == "" {
			f.Scope = strings.ToLower(strings.TrimSpace(strings.TrimPrefix(f.FactKey, "fact:")))
		}

		if cfg.RequireEnglishValues {
			if !IsEnglishValue(f.FactKey) || !IsEnglishValue(f.Scope) {
				continue
			}
			if f.ValueText != nil && !IsEnglishValue(*f.ValueText) {
				continue
			}
			if f.ValueUnit != nil && !IsEnglishValue(*f.ValueUnit) {
				continue
			}
			if !jsonStringsAreEnglish(f.ValueJSON) {
				continue
			}
		}

		if sp, ok := specsByKey[strings.ToLower(f.FactKey)]; ok {
			normalized, valid := applyFactSpec(f, sp)
			if !valid {
				continue
			}
			f = normalized
		}
		out = append(out, f)
	}
	return out
}

func applyFactSpec(f FactInput, sp FactSpec) (FactInput, bool) {
	if sp.Scope != "" && f.Scope == "" {
		f.Scope = strings.ToLower(strings.TrimSpace(sp.Scope))
	}
	if sp.FactType != "" && f.FactType != sp.FactType {
		// Allow string status values (e.g. "included", "state_tariff") when Enum is also defined.
		if !(f.FactType == FactTypeString && len(sp.Enum) > 0) {
			return f, false
		}
	}
	if f.FactType == FactTypeNumber {
		if f.ValueNum == nil {
			return f, false
		}
		scale := 1.0
		if sp.Unit != "" {
			canonUnit := strings.TrimSpace(sp.Unit)
			rawUnit := ""
			if f.ValueUnit != nil {
				rawUnit = strings.ToLower(strings.TrimSpace(*f.ValueUnit))
			}
			if rawUnit != "" && !strings.EqualFold(rawUnit, canonUnit) {
				matched := false
				for _, alias := range sp.UnitAliases {
					if strings.EqualFold(strings.TrimSpace(alias.From), rawUnit) {
						if alias.Scale > 0 {
							scale = alias.Scale
						}
						matched = true
						break
					}
				}
				if !matched {
					return f, false
				}
			}
			u := canonUnit
			f.ValueUnit = &u
		}
		v := *f.ValueNum * scale
		f.ValueNum = &v
		if f.ValueNumMax != nil {
			vmax := *f.ValueNumMax * scale
			if vmax < v {
				return f, false
			}
			if vmax == v {
				f.ValueNumMax = nil
			} else {
				f.ValueNumMax = &vmax
			}
		}
		if sp.Min != nil && *f.ValueNum < *sp.Min {
			return f, false
		}
		if sp.Max != nil {
			upper := *f.ValueNum
			if f.ValueNumMax != nil {
				upper = *f.ValueNumMax
			}
			if upper > *sp.Max {
				return f, false
			}
		}
		// Clear redundant ValueJSON on typed numeric facts.
		f.ValueJSON = nil
		return f, true
	}
	if f.FactType == FactTypeString && len(sp.Enum) > 0 {
		if f.ValueText == nil {
			return f, false
		}
		val := strings.ToLower(strings.TrimSpace(*f.ValueText))
		matched := false
		for _, allowed := range sp.Enum {
			if strings.EqualFold(allowed, val) {
				val = strings.ToLower(allowed)
				matched = true
				break
			}
		}
		if !matched {
			return f, false
		}
		f.ValueText = &val
		f.ValueJSON = nil
		return f, true
	}
	return f, true
}

// ImageInliner downloads an http(s) image URL and returns a base64 data URI.
type ImageInliner interface {
	FetchImageAsDataURI(ctx context.Context, rawURL string, fallbackMIME string) (string, error)
}

// ResizableImageInliner optionally downscales inlined images so their longest side
// does not exceed maxDim pixels (0 disables resizing).
type ResizableImageInliner interface {
	FetchImageAsDataURIWithMaxDim(ctx context.Context, rawURL string, fallbackMIME string, maxDim int) (string, error)
}

// MediaRefResolver resolves canonical media://sha256/<hex> references into
// either a fresh external http(s) URL (for VLM URL/batch mode) or a base64 data URI.
type MediaRefResolver interface {
	ResolveMediaURL(ctx context.Context, mediaRef string) (string, error)
	FetchMediaAsDataURI(ctx context.Context, mediaRef string, fallbackMIME string) (string, error)
}

// ResizableMediaRefResolver optionally downscales inlined media://sha256/<hex> images
// so their longest side does not exceed maxDim pixels (0 disables resizing).
type ResizableMediaRefResolver interface {
	FetchMediaAsDataURIWithMaxDim(ctx context.Context, mediaRef string, fallbackMIME string, maxDim int) (string, error)
}

// ExtractJSONRules evaluates deterministic json_rules against a JSON document.
func ExtractJSONRules(jsonBody json.RawMessage, rules []JSONRule) ([]FactInput, error) {
	if len(jsonBody) == 0 || len(rules) == 0 {
		return nil, nil
	}
	var root any
	if err := json.Unmarshal(jsonBody, &root); err != nil {
		return nil, fmt.Errorf("%w: invalid json_body: %v", ErrInvalidInput, err)
	}

	out := make([]FactInput, 0, len(rules))
	for _, rule := range rules {
		factKey := strings.TrimSpace(rule.FactKey)
		if factKey == "" {
			continue
		}
		polarity := rule.Polarity
		if polarity == "" {
			polarity = PolarityPositive
		}
		conf := rule.Confidence
		if conf <= 0 || conf > 1 {
			conf = 1.0
		}

		// Optional dynamic unit resolved from root.
		unit := strings.TrimSpace(rule.Unit)
		if unit == "" && strings.TrimSpace(rule.UnitPath) != "" {
			if vals := resolveJSONPath(root, rule.UnitPath); len(vals) > 0 {
				if s, ok := scalarToString(vals[0]); ok {
					unit = s
				}
			}
		}

		if strings.TrimSpace(rule.Path) == "" {
			continue
		}
		values := resolveJSONPath(root, rule.Path)
		for _, val := range values {
			if f, ok := buildJSONRuleFact(factKey, rule.FactType, polarity, unit, conf, val); ok {
				out = append(out, f)
			}
		}
	}
	return out, nil
}

func resolveJSONPath(root any, path string) []any {
	trimmed := strings.TrimSpace(path)
	trimmed = strings.TrimPrefix(trimmed, "$.")
	trimmed = strings.TrimPrefix(trimmed, "$")
	if trimmed == "" {
		if root == nil {
			return nil
		}
		return []any{root}
	}
	segments := strings.Split(trimmed, ".")
	current := []any{root}

	for _, seg := range segments {
		if seg == "" {
			continue
		}
		next := make([]any, 0, len(current))
		expandArray := strings.HasSuffix(seg, "[*]")
		field := strings.TrimSuffix(seg, "[*]")

		for _, node := range current {
			if node == nil {
				continue
			}
			val := node
			if field != "" {
				m, ok := node.(map[string]any)
				if !ok {
					continue
				}
				v, exists := m[field]
				if !exists || v == nil {
					continue
				}
				val = v
			}
			if expandArray {
				arr, ok := val.([]any)
				if !ok {
					continue
				}
				for _, elem := range arr {
					if elem != nil {
						next = append(next, elem)
					}
				}
			} else {
				next = append(next, val)
			}
		}
		current = next
		if len(current) == 0 {
			break
		}
	}
	return current
}

func buildJSONRuleFact(factKey string, ft FactType, polarity Polarity, unit string, conf float64, val any) (FactInput, bool) {
	if val == nil {
		return FactInput{}, false
	}
	if ft == "" {
		switch val.(type) {
		case float64:
			ft = FactTypeNumber
		case bool:
			ft = FactTypeBool
		case string:
			ft = FactTypeString
		default:
			ft = FactTypeJSON
		}
	}

	var unitPtr *string
	if unit != "" {
		u := unit
		unitPtr = &u
	}

	switch ft {
	case FactTypeNumber:
		n, ok := toFloat64(val)
		if !ok {
			return FactInput{}, false
		}
		txt := strconv.FormatFloat(n, 'f', -1, 64)
		return FactInput{
			FactKey:    factKey,
			FactType:   FactTypeNumber,
			Polarity:   polarity,
			ValueNum:   &n,
			ValueText:  &txt,
			ValueUnit:  unitPtr,
			Confidence: conf,
			Extractor:  ExtractorJSONRules,
		}, true
	case FactTypeBool:
		b, ok := toBool(val)
		if !ok {
			return FactInput{}, false
		}
		return FactInput{
			FactKey:    factKey,
			FactType:   FactTypeBool,
			Polarity:   polarity,
			ValueBool:  &b,
			Confidence: conf,
			Extractor:  ExtractorJSONRules,
		}, true
	case FactTypeString, FactTypeStatement:
		s, ok := scalarToString(val)
		if !ok || strings.TrimSpace(s) == "" {
			return FactInput{}, false
		}
		trimmed := strings.TrimSpace(s)
		return FactInput{
			FactKey:    factKey,
			FactType:   ft,
			Polarity:   polarity,
			ValueText:  &trimmed,
			ValueUnit:  unitPtr,
			Confidence: conf,
			Extractor:  ExtractorJSONRules,
		}, true
	case FactTypeJSON:
		raw, err := json.Marshal(val)
		if err != nil {
			return FactInput{}, false
		}
		return FactInput{
			FactKey:    factKey,
			FactType:   FactTypeJSON,
			Polarity:   polarity,
			ValueJSON:  raw,
			Confidence: conf,
			Extractor:  ExtractorJSONRules,
		}, true
	default:
		return FactInput{}, false
	}
}

func toFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
		return f, err == nil
	default:
		return 0, false
	}
}

func toBool(v any) (bool, bool) {
	switch x := v.(type) {
	case bool:
		return x, true
	case string:
		b, err := strconv.ParseBool(strings.TrimSpace(strings.ToLower(x)))
		return b, err == nil
	default:
		return false, false
	}
}

func scalarToString(v any) (string, bool) {
	switch x := v.(type) {
	case string:
		return x, true
	case float64:
		return strconv.FormatFloat(x, 'f', -1, 64), true
	case bool:
		return strconv.FormatBool(x), true
	case json.Number:
		return x.String(), true
	default:
		return "", false
	}
}

// CanonicalFactsJSONSchema is the OpenAI response_format json_schema for LLM/VLM extraction.
func CanonicalFactsJSONSchema() map[string]any {
	return canonicalFactsJSONSchema(false)
}

func canonicalFactsJSONSchema(requireExcerpt bool) map[string]any {
	required := []string{"fact_key", "fact_type", "polarity"}
	excerptSchema := map[string]any{"type": []string{"string", "null"}}
	if requireExcerpt {
		required = append(required, "excerpt")
		excerptSchema = map[string]any{"type": "string"}
	}
	return map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name":   "knowledge_facts_extraction",
			"strict": true,
			"schema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"facts"},
				"properties": map[string]any{
					"facts": map[string]any{
						"type": "array",
						"items": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             required,
							"properties": map[string]any{
								"fact_key":      map[string]any{"type": "string"},
								"scope":         map[string]any{"type": []string{"string", "null"}},
								"fact_type":     map[string]any{"type": "string", "enum": []string{"string", "number", "bool", "json", "statement"}},
								"polarity":      map[string]any{"type": "string", "enum": []string{"positive", "negative"}},
								"value_text":    map[string]any{"type": []string{"string", "null"}},
								"value_num":     map[string]any{"type": []string{"number", "null"}},
								"value_num_max": map[string]any{"type": []string{"number", "null"}},
								"value_bool":    map[string]any{"type": []string{"boolean", "null"}},
								"value_unit":    map[string]any{"type": []string{"string", "null"}},
								"value_json":    map[string]any{"type": []string{"object", "array", "null"}},
								"confidence":    map[string]any{"type": []string{"number", "null"}},
								"excerpt":       excerptSchema,
							},
						},
					},
				},
			},
		},
	}
}

// CompactFactsJSONSchema is a minimal OpenAI response_format json_schema containing only
// fact_key, fact_type, polarity, and value_text — ideal for VLM/statement extraction profiles
// that do not emit numeric/bool/json/excerpt fields.
func CompactFactsJSONSchema() map[string]any {
	return map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name":   "knowledge_facts_extraction_compact",
			"strict": true,
			"schema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"facts"},
				"properties": map[string]any{
					"facts": map[string]any{
						"type": "array",
						"items": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"fact_key", "fact_type", "polarity", "value_text"},
							"properties": map[string]any{
								"fact_key":   map[string]any{"type": "string"},
								"scope":      map[string]any{"type": []string{"string", "null"}},
								"fact_type":  map[string]any{"type": "string", "enum": []string{"string", "statement"}},
								"polarity":   map[string]any{"type": "string", "enum": []string{"positive", "negative"}},
								"value_text": map[string]any{"type": "string"},
							},
						},
					},
				},
			},
		},
	}
}

const defaultCanonicalSystemPrompt = `Extract structured facts from the provided input.
Return a JSON object with a single key "facts" containing an array of fact objects.
Each fact object must have:
- "fact_key": snake_case key
- "fact_type": one of "string", "number", "bool", "json", "statement"
- "polarity": "positive" (confirmed) or "negative" (explicitly refuted/absent)
- typed value field matching fact_type ("value_text", "value_num", "value_bool", or "value_json")
- optional "value_unit", "confidence" (0..1), and "excerpt"
If no facts apply, return {"facts": []}.`

// ForAttempt selects recovery instructions without changing other jobs
// sharing the same batch config. Attempts are one-based after claiming.
func (c ProfileConfig) ForAttempt(attempt int32) ProfileConfig {
	if attempt > 1 && c.StrictFactSpecs && strings.TrimSpace(c.RetryUserPrompt) != "" {
		c.UserPrompt = strings.TrimSpace(c.UserPrompt + "\n\n" + c.RetryUserPrompt)
	}
	return c
}

// BuildExtractionRequestBody builds the OpenAI-compatible /v1/chat/completions payload
// for both sync and batch execution. Returns (body, skip=true, nil) when the content
// has no applicable payload for the profile extractor.
func BuildExtractionRequestBody(
	ctx context.Context,
	cfg ProfileConfig,
	defaultModel string,
	content db.Content,
	inliner ImageInliner,
) (map[string]any, bool, error) {
	extractor := cfg.NormalizedExtractor()
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		model = strings.TrimSpace(defaultModel)
	}

	switch extractor {
	case ExtractorLLM:
		text := extractTextForLLM(content)
		if text == "" {
			return nil, true, nil
		}
		sysPrompt := strings.TrimSpace(cfg.SystemPrompt)
		if sysPrompt == "" {
			sysPrompt = defaultCanonicalSystemPrompt
		}
		userContent := text
		if up := strings.TrimSpace(cfg.UserPrompt); up != "" {
			userContent = up + "\n\n" + text
		}
		body := map[string]any{
			"messages": []map[string]any{
				{"role": "system", "content": sysPrompt},
				{"role": "user", "content": userContent},
			},
			"response_format": buildResponseFormat(cfg),
		}
		if model != "" {
			body["model"] = model
		}
		if cfg.Temperature != nil {
			body["temperature"] = *cfg.Temperature
		} else {
			body["temperature"] = 0
		}
		if cfg.MaxTokens > 0 {
			body["max_tokens"] = cfg.MaxTokens
		}
		return body, false, nil

	case ExtractorVLM:
		if content.Kind != string(ContentKindImage) || !content.MediaRef.Valid || strings.TrimSpace(content.MediaRef.String) == "" {
			return nil, true, nil
		}
		imgURL, err := resolveImageURL(ctx, content.MediaRef.String, content.MimeType, cfg.InlineImage, cfg.ImageMaxDim, inliner)
		if err != nil {
			return nil, false, err
		}
		sysPrompt := strings.TrimSpace(cfg.SystemPrompt)
		if sysPrompt == "" {
			sysPrompt = defaultCanonicalSystemPrompt
		}
		userPrompt := strings.TrimSpace(cfg.UserPrompt)
		if userPrompt == "" {
			userPrompt = "Extract all relevant facts from this image."
		}
		imageObj := map[string]any{"url": imgURL}
		if d := strings.TrimSpace(cfg.ImageDetail); d != "" {
			imageObj["detail"] = d
		}
		userParts := []map[string]any{
			{"type": "text", "text": userPrompt},
			{"type": "image_url", "image_url": imageObj},
		}
		body := map[string]any{
			"messages": []map[string]any{
				{"role": "system", "content": sysPrompt},
				{"role": "user", "content": userParts},
			},
			"response_format": buildResponseFormat(cfg),
		}
		if model != "" {
			body["model"] = model
		}
		if cfg.Temperature != nil {
			body["temperature"] = *cfg.Temperature
		} else {
			body["temperature"] = 0
		}
		if cfg.MaxTokens > 0 {
			body["max_tokens"] = cfg.MaxTokens
		}
		return body, false, nil

	default:
		return nil, false, fmt.Errorf("%w: unsupported profile extractor %q", ErrInvalidInput, extractor)
	}
}

func buildResponseFormat(cfg ProfileConfig) map[string]any {
	if cfg.StrictFactSpecs {
		return typedFactsJSONSchema(cfg)
	}
	switch strings.ToLower(strings.TrimSpace(cfg.ResponseFormat)) {
	case "json_object":
		return map[string]any{"type": "json_object"}
	case "compact_json_schema":
		return CompactFactsJSONSchema()
	default:
		return canonicalFactsJSONSchema(cfg.RequireVerbatimExcerpt)
	}
}

func extractTextForLLM(content db.Content) string {
	if content.TextBody.Valid && strings.TrimSpace(content.TextBody.String) != "" {
		return content.TextBody.String
	}
	if len(content.JsonBody) > 0 {
		trimmed := strings.TrimSpace(string(content.JsonBody))
		if trimmed != "" && trimmed != "null" {
			return trimmed
		}
	}
	return ""
}

func resolveImageURL(ctx context.Context, mediaRef, mimeType string, inline bool, maxDim int, inliner ImageInliner) (string, error) {
	trimmed := strings.TrimSpace(mediaRef)
	if strings.HasPrefix(trimmed, "data:") {
		return trimmed, nil
	}
	if strings.HasPrefix(trimmed, "media://") {
		if _, ok := llmclient.ParseMediaSHA256Ref(trimmed); !ok {
			return "", fmt.Errorf("%w: invalid media_ref %q (expected media://sha256/<64-hex>)", ErrInvalidInput, mediaRef)
		}
		resolver, ok := inliner.(MediaRefResolver)
		if !ok || resolver == nil {
			return "", fmt.Errorf("media_ref %q requires a configured media resolver (MEDIA_BASE_URL)", mediaRef)
		}
		if inline {
			if maxDim > 0 {
				if resizable, ok := inliner.(ResizableMediaRefResolver); ok {
					return resizable.FetchMediaAsDataURIWithMaxDim(ctx, trimmed, mimeType, maxDim)
				}
			}
			return resolver.FetchMediaAsDataURI(ctx, trimmed, mimeType)
		}
		return resolver.ResolveMediaURL(ctx, trimmed)
	}
	u, err := url.Parse(trimmed)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", fmt.Errorf("%w: vlm media_ref must be http(s) URL, media://sha256/<hex>, or data URI, got %q", ErrInvalidInput, mediaRef)
	}
	if !inline {
		return trimmed, nil
	}
	if inliner == nil {
		return "", fmt.Errorf("%w: inline_image requested but no image fetcher configured", ErrInvalidInput)
	}
	if maxDim > 0 {
		if resizable, ok := inliner.(ResizableImageInliner); ok {
			return resizable.FetchImageAsDataURIWithMaxDim(ctx, trimmed, mimeType, maxDim)
		}
	}
	return inliner.FetchImageAsDataURI(ctx, trimmed, mimeType)
}

// ParseExtractorOutput parses raw response text from LLM or VLM into FactInput slices.
func ParseExtractorOutput(extractor string, rawContent string) ([]FactInput, error) {
	cleaned := stripMarkdownJSONFence(rawContent)
	switch ext := strings.ToLower(strings.TrimSpace(extractor)); ext {
	case "", ExtractorLLM:
		return ParseCanonicalFactsOutput(cleaned, ExtractorLLM)
	case ExtractorVLM:
		return ParseCanonicalFactsOutput(cleaned, ExtractorVLM)
	default:
		return nil, fmt.Errorf("%w: unsupported profile extractor %q", ErrInvalidInput, extractor)
	}
}

type canonicalFactsEnvelope struct {
	Facts []canonicalFactItem `json:"facts"`
}

type canonicalFactItem struct {
	FactKey     string          `json:"fact_key"`
	Scope       *string         `json:"scope,omitempty"`
	FactType    FactType        `json:"fact_type"`
	Polarity    Polarity        `json:"polarity"`
	ValueText   *string         `json:"value_text,omitempty"`
	ValueNum    *float64        `json:"value_num,omitempty"`
	ValueNumMax *float64        `json:"value_num_max,omitempty"`
	ValueBool   *bool           `json:"value_bool,omitempty"`
	ValueUnit   *string         `json:"value_unit,omitempty"`
	ValueJSON   json.RawMessage `json:"value_json,omitempty"`
	Confidence  *float64        `json:"confidence,omitempty"`
	Excerpt     *string         `json:"excerpt,omitempty"`
}

// ParseCanonicalFactsOutput parses {"facts": [...]} (or a bare [...]) into normalized FactInputs.
func ParseCanonicalFactsOutput(rawJSON string, extractor string) ([]FactInput, error) {
	cleaned := stripMarkdownJSONFence(rawJSON)
	if cleaned == "" {
		return nil, fmt.Errorf("empty extractor output")
	}

	var items []canonicalFactItem
	if strings.HasPrefix(cleaned, "[") {
		if err := json.Unmarshal([]byte(cleaned), &items); err != nil {
			return nil, fmt.Errorf("decode canonical facts array: %w", err)
		}
	} else {
		var env canonicalFactsEnvelope
		if err := json.Unmarshal([]byte(cleaned), &env); err != nil {
			return nil, fmt.Errorf("decode canonical facts envelope: %w", err)
		}
		items = env.Facts
	}

	out := make([]FactInput, 0, len(items))
	for _, item := range items {
		key := strings.TrimSpace(item.FactKey)
		if key == "" {
			continue
		}
		ft := item.FactType
		if ft == "" {
			ft = inferCanonicalFactType(item)
		}
		polarity := item.Polarity
		if polarity != PolarityPositive && polarity != PolarityNegative {
			polarity = PolarityPositive
		}
		conf := 1.0
		if item.Confidence != nil && *item.Confidence > 0 && *item.Confidence <= 1 {
			conf = *item.Confidence
		}
		excerpt := ""
		if item.Excerpt != nil {
			excerpt = strings.TrimSpace(*item.Excerpt)
		}
		var valText *string
		if item.ValueText != nil {
			t := strings.TrimSpace(*item.ValueText)
			if t != "" {
				valText = &t
			}
		}
		var valUnit *string
		if item.ValueUnit != nil {
			u := strings.TrimSpace(*item.ValueUnit)
			if u != "" {
				valUnit = &u
			}
		}
		valJSON := item.ValueJSON
		if len(valJSON) == 0 || string(valJSON) == "null" {
			valJSON = nil
		}

		// Ensure number facts also have a string fallback if ValueText was omitted.
		if ft == FactTypeNumber && item.ValueNum == nil && valText != nil {
			if n, err := strconv.ParseFloat(*valText, 64); err == nil {
				item.ValueNum = &n
			}
		}

		scope := ""
		if item.Scope != nil {
			scope = strings.ToLower(strings.TrimSpace(*item.Scope))
		}
		out = append(out, FactInput{
			FactKey:     key,
			Scope:       scope,
			FactType:    ft,
			Polarity:    polarity,
			ValueText:   valText,
			ValueNum:    item.ValueNum,
			ValueNumMax: item.ValueNumMax,
			ValueBool:   item.ValueBool,
			ValueUnit:   valUnit,
			ValueJSON:   valJSON,
			Confidence:  conf,
			Extractor:   extractor,
			Excerpt:     excerpt,
		})
	}
	return out, nil
}

func inferCanonicalFactType(item canonicalFactItem) FactType {
	switch {
	case item.ValueNum != nil:
		return FactTypeNumber
	case item.ValueBool != nil:
		return FactTypeBool
	case len(item.ValueJSON) > 0 && string(item.ValueJSON) != "null":
		return FactTypeJSON
	default:
		return FactTypeStatement
	}
}

func stripMarkdownJSONFence(raw string) string {
	s := strings.TrimSpace(raw)
	if !strings.HasPrefix(s, "```") {
		return s
	}
	// Strip opening ``` or ```json line
	if idx := strings.IndexByte(s, '\n'); idx >= 0 {
		s = s[idx+1:]
	}
	s = strings.TrimSuffix(strings.TrimSpace(s), "```")
	return strings.TrimSpace(s)
}
