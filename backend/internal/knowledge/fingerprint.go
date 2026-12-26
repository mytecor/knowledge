package knowledge

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// ComputeContentHash returns a deterministic SHA-256 hex digest for a ContentInput
// when no external hash was provided.
func ComputeContentHash(in ContentInput) string {
	if h := strings.TrimSpace(in.ContentHash); h != "" {
		return h
	}
	h := sha256.New()
	h.Write([]byte(in.Kind))
	h.Write([]byte{0})
	if in.MediaRef != "" {
		h.Write([]byte("media:"))
		h.Write([]byte(in.MediaRef))
	} else if len(in.JSONBody) > 0 {
		h.Write([]byte("json:"))
		h.Write(canonicalJSON(in.JSONBody))
	} else {
		h.Write([]byte("text:"))
		h.Write([]byte(in.TextBody))
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

// ComputeFactFingerprint returns a canonical fingerprint for a fact's scope + polarity + typed value + unit.
// Two evidences confirming the exact same assertion produce the same fingerprint so they attach
// to the same active document_fact row.
func ComputeFactFingerprint(in FactInput) string {
	polarity := in.Polarity
	if polarity == "" {
		polarity = PolarityPositive
	}
	scope := strings.ToLower(strings.TrimSpace(in.Scope))
	unit := strings.ToLower(strings.TrimSpace(derefString(in.ValueUnit)))

	var valPart string
	switch in.FactType {
	case FactTypeNumber:
		if in.ValueNum != nil {
			valPart = strconv.FormatFloat(*in.ValueNum, 'g', 12, 64)
		}
		if in.ValueNumMax != nil {
			valPart += ".." + strconv.FormatFloat(*in.ValueNumMax, 'g', 12, 64)
		}
	case FactTypeBool:
		if in.ValueBool != nil {
			valPart = strconv.FormatBool(*in.ValueBool)
		}
	case FactTypeJSON:
		valPart = string(canonicalJSON(in.ValueJSON))
	default:
		// string or statement
		valPart = strings.ToLower(strings.TrimSpace(derefString(in.ValueText)))
	}

	raw := fmt.Sprintf("%s|%s|%s|%s", in.FactType, polarity, unit, valPart)
	if scope != "" {
		raw = scope + "|" + raw
	}
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:16])
}

func canonicalJSON(raw json.RawMessage) []byte {
	if len(raw) == 0 {
		return []byte("{}")
	}
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return raw
	}
	out, err := json.Marshal(v)
	if err != nil {
		return raw
	}
	return out
}

func derefString(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}

// FormatVector encodes a float32 slice into pgvector's text format "[0.1,0.2,...]".
func FormatVector(vec []float32) string {
	var b strings.Builder
	b.WriteByte('[')
	for i, v := range vec {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.FormatFloat(float64(v), 'g', 7, 32))
	}
	b.WriteByte(']')
	return b.String()
}
