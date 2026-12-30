package knowledge

import (
	"context"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

type mapTestEmbedder struct {
	vecs map[string][]float32
}

func (m *mapTestEmbedder) CreateEmbeddings(_ context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
	out := make([][]float32, len(req.Input))
	for i, txt := range req.Input {
		if v, ok := m.vecs[txt]; ok {
			out[i] = v
		} else {
			out[i] = []float32{0, 0, 0, 1}
		}
	}
	return out, nil
}

func TestOpenNumericResolverAndIntervals(t *testing.T) {
	f := func(v float64) *float64 { return &v }

	// 1. Interval intersection (unifies min_rental_months without domain operator inversion).
	offerMin6 := NumericInterval{Min: f(6), Max: nil}
	offerMin1 := NumericInterval{Min: f(1), Max: nil}
	if offerMin6.Intersects(QueryToInterval("eq", 1, nil)) {
		t.Fatal("6+ months must not intersect 1 month")
	}
	if !offerMin1.Intersects(QueryToInterval("eq", 3, nil)) {
		t.Fatal("1+ month must intersect 3 months")
	}

	// 2. Unit conversion + frequency prior + self-competing semantic resolution.
	emb := &mapTestEmbedder{vecs: map[string][]float32{
		"sea distance": {1, 0, 0, 0},
		"расстояние до моря": {0.95, 0.31, 0, 0},
		"до школы":           {0.2, 0.98, 0, 0},
		"bedrooms":           {0, 1, 0, 0},
		"beds":               {0, 0.85, 0.52, 0},
		"спальни":            {0, 0.99, 0.14, 0},
		"кровати":            {0, 0.83, 0.55, 0},
	}}
	keys := []IndexedFactKey{
		{FactKey: "price", Unit: "USD", DocCount: 30000},
		{FactKey: "deposit", Unit: "USD", DocCount: 3000},
		{FactKey: "sea_distance", Unit: "m", DocCount: 10000},
		{FactKey: "bedrooms", Unit: "", DocCount: 25000},
		{FactKey: "beds", Unit: "", DocCount: 8000},
	}
	resolver := NewOpenNumericResolver(emb, "embedding", 4, OpenResolverConfig{})
	ctx := t.Context()

	// Empty fact on currency -> frequency prior (price).
	cond, dec, err := resolver.Resolve(ctx, keys, OpenNumericQuery{
		Fact: "", Op: "le", Value: 700, Unit: "usd",
	})
	if err != nil || cond == nil || cond.FactKey != "price" || dec.Method != "frequency_prior" {
		t.Fatalf("expected frequency_prior price, got cond=%+v dec=%+v err=%v", cond, dec, err)
	}

	// Semantic length with SI conversion (0.5 km -> 500 m on sea_distance).
	cond, dec, err = resolver.Resolve(ctx, keys, OpenNumericQuery{
		Fact: "расстояние до моря", Op: "le", Value: 0.5, Unit: "km",
	})
	if err != nil || cond == nil || cond.FactKey != "sea_distance" || cond.Unit != "m" || cond.Value != float64(500) {
		t.Fatalf("expected sea_distance <= 500 m, got cond=%+v dec=%+v err=%v", cond, dec, err)
	}

	// Distractor ("до школы") must NOT fall back to sea_distance.
	cond, dec, err = resolver.Resolve(ctx, keys, OpenNumericQuery{
		Fact: "до школы", Op: "le", Value: 500, Unit: "m",
	})
	if err != nil || cond != nil || dec.Method != "fallback" {
		t.Fatalf("expected fallback for school distance, got cond=%+v dec=%+v err=%v", cond, dec, err)
	}

	// Self-competing count keys: "спальни" -> bedrooms only; "кровати" -> beds only.
	cond, _, err = resolver.Resolve(ctx, keys, OpenNumericQuery{
		Fact: "спальни", Op: "eq", Value: 2, Unit: "count",
	})
	if err != nil || cond == nil || cond.FactKey != "bedrooms" {
		t.Fatalf("expected bedrooms for спальни, got %+v err=%v", cond, err)
	}
	cond, _, err = resolver.Resolve(ctx, keys, OpenNumericQuery{
		Fact: "кровати", Op: "eq", Value: 2, Unit: "count",
	})
	if err != nil || cond == nil || cond.FactKey != "beds" {
		t.Fatalf("expected beds for кровати, got %+v err=%v", cond, err)
	}

	// Lower-bound key (min_*) maps eq/ge onto lte without domain hardcoding.
	minKeys := []IndexedFactKey{{FactKey: "min_rental_months", Unit: "months", DocCount: 1000}}
	cond, _, err = resolver.Resolve(ctx, minKeys, OpenNumericQuery{
		Fact: "", Op: "ge", Value: 1, Unit: "month",
	})
	if err != nil || cond == nil || cond.FactKey != "min_rental_months" || cond.Op != "lte" || cond.Value != float64(1) {
		t.Fatalf("expected min_rental_months <= 1, got %+v err=%v", cond, err)
	}

	// Bound-pair tie-break: when min_<stem> and max_<stem> both match within
	// SelfCompetingDelta, pick the prevalent bound key instead of OR-ing them.
	boundEmb := &mapTestEmbedder{vecs: map[string][]float32{
		"min rental months": {0.99, 0.14, 0, 0},
		"max rental months": {0.995, 0.10, 0, 0},
		"deposit":           {0.50, 0.86, 0, 0},
		"payment term":      {0.45, 0.89, 0, 0},
		"месяца":            {1, 0, 0, 0},
	}}
	boundResolver := NewOpenNumericResolver(boundEmb, "embedding", 4, OpenResolverConfig{})
	boundKeys := []IndexedFactKey{
		{FactKey: "min_rental_months", Unit: "months", DocCount: 8000},
		{FactKey: "max_rental_months", Unit: "months", DocCount: 120},
		{FactKey: "deposit", Unit: "months", DocCount: 7500},
		{FactKey: "payment_term", Unit: "months", DocCount: 6000},
	}
	cond, _, err = boundResolver.Resolve(ctx, boundKeys, OpenNumericQuery{
		Fact: "месяца", Op: "ge", Value: 1, Unit: "month",
	})
	if err != nil || cond == nil || cond.FactKey != "min_rental_months" || cond.Op != "lte" || cond.Value != float64(1) {
		t.Fatalf("expected min_rental_months <= 1 (not OR with max_rental_months), got %+v err=%v", cond, err)
	}

	// Open categorical resolution: high-confidence category wins with compound sibling;
	// non-categorical amenity cleanly falls back to nil (VectorPredicate).
	catEmb := &mapTestEmbedder{vecs: map[string][]float32{
		"apartment":          {1, 0, 0, 0},
		"serviced apartment": {0.85, 0.52, 0, 0},
		"villa":              {0, 1, 0, 0},
		"house":              {0, 0.7, 0.71, 0},
	}}
	catResolver := NewOpenNumericResolver(catEmb, "embedding", 4, OpenResolverConfig{})
	cats := []IndexedCategoryValue{
		{FactKey: "property_type", Value: "apartment", Label: "apartment", DocCount: 5000},
		{FactKey: "property_type", Value: "servicedapartment", Label: "serviced apartment", DocCount: 3000},
		{FactKey: "property_type", Value: "villa", Label: "villa", DocCount: 1000},
		{FactKey: "property_type", Value: "house", Label: "house", DocCount: 2000},
	}
	// Query close to "apartment" (0.98) + "serviced apartment" (0.93) -> in [apartment, servicedapartment]
	cond, err = catResolver.ResolveCategory(ctx, cats, []float32{0.98, 0.20, 0, 0})
	if err != nil || cond == nil || cond.FactKey != "property_type" || cond.Op != "in" {
		t.Fatalf("expected property_type in [apartment, servicedapartment], got %+v err=%v", cond, err)
	}
	// Query close to "villa" (0.98) -> eq villa
	cond, err = catResolver.ResolveCategory(ctx, cats, []float32{0, 0.98, 0.2, 0})
	if err != nil || cond == nil || cond.FactKey != "property_type" || cond.Op != "eq" || cond.Value != "villa" {
		t.Fatalf("expected property_type eq villa, got %+v err=%v", cond, err)
	}
	// Non-categorical amenity ("balcony" -> {0.5, 0.5, 0.5, 0.5}) -> nil fallback
	cond, err = catResolver.ResolveCategory(ctx, cats, []float32{0.5, 0.5, 0.5, 0.5})
	if err != nil || cond != nil {
		t.Fatalf("expected nil fallback for non-categorical query, got %+v err=%v", cond, err)
	}
}
