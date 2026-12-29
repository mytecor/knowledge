package knowledge_test

import (
	"context"
	"math"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
)

func TestSearchOptimizations_PostingsParityUnitConversionsAndStructuralAnd(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("mock-emb", 768)

	balconyVec := unitVec768(0, 1, -1, 0)
	poolVec := unitVec768(1, 1, -1, 0)
	noiseVec := unitVec768(2, 1, -1, 0)

	type docSpec struct {
		id       string
		price    float64
		unit     string
		bedrooms float64
		propType string
		facts    []struct {
			text string
			vec  []float32
		}
	}

	docs := []docSpec{
		{
			id: "d-match", price: 15_600_000, unit: "VND", bedrooms: 2, propType: "Modern Apartment",
			facts: []struct {
				text string
				vec  []float32
			}{{"sunny balcony", balconyVec}},
		},
		{
			id: "d-noisy", price: 650, unit: "USD", bedrooms: 2, propType: "Apartment",
			facts: []struct {
				text string
				vec  []float32
			}{{"sunny balcony", balconyVec}, {"construction noise", noiseVec}},
		},
		{
			id: "d-expensive", price: 1200, unit: "USD", bedrooms: 2, propType: "Apartment",
			facts: []struct {
				text string
				vec  []float32
			}{{"sunny balcony", balconyVec}, {"rooftop pool", poolVec}},
		},
		{
			id: "d-partial", price: 600, unit: "USD", bedrooms: 2, propType: "Apartment",
			facts: []struct {
				text string
				vec  []float32
			}{{"rooftop pool", poolVec}},
		},
	}

	for _, d := range docs {
		price := d.price
		beds := d.bedrooms
		pt := d.propType
		unit := d.unit
		facts := []knowledge.FactInput{
			{FactKey: "price", FactType: knowledge.FactTypeNumber, Polarity: knowledge.PolarityPositive, ValueNum: &price, ValueUnit: &unit},
			{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, Polarity: knowledge.PolarityPositive, ValueNum: &beds},
			{FactKey: "property_type", FactType: knowledge.FactTypeString, Polarity: knowledge.PolarityPositive, ValueText: &pt},
		}
		for _, f := range d.facts {
			txt := f.text
			facts = append(facts, knowledge.FactInput{
				FactKey: "feature", FactType: knowledge.FactTypeStatement, Polarity: knowledge.PolarityPositive, ValueText: &txt,
			})
		}
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:         d.id,
			Source:             "feed-a",
			SourceRevision:     d.id + "-r1",
			DeterministicFacts: facts,
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", d.id, err)
		}
		snap, err := svc.GetDocument(ctx, d.id, nil, false)
		if err != nil {
			t.Fatalf("get %s: %v", d.id, err)
		}
		for _, f := range d.facts {
			for _, sf := range snap.Facts {
				if sf.FactKey == "feature" && sf.ValueText != nil && *sf.ValueText == f.text {
					id := sf.ID
					if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
						TargetKind:     "fact",
						DocumentID:     d.id,
						DocumentFactID: &id,
						Model:          "mock-emb",
						Vector:         f.vec,
					}); err != nil {
						t.Fatalf("upsert emb %s/%s: %v", d.id, f.text, err)
					}
				}
			}
		}
	}

	// 1. UnitConversions + structural AND SQL pushdown + contains pushdown.
	qUnit := knowledge.SearchQuery{
		IDsOnly: true,
		UnitConversions: map[string]map[string]float64{
			"USD": {"VND": 26000},
		},
		Condition: &knowledge.Condition{
			And: []*knowledge.Condition{
				{FactKey: "price", Op: "lte", Value: float64(700), Unit: "USD"},
				{FactKey: "bedrooms", Op: "eq", Value: float64(2)},
				{FactKey: "property_type", Op: "contains", Value: "apartment"},
			},
		},
	}
	resUnit, err := svc.Search(ctx, qUnit)
	if err != nil {
		t.Fatalf("unit conversion search: %v", err)
	}
	if resUnit.FullCount != 3 {
		t.Fatalf("expected 3 docs <= 700 USD (including 15.6M VND = 600 USD), got %d: %+v", resUnit.FullCount, resUnit.Hits)
	}

	// 2. Hybrid query (structural + vector + NOT exclude + partial) parity between
	//    baseline SQL path and in-memory CSR postings index + LRU cache.
	hybridQuery := knowledge.SearchQuery{
		IDsOnly:        true,
		IncludePartial: true,
		NotMode:        knowledge.NotModeExclude,
		UnitConversions: map[string]map[string]float64{
			"USD": {"VND": 26000},
		},
		Condition: &knowledge.Condition{
			And: []*knowledge.Condition{
				{FactKey: "price", Op: "lte", Value: float64(700), Unit: "USD"},
				{FactKey: "bedrooms", Op: "eq", Value: float64(2)},
				{Vector: &knowledge.VectorPredicate{Model: "mock-emb", Vector: balconyVec, MinSimilarity: 0.7}},
				{Not: &knowledge.Condition{Vector: &knowledge.VectorPredicate{Model: "mock-emb", Vector: noiseVec, MinSimilarity: 0.7}}},
			},
		},
	}

	baseline, err := svc.Search(ctx, hybridQuery)
	if err != nil {
		t.Fatalf("baseline hybrid search: %v", err)
	}

	// Enable postings index + int8 vector index + vecTextCache on a second Service over the same pool.
	accelSvc := knowledge.NewService(pool)
	accelSvc.SetEmbeddingConfig("mock-emb", 768)
	accelSvc.EnableVecTextCache(0)
	accelSvc.EnableVectorIndex(ctx)
	if err := accelSvc.EnablePostingsIndex(ctx); err != nil {
		t.Fatalf("enable postings index: %v", err)
	}
	if err := accelSvc.WaitAcceleratorsReady(ctx); err != nil {
		t.Fatalf("wait accelerators ready: %v", err)
	}

	accel, err := accelSvc.Search(ctx, hybridQuery)
	if err != nil {
		t.Fatalf("accelerated hybrid search: %v", err)
	}
	assertSearchResultsEqual(t, "hybrid", baseline, accel)

	// 3. Pure vector tree parity (AND + NOT exclude + partial).
	pureVecQuery := knowledge.SearchQuery{
		IDsOnly:        true,
		IncludePartial: true,
		NotMode:        knowledge.NotModeExclude,
		Condition: &knowledge.Condition{
			And: []*knowledge.Condition{
				{Vector: &knowledge.VectorPredicate{Model: "mock-emb", Vector: balconyVec, MinSimilarity: 0.7}},
				{Not: &knowledge.Condition{Vector: &knowledge.VectorPredicate{Model: "mock-emb", Vector: noiseVec, MinSimilarity: 0.7}}},
			},
		},
	}
	baseVec, err := svc.Search(ctx, pureVecQuery)
	if err != nil {
		t.Fatalf("baseline pure vector search: %v", err)
	}
	accelVec, err := accelSvc.Search(ctx, pureVecQuery)
	if err != nil {
		t.Fatalf("accelerated pure vector search: %v", err)
	}
	assertSearchResultsEqual(t, "pure-vector", baseVec, accelVec)

	// 4. GCOrphanedFactEmbeddings cleans up unreferenced cache entries and keeps active ones intact.
	orphanVec := unitVec768(99, 1, -1, 0)
	if _, err := pool.Exec(ctx, `
		INSERT INTO fact_embedding_cache (model, dims, text_hash, embedding)
		VALUES ('mock-emb', 768, 'orphan-hash-1', $1::text::halfvec)
	`, knowledge.FormatVector(orphanVec)); err != nil {
		t.Fatalf("insert orphan cache row: %v", err)
	}
	deleted, err := accelSvc.GCOrphanedFactEmbeddings(ctx, 100)
	if err != nil {
		t.Fatalf("GCOrphanedFactEmbeddings: %v", err)
	}
	if deleted != 1 {
		t.Fatalf("expected 1 orphaned row deleted, got %d", deleted)
	}
	// Verify search still returns identical results after GC + vector index invalidation.
	postGC, err := accelSvc.Search(ctx, pureVecQuery)
	if err != nil {
		t.Fatalf("post-GC search: %v", err)
	}
	assertSearchResultsEqual(t, "post-gc", baseVec, postGC)
}

func assertSearchResultsEqual(t *testing.T, label string, want, got *knowledge.SearchResult) {
	t.Helper()
	if want.Total != got.Total || want.FullCount != got.FullCount || want.PartialCount != got.PartialCount {
		t.Fatalf("%s counts mismatch: want=(total=%d full=%d partial=%d) got=(total=%d full=%d partial=%d)",
			label, want.Total, want.FullCount, want.PartialCount, got.Total, got.FullCount, got.PartialCount)
	}
	if len(want.Hits) != len(got.Hits) {
		t.Fatalf("%s hits length mismatch: want %d got %d", label, len(want.Hits), len(got.Hits))
	}
	for i := range want.Hits {
		w, g := want.Hits[i], got.Hits[i]
		if w.DocumentID != g.DocumentID || w.State != g.State || w.Partial != g.Partial || w.PositiveMatches != g.PositiveMatches || math.Abs(w.Score-g.Score) > 1e-4 {
			t.Fatalf("%s hit[%d] mismatch: want=%+v got=%+v", label, i, w, g)
		}
	}
}
