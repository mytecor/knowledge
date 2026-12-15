package searchcore

import (
	"testing"
	"time"
)

func testStr(s string) *string   { return &s }
func testNum(n float64) *float64 { return &n }

func TestPercolator_SemanticAndTypedSubscriptions(t *testing.T) {
	p := NewPercolator()

	balconyVec := []float32{1, 0, 0}
	stairsVec := []float32{0, 1, 0}
	poolVec := []float32{0, 0, 1}

	if err := p.Upsert(Subscription{
		ID:      "sub-balcony-no-stairs",
		Sources: []string{"feed-a"},
		NotMode: NotModeExclude,
		Condition: &Condition{
			And: []*Condition{
				{Vector: &VectorPredicate{Model: "emb", FactKeyPrefix: "fact:", Vector: balconyVec, MinSimilarity: 0.8}},
				{Not: &Condition{Vector: &VectorPredicate{Model: "emb", FactKeyPrefix: "fact:", Vector: stairsVec, MinSimilarity: 0.8}}},
			},
		},
	}); err != nil {
		t.Fatalf("upsert sub 1: %v", err)
	}

	if err := p.Upsert(Subscription{
		ID:             "sub-balcony-and-pool-partial",
		IncludePartial: true,
		Condition: &Condition{
			And: []*Condition{
				{Vector: &VectorPredicate{Model: "emb", FactKeyPrefix: "fact:", Vector: balconyVec, MinSimilarity: 0.8}},
				{Vector: &VectorPredicate{Model: "emb", FactKeyPrefix: "fact:", Vector: poolVec, MinSimilarity: 0.8}},
			},
		},
	}); err != nil {
		t.Fatalf("upsert sub 2: %v", err)
	}

	if err := p.Upsert(Subscription{
		ID: "sub-cheap",
		Condition: &Condition{
			FactKey: "price",
			Op:      "lte",
			Value:   float64(1000),
		},
	}); err != nil {
		t.Fatalf("upsert sub 3: %v", err)
	}

	vectors := map[string][]float32{
		EmbeddingVectorKey("emb", 3, "h-balcony"): balconyVec,
		EmbeddingVectorKey("emb", 3, "h-stairs"):  stairsVec,
	}

	// Doc 1: has balcony, price 800, no stairs -> matches sub-balcony-no-stairs (full), sub-cheap (full), and sub-balcony-and-pool-partial (partial).
	doc1 := DocumentSnapshot{
		DocumentID: "doc-1",
		Source:     "feed-a",
		Facts: []FactView{
			{
				ID: 1, FactKey: "fact:feature", Polarity: Polarity("positive"), ValueText: testStr("sunny balcony"),
				Embeddings: []FactEmbeddingRef{{Model: "emb", Dims: 3, TextHash: "h-balcony"}},
			},
			{ID: 2, FactKey: "price", Polarity: Polarity("positive"), ValueNum: testNum(800)},
		},
	}
	got := p.MatchDocument(doc1, vectors)
	if len(got) != 3 {
		t.Fatalf("expected 3 matches for doc-1, got %d: %+v", len(got), got)
	}
	if got[0].SubscriptionID != "sub-balcony-and-pool-partial" || !got[0].Partial {
		t.Fatalf("expected partial match on sub-balcony-and-pool-partial, got %+v", got[0])
	}
	if got[1].SubscriptionID != "sub-balcony-no-stairs" || got[1].Partial {
		t.Fatalf("expected full match on sub-balcony-no-stairs, got %+v", got[1])
	}
	if got[2].SubscriptionID != "sub-cheap" || got[2].Partial {
		t.Fatalf("expected full match on sub-cheap, got %+v", got[2])
	}

	// Doc 2: has balcony AND stairs -> excluded from sub-balcony-no-stairs!
	doc2 := DocumentSnapshot{
		DocumentID: "doc-2",
		Source:     "feed-a",
		Facts: []FactView{
			{
				ID: 3, FactKey: "fact:feature", Polarity: Polarity("positive"), ValueText: testStr("balcony"),
				Embeddings: []FactEmbeddingRef{{Model: "emb", Dims: 3, TextHash: "h-balcony"}},
			},
			{
				ID: 4, FactKey: "fact:feature", Polarity: Polarity("positive"), ValueText: testStr("steep stairs"),
				Embeddings: []FactEmbeddingRef{{Model: "emb", Dims: 3, TextHash: "h-stairs"}},
			},
		},
	}
	got2 := p.MatchDocument(doc2, vectors)
	for _, m := range got2 {
		if m.SubscriptionID == "sub-balcony-no-stairs" {
			t.Fatalf("doc-2 with stairs must not match sub-balcony-no-stairs: %+v", m)
		}
	}

	// Deleted doc matches nothing.
	now := time.Now()
	doc1.DeletedAt = &now
	if deletedMatches := p.MatchDocument(doc1, vectors); len(deletedMatches) != 0 {
		t.Fatalf("expected 0 matches for deleted doc, got %+v", deletedMatches)
	}
}
