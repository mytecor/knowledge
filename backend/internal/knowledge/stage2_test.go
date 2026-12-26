package knowledge_test

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

func unitVec3(x, y, z float32) []float32 {
	n := float32(math.Sqrt(float64(x*x + y*y + z*z)))
	return []float32{x / n, y / n, z / n}
}

func unitVec768(slot int, val float32, slot2 int, val2 float32) []float32 {
	v := make([]float32, 768)
	v[slot] = val
	if slot2 >= 0 && slot2 != slot {
		v[slot2] = val2
	}
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	norm := float32(math.Sqrt(sum))
	for i := range v {
		v[i] /= norm
	}
	return v
}

func TestSearch_DocumentIDsAndMultiSourceScoping(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	docs := []struct {
		id       string
		source   string
		district string
		beds     float64
	}{
		{"d1", "relocateok", "son_tra", 1},
		{"d2", "telegram", "hai_chau", 2},
		{"d3", "relocateok", "ngu_hanh_son", 2},
		{"d4", "chotot", "son_tra", 3},
	}
	for _, d := range docs {
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     d.id,
			Source:         d.source,
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: d.id}},
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "district", FactType: knowledge.FactTypeString, ValueText: strPtr(d.district)},
				{FactKey: "bedrooms", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(d.beds)},
			},
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", d.id, err)
		}
	}

	// Multi-source filter: relocateok + telegram excludes chotot (d4).
	res, err := svc.Search(ctx, knowledge.SearchQuery{
		Sources: []string{"relocateok", "telegram"},
	})
	if err != nil {
		t.Fatalf("multi-source search: %v", err)
	}
	if res.Total != 3 || res.FullCount != 3 {
		t.Fatalf("expected 3 docs across relocateok+telegram, got %+v", res)
	}

	// DocumentIDs scoping combined with op="in".
	res2, err := svc.Search(ctx, knowledge.SearchQuery{
		Sources:     []string{"relocateok", "telegram"},
		DocumentIDs: []string{"d1", "d2"},
		Condition: &knowledge.Condition{
			FactKey: "district",
			Op:      "in",
			Value:   []string{"son_tra", "ngu_hanh_son"},
		},
	})
	if err != nil {
		t.Fatalf("document_ids + in search: %v", err)
	}
	if res2.Total != 1 || res2.Hits[0].DocumentID != "d1" {
		t.Fatalf("expected only d1 (d3 excluded by document_ids, d2 excluded by district), got %+v", res2.Hits)
	}

	// Explicit empty document_ids slice must return 0 hits without scanning DB.
	resEmpty, err := svc.Search(ctx, knowledge.SearchQuery{
		DocumentIDs: []string{},
		Condition:   &knowledge.Condition{FactKey: "bedrooms", Op: "gte", Value: 1},
	})
	if err != nil || resEmpty.Total != 0 || len(resEmpty.Hits) != 0 {
		t.Fatalf("expected 0 hits for empty document_ids, got res=%+v err=%v", resEmpty, err)
	}

	// Numeric op="in" inside NOT (3VL path, non-pushdown).
	resNotIn, err := svc.Search(ctx, knowledge.SearchQuery{
		DocumentIDs: []string{"d1", "d2", "d3", "d4"},
		Condition: &knowledge.Condition{
			Not: &knowledge.Condition{
				FactKey: "bedrooms",
				Op:      "in",
				Value:   []any{float64(1), float64(2)},
			},
		},
	})
	if err != nil {
		t.Fatalf("NOT in search: %v", err)
	}
	if resNotIn.Total != 1 || resNotIn.Hits[0].DocumentID != "d4" {
		t.Fatalf("expected only d4 (bedrooms=3), got %+v", resNotIn.Hits)
	}
}

func TestSearch_FactKeyScopedVectorAndPositiveCandidateNarrowing(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	targetVec := unitVec768(0, 1.0, -1, 0)
	// Slightly lower cosine similarity (~0.95) for our target apartment.
	goodMatchVec := unitVec768(0, 0.95, 1, 0.31)
	// Distractor vector (exact 1.0 cosine) in other documents.
	perfectVec := unitVec768(0, 1.0, -1, 0)

	// Seed 5 expensive distractors with perfect cosine=1.0 under unit.amenity.
	for i := 1; i <= 5; i++ {
		docID := "expensive-" + string(rune('0'+i))
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     docID,
			Source:         "relocateok",
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: docID}},
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "price_usd", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(1500)},
				{FactKey: "unit.amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine")},
			},
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", docID, err)
		}
		snap, _ := svc.GetDocument(ctx, docID, nil, false)
		for _, f := range snap.Facts {
			if f.FactKey == "unit.amenity" {
				if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
					DocumentID: docID, DocumentFactID: &f.ID, Model: "emb-768", Vector: perfectVec,
				}); err != nil {
					t.Fatalf("upsert emb: %v", err)
				}
			}
		}
	}

	// Seed 2 affordable docs:
	// - cheap-unit: washing machine under unit.amenity (cos ~0.95)
	// - cheap-building: washing machine under building.amenity (cos 1.0)
	for _, spec := range []struct {
		id, key string
		vec     []float32
	}{
		{"cheap-unit", "unit.amenity", goodMatchVec},
		{"cheap-building", "building.amenity", perfectVec},
	} {
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     spec.id,
			Source:         "relocateok",
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: spec.id}},
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "price_usd", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(500)},
				{FactKey: spec.key, FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine")},
			},
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", spec.id, err)
		}
		snap, _ := svc.GetDocument(ctx, spec.id, nil, false)
		for _, f := range snap.Facts {
			if f.FactKey == spec.key {
				if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
					DocumentID: spec.id, DocumentFactID: &f.ID, Model: "emb-768", Vector: spec.vec,
				}); err != nil {
					t.Fatalf("upsert emb: %v", err)
				}
			}
		}
	}

	// 1. Two-phase narrowing: price_usd <= 700 narrows candidates BEFORE positive vector search,
	//    so cheap-unit is found even with TopK=1 (despite 5 higher-scoring expensive distractors)!
	//    FactKeyPrefix="unit." excludes cheap-building.
	res, err := svc.Search(ctx, knowledge.SearchQuery{
		IDsOnly: true,
		Limit:   1000, // verifies limit > 500 is accepted
		Condition: &knowledge.Condition{
			And: []*knowledge.Condition{
				{FactKey: "price_usd", Op: "lte", Value: 700},
				{Vector: &knowledge.VectorPredicate{
					Model:         "emb-768",
					Vector:        targetVec,
					FactKeyPrefix: "unit.",
					MinSimilarity: 0.80,
					TopK:          1,
				}},
			},
		},
	})
	if err != nil {
		t.Fatalf("narrowed vector search: %v", err)
	}
	if res.Total != 1 || res.Hits[0].DocumentID != "cheap-unit" {
		t.Fatalf("expected only cheap-unit, got %+v", res.Hits)
	}
	if len(res.Hits[0].Matches) != 0 {
		t.Fatalf("expected empty matches when ids_only=true, got %+v", res.Hits[0].Matches)
	}

	// 2. Global 768d exact threshold scan with FactKeys=["building.amenity"] finds cheap-building
	//    even though 5 other unit.amenity rows have identical cosine=1.0!
	resHNSW, err := svc.Search(ctx, knowledge.SearchQuery{
		Condition: &knowledge.Condition{
			Vector: &knowledge.VectorPredicate{
				Model:         "emb-768",
				Vector:        targetVec,
				FactKeys:      []string{"building.amenity"},
				MinSimilarity: 0.90,
				TopK:          2,
			},
		},
	})
	if err != nil {
		t.Fatalf("exact filtered vector search: %v", err)
	}
	if resHNSW.Total != 1 || resHNSW.Hits[0].DocumentID != "cheap-building" {
		t.Fatalf("expected only cheap-building via filtered exact scan, got %+v", resHNSW.Hits)
	}

	// 3. Global 768d search without document_ids must NOT truncate at the old defaultNLTopK=200
	//    cap: seed 210 distinct stair-like vectors (>200) and verify both positive recall and
	//    NOT exclusion include every single one above MinSimilarity.
	stairAxis := make([]float32, 768)
	stairAxis[3] = 1.0
	for i := 0; i < 210; i++ {
		id := fmt.Sprintf("stair-doc-%03d", i)
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     id,
			Source:         "rentals",
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: id}},
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "unit.layout", FactType: knowledge.FactTypeStatement, ValueText: strPtr(fmt.Sprintf("staircase variant %03d", i))},
			},
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", id, err)
		}
		v := make([]float32, 768)
		// Last document (i=209) has lower similarity (~0.78 >= 0.72) so any top-200 cap cuts it off.
		if i == 209 {
			v[3] = 0.78
			v[4] = float32(math.Sqrt(1.0 - 0.78*0.78))
		} else {
			v[3] = 0.995
			v[10+i] = float32(math.Sqrt(1.0 - 0.995*0.995))
		}
		snap, err := svc.GetDocument(ctx, id, nil, false)
		if err != nil {
			t.Fatalf("get doc %s: %v", id, err)
		}
		for _, f := range snap.Facts {
			if f.FactKey == "unit.layout" {
				if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
					DocumentID: id, DocumentFactID: &f.ID, Model: "emb-768", Vector: v,
				}); err != nil {
					t.Fatalf("upsert emb %s: %v", id, err)
				}
			}
		}
	}
	allStairs, err := svc.Search(ctx, knowledge.SearchQuery{
		Source:  "rentals",
		IDsOnly: true,
		Limit:   500,
		Condition: &knowledge.Condition{
			Vector: &knowledge.VectorPredicate{
				Model:         "emb-768",
				Vector:        stairAxis,
				FactKeys:      []string{"unit.layout"},
				MinSimilarity: 0.72,
			},
		},
	})
	if err != nil {
		t.Fatalf("global unbounded 768d search: %v", err)
	}
	if allStairs.Total != 210 {
		t.Fatalf("expected all 210 stair docs without top-K truncation, got total=%d", allStairs.Total)
	}
	foundTail := false
	for _, h := range allStairs.Hits {
		if h.DocumentID == "stair-doc-209" {
			foundTail = true
			break
		}
	}
	if !foundTail {
		t.Fatalf("expected tail doc stair-doc-209 (sim 0.78 >= 0.72) to be returned beyond 200 closer docs")
	}
}

type stage2MockGLiNER struct {
	calls atomic.Int32
	delay time.Duration
}

func (m *stage2MockGLiNER) ExtractGLiNER(ctx context.Context, text string, schema map[string]any, threshold float64, includeConf, includeSpans bool) (map[string]any, error) {
	m.calls.Add(1)
	if m.delay > 0 {
		select {
		case <-time.After(m.delay):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	// Strip "Filter: " prefix offset cleanly.
	idxOf := func(sub string) map[string]any {
		pos := strings.Index(text, sub)
		if pos < 0 {
			return nil
		}
		start := len([]rune(text[:pos]))
		end := start + len([]rune(sub))
		return map[string]any{"text": sub, "start": start, "end": end, "confidence": 0.95}
	}
	wanted := []any{}
	excluded := []any{}
	if s := idxOf("washing machine"); s != nil {
		wanted = append(wanted, s)
	}
	if s := idxOf("air conditioner"); s != nil {
		wanted = append(wanted, s)
	}
	if s := idxOf("stairs"); s != nil {
		excluded = append(excluded, s)
	}
	return map[string]any{
		"entities": map[string]any{
			"wanted condition":   wanted,
			"excluded condition": excluded,
		},
	}, nil
}

type stage2MockEmbedder struct {
	calls atomic.Int32
}

func (m *stage2MockEmbedder) CreateEmbeddings(ctx context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
	m.calls.Add(1)
	out := make([][]float32, len(req.Input))
	for i, txt := range req.Input {
		l := strings.ToLower(txt)
		switch {
		case strings.Contains(l, "washing machine"):
			out[i] = unitVec3(1, 0, 0)
		case strings.Contains(l, "air conditioner"):
			out[i] = unitVec3(0, 1, 0)
		case strings.Contains(l, "stairs"):
			out[i] = unitVec3(0, 0, 1)
		default:
			out[i] = unitVec3(0.577, 0.577, 0.577)
		}
	}
	return out, nil
}

func TestSearch_EvidenceProvenanceNegativeThresholdAndIncludePartial(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	gliner := &stage2MockGLiNER{}
	embedder := &stage2MockEmbedder{}
	svc.SetEmbeddingConfig("mock-emb-3d", 3)
	svc.SetSearchPipeline(knowledge.NewGLiNERQueryParser(gliner, 0.25), embedder)

	seedApt := func(id string, price float64, photoRef string, hasWasher, hasAC bool, stairsVec []float32) {
		t.Helper()
		contents := []knowledge.ContentInput{
			{ContentHash: "txt-" + id, Kind: knowledge.ContentKindText, Role: "description", TextBody: "split AC in bedroom"},
		}
		if photoRef != "" {
			contents = append(contents, knowledge.ContentInput{
				ContentHash: "img-" + id, Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: photoRef,
			})
		}
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     id,
			Source:         "relocateok",
			SourceRevision: "r1",
			Contents:       contents,
			DeterministicFacts: []knowledge.FactInput{
				{FactKey: "price_usd", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(price)},
			},
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", id, err)
		}
		if hasWasher {
			_, err := svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
				ContentHash: "img-" + id, ProfileName: "rentals.photo", ProfileVersion: 1, DocumentID: id,
				Facts: []knowledge.FactInput{
					{FactKey: "unit.amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine"), Excerpt: "front-load washer"},
				},
			})
			if err != nil {
				t.Fatalf("apply washer %s: %v", id, err)
			}
		}
		if hasAC {
			_, err := svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
				ContentHash: "txt-" + id, ProfileName: "rentals.text", ProfileVersion: 1, DocumentID: id,
				Facts: []knowledge.FactInput{
					{FactKey: "unit.amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("air conditioner"), Excerpt: "split AC in bedroom"},
				},
			})
			if err != nil {
				t.Fatalf("apply ac %s: %v", id, err)
			}
		}
		if len(stairsVec) > 0 {
			_, err := svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
				ContentHash: "img-" + id, ProfileName: "rentals.photo", ProfileVersion: 1, DocumentID: id,
				Facts: []knowledge.FactInput{
					{FactKey: "unit.layout", FactType: knowledge.FactTypeStatement, ValueText: strPtr("internal stairs")},
				},
			})
			if err != nil {
				t.Fatalf("apply stairs %s: %v", id, err)
			}
		}
		snap, err := svc.GetDocument(ctx, id, nil, false)
		if err != nil {
			t.Fatalf("get %s: %v", id, err)
		}
		for _, f := range snap.Facts {
			if f.ValueText == nil {
				continue
			}
			var vec []float32
			switch *f.ValueText {
			case "washing machine":
				vec = unitVec3(1, 0, 0)
			case "air conditioner":
				vec = unitVec3(0, 1, 0)
			case "internal stairs":
				vec = stairsVec
			default:
				continue
			}
			if err := svc.UpsertEmbedding(ctx, knowledge.EmbeddingInput{
				DocumentID: id, DocumentFactID: &f.ID, Model: "mock-emb-3d", Vector: vec,
			}); err != nil {
				t.Fatalf("upsert emb %s/%s: %v", id, *f.ValueText, err)
			}
		}
	}

	// stairs vector with cosine ~0.92 against unitVec3(0, 0, 1)
	stairsSim92 := unitVec3(0.39, 0, 0.92)

	seedApt("apt-full", 500, "https://cdn/full.jpg", true, true, nil)
	seedApt("apt-partial", 500, "https://cdn/partial.jpg", true, false, nil)
	seedApt("apt-stairs", 500, "https://cdn/stairs.jpg", true, true, stairsSim92)
	seedApt("apt-zero-sem", 500, "https://cdn/zero.jpg", false, false, nil)
	seedApt("apt-expensive", 950, "https://cdn/exp.jpg", true, true, nil)

	// Query with structural filter price_usd <= 700, include_partial=true, min_similarity=0.70, negative_similarity=0.85.
	res, err := svc.Search(ctx, knowledge.SearchQuery{
		Query:              "washing machine and air conditioner, without stairs",
		Condition:          &knowledge.Condition{FactKey: "price_usd", Op: "lte", Value: 700},
		IncludePartial:     true,
		MinSimilarity:      0.70,
		NegativeSimilarity: 0.85,
	})
	if err != nil {
		t.Fatalf("search partial: %v", err)
	}
	if res.FullCount != 1 || res.PartialCount != 1 || res.Total != 2 {
		t.Fatalf("expected full=1 partial=1 total=2, got full=%d partial=%d total=%d hits=%+v",
			res.FullCount, res.PartialCount, res.Total, res.Hits)
	}
	if res.Hits[0].DocumentID != "apt-full" || res.Hits[0].Partial {
		t.Fatalf("expected apt-full first as full match, got %+v", res.Hits[0])
	}
	if res.Hits[1].DocumentID != "apt-partial" || !res.Hits[1].Partial || res.Hits[1].PositiveMatches != 1 {
		t.Fatalf("expected apt-partial second as partial match (positive_matches=1), got %+v", res.Hits[1])
	}

	// Verify enriched MatchedEvidence provenance (photo media_ref + text excerpt)!
	foundPhotoProv, foundTextProv := false, false
	for _, m := range res.Hits[0].Matches {
		if m.ValueText == "washing machine" && m.ContentKind == "image" && m.MediaRef == "https://cdn/full.jpg" && m.ContentHash == "img-apt-full" {
			foundPhotoProv = true
		}
		if m.ValueText == "air conditioner" && m.ContentKind == "text" && m.Excerpt == "split AC in bedroom" && m.ContentHash == "txt-apt-full" {
			foundTextProv = true
		}
	}
	if !foundPhotoProv || !foundTextProv {
		t.Fatalf("expected enriched photo & text provenance in matches, got %+v", res.Hits[0].Matches)
	}

	// Raising negative_similarity above 0.92 (to 0.97) stops excluding apt-stairs.
	resHigherNeg, err := svc.Search(ctx, knowledge.SearchQuery{
		Query:              "washing machine and air conditioner, without stairs",
		Condition:          &knowledge.Condition{FactKey: "price_usd", Op: "lte", Value: 700},
		MinSimilarity:      0.70,
		NegativeSimilarity: 0.97,
	})
	if err != nil {
		t.Fatalf("search higher neg threshold: %v", err)
	}
	if resHigherNeg.FullCount != 2 {
		t.Fatalf("expected 2 full matches when negative_similarity=0.97 > 0.92, got %+v", resHigherNeg.Hits)
	}

	// OR branch isolation with include_partial: violated branch (washing_machine AND NOT stairs)
	// must NOT leak positiveMatches into a sibling unknown branch!
	resOrIso, err := svc.Search(ctx, knowledge.SearchQuery{
		DocumentIDs:    []string{"apt-stairs"},
		IncludePartial: true,
		NotMode:        knowledge.NotModeExclude,
		Condition: &knowledge.Condition{
			Or: []*knowledge.Condition{
				{And: []*knowledge.Condition{
					{Vector: &knowledge.VectorPredicate{Model: "mock-emb-3d", Vector: unitVec3(1, 0, 0), MinSimilarity: 0.70}},
					{Not: &knowledge.Condition{Vector: &knowledge.VectorPredicate{Model: "mock-emb-3d", Vector: unitVec3(0, 0, 1), MinSimilarity: 0.85}}},
				}},
				{And: []*knowledge.Condition{
					{FactKey: "balcony", Op: "eq", Value: true},
				}},
			},
		},
	})
	if err != nil {
		t.Fatalf("or branch isolation search: %v", err)
	}
	if resOrIso.Total != 0 {
		t.Fatalf("expected 0 hits when violated OR branch cannot lend partial matches, got %+v", resOrIso.Hits)
	}
}

func TestSearch_PersistentParserCacheAndSingleflight(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	gliner := &stage2MockGLiNER{delay: 40 * time.Millisecond}
	embedder := &stage2MockEmbedder{}
	svc.SetEmbeddingConfig("mock-emb-3d", 3)
	svc.SetSearchPipeline(knowledge.NewGLiNERQueryParser(gliner, 0.25), embedder)

	// 1. Fire 8 concurrent identical searches -> singleflight coalesces to 1 GLiNER + 1 embedder call.
	const concurrency = 8
	var wg sync.WaitGroup
	errs := make([]error, concurrency)
	for i := 0; i < concurrency; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			_, errs[idx] = svc.Search(ctx, knowledge.SearchQuery{
				Query: "washing machine and air conditioner, without stairs",
			})
		}(i)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("concurrent search %d failed: %v", i, err)
		}
	}
	if got := gliner.calls.Load(); got != 1 {
		t.Fatalf("expected singleflight to invoke GLiNER exactly 1 time, got %d", got)
	}
	if got := embedder.calls.Load(); got != 1 {
		t.Fatalf("expected singleflight to invoke embedder exactly 1 time, got %d", got)
	}

	// 2. Cold restart simulation: fresh Service + fresh GLiNERQueryParser (empty in-memory LRU)
	//    against the same PostgreSQL database -> 0 GLiNER calls and 0 embedder calls!
	gliner2 := &stage2MockGLiNER{}
	embedder2 := &stage2MockEmbedder{}
	svc2 := knowledge.NewService(pool)
	svc2.SetEmbeddingConfig("mock-emb-3d", 3)
	svc2.SetSearchPipeline(knowledge.NewGLiNERQueryParser(gliner2, 0.25), embedder2)

	res, err := svc2.Search(ctx, knowledge.SearchQuery{
		Query: "washing machine and air conditioner, without stairs",
	})
	if err != nil {
		t.Fatalf("cold restart search: %v", err)
	}
	if res.ParsedQuery == nil {
		t.Fatalf("expected parsed_query restored from query_parser_cache")
	}
	if got := gliner2.calls.Load(); got != 0 {
		t.Fatalf("expected 0 GLiNER calls on persistent cache hit, got %d", got)
	}
	if got := embedder2.calls.Load(); got != 0 {
		t.Fatalf("expected 0 embedder calls on persistent cache hit, got %d", got)
	}
}
