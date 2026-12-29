package knowledge_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5/pgtype"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

func TestParseProfileConfig_ExtractorValidationAndDefault(t *testing.T) {
	cfg, err := knowledge.ParseProfileConfig(json.RawMessage(`{}`))
	if err != nil {
		t.Fatalf("ParseProfileConfig empty: %v", err)
	}
	if got := cfg.NormalizedExtractor(); got != knowledge.ExtractorLLM {
		t.Fatalf("expected default extractor %q, got %q", knowledge.ExtractorLLM, got)
	}

	if _, err := knowledge.ParseProfileConfig(json.RawMessage(`{"extractor":"unknown"}`)); !errors.Is(err, knowledge.ErrInvalidInput) {
		t.Fatalf("expected ErrInvalidInput for unknown extractor, got %v", err)
	}
}

func TestExtractJSONRules_TypedArraysAndUnitPath(t *testing.T) {
	payload := json.RawMessage(`{
		"price": {"amount": 42000, "currency": "THB"},
		"available": true,
		"amenities": ["pool", "gym"],
		"meta": {"floor": 5, "view": "sea"}
	}`)

	rules := []knowledge.JSONRule{
		{Path: "price.amount", FactKey: "price", FactType: knowledge.FactTypeNumber, UnitPath: "price.currency"},
		{Path: "available", FactKey: "available", FactType: knowledge.FactTypeBool},
		{Path: "amenities[*]", FactKey: "amenity", FactType: knowledge.FactTypeString},
		{Path: "meta", FactKey: "meta_json", FactType: knowledge.FactTypeJSON},
		{Path: "missing.field", FactKey: "should_skip", FactType: knowledge.FactTypeString},
	}

	facts, err := knowledge.ExtractJSONRules(payload, rules)
	if err != nil {
		t.Fatalf("ExtractJSONRules: %v", err)
	}
	if len(facts) != 5 {
		t.Fatalf("expected 5 facts, got %d: %+v", len(facts), facts)
	}

	byKey := make(map[string][]knowledge.FactInput)
	for _, f := range facts {
		byKey[f.FactKey] = append(byKey[f.FactKey], f)
	}
	if byKey["price"][0].ValueNum == nil || *byKey["price"][0].ValueNum != 42000 || byKey["price"][0].ValueUnit == nil || *byKey["price"][0].ValueUnit != "THB" {
		t.Fatalf("unexpected price fact: %+v", byKey["price"][0])
	}
	if byKey["available"][0].ValueBool == nil || !*byKey["available"][0].ValueBool {
		t.Fatalf("unexpected available fact: %+v", byKey["available"][0])
	}
	if len(byKey["amenity"]) != 2 {
		t.Fatalf("expected 2 amenity facts, got %+v", byKey["amenity"])
	}
	if len(byKey["meta_json"]) != 1 || len(byKey["meta_json"][0].ValueJSON) == 0 {
		t.Fatalf("expected json fact, got %+v", byKey["meta_json"])
	}
}

func TestParseCanonicalFactsOutput_AllTypesAndMarkdownFence(t *testing.T) {
	raw := "```json\n" + `{
		"facts": [
			{"fact_key": "pets_allowed", "fact_type": "bool", "polarity": "negative", "value_bool": true, "confidence": 0.92, "excerpt": "no pets"},
			{"fact_key": "price", "fact_type": "number", "polarity": "positive", "value_num": 1500, "value_unit": "USD"},
			{"fact_key": "tags", "fact_type": "json", "polarity": "positive", "value_json": ["modern", "renovated"]}
		]
	}` + "\n```"

	facts, err := knowledge.ParseCanonicalFactsOutput(raw, knowledge.ExtractorVLM)
	if err != nil {
		t.Fatalf("ParseCanonicalFactsOutput: %v", err)
	}
	if len(facts) != 3 {
		t.Fatalf("expected 3 facts, got %d", len(facts))
	}
	if facts[0].Polarity != knowledge.PolarityNegative || facts[0].Extractor != knowledge.ExtractorVLM || facts[0].Excerpt != "no pets" {
		t.Fatalf("unexpected first fact: %+v", facts[0])
	}
	if facts[1].ValueNum == nil || *facts[1].ValueNum != 1500 || facts[1].ValueUnit == nil || *facts[1].ValueUnit != "USD" {
		t.Fatalf("unexpected second fact: %+v", facts[1])
	}
	if string(facts[2].ValueJSON) != `["modern", "renovated"]` && string(facts[2].ValueJSON) != `["modern","renovated"]` {
		t.Fatalf("unexpected third fact json: %s", string(facts[2].ValueJSON))
	}
}

func TestIngestRevision_JSONRulesSyncAndZeroFactCache(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// 1. Register deterministic json_rules profile
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "listing_json",
		Version:     1,
		ContentKind: "json",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "json_rules",
			"rules": [
				{"path": "bedrooms", "fact_key": "bedrooms", "fact_type": "number"},
				{"path": "amenities[*]", "fact_key": "amenity", "fact_type": "string"}
			]
		}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile json_rules: %v", err)
	}

	// 2. Register LLM profile for text to test 0-fact caching
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "text_llm",
		Version:     1,
		ContentKind: "text",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"llm","model":"gpt-4o-mini"}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile text_llm: %v", err)
	}

	// Ingest JSON + text document -> json_rules runs synchronously (0 jobs for json), text_llm enqueues 1 job.
	res1, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-json-1",
		Source:         "scraper",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{Kind: knowledge.ContentKindJSON, JSONBody: json.RawMessage(`{"bedrooms":3,"amenities":["pool","sauna"]}`)},
			{Kind: knowledge.ContentKindText, TextBody: "empty irrelevant text"},
		},
	})
	if err != nil {
		t.Fatalf("IngestRevision doc-json-1: %v", err)
	}
	if res1.EnqueuedJobCount != 1 {
		t.Fatalf("expected 1 enqueued job (only text_llm, not json_rules), got %d", res1.EnqueuedJobCount)
	}

	snap, err := svc.GetDocument(ctx, "doc-json-1", nil, false)
	if err != nil {
		t.Fatalf("GetDocument: %v", err)
	}
	if len(snap.Facts) != 3 {
		t.Fatalf("expected 3 immediate json_rules facts, got %d: %+v", len(snap.Facts), snap.Facts)
	}

	// Apply 0-fact extraction for the text content_hash.
	var textHash string
	for _, c := range snap.Contents {
		if c.Kind == knowledge.ContentKindText {
			textHash = c.ContentHash
		}
	}
	if _, err := svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    textHash,
		ProfileName:    "text_llm",
		ProfileVersion: 1,
		DocumentID:     "doc-json-1",
		Facts:          []knowledge.FactInput{},
	}); err != nil {
		t.Fatalf("ApplyContentExtraction 0 facts: %v", err)
	}

	// Second document with identical text must NOT re-enqueue text_llm because 0-fact extraction is cached!
	res2, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-json-2",
		Source:         "scraper",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{Kind: knowledge.ContentKindText, TextBody: "empty irrelevant text"},
		},
	})
	if err != nil {
		t.Fatalf("IngestRevision doc-json-2: %v", err)
	}
	if res2.EnqueuedJobCount != 0 {
		t.Fatalf("expected 0 enqueued jobs due to 0-fact extraction cache, got %d", res2.EnqueuedJobCount)
	}
}

func TestSyncWorker_LLMAndVLMInlineImage(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Serve a mock image + mock OpenAI-compatible gateway.
	var gotModels []string
	var sawImageDataURI bool
	gateway := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/room.jpg" {
			w.Header().Set("Content-Type", "image/jpeg")
			_, _ = w.Write([]byte("\xff\xd8\xfffake-jpeg"))
			return
		}
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Fatalf("decode gateway req: %v", err)
		}
		model, _ := req["model"].(string)
		gotModels = append(gotModels, model)

		rawReq, _ := json.Marshal(req)
		if strings.Contains(string(rawReq), "data:image/jpeg;base64,") {
			sawImageDataURI = true
		}

		var content string
		if model == "vision-model" {
			content = `{"facts":[{"fact_key":"has_balcony","fact_type":"bool","polarity":"positive","value_bool":true,"confidence":0.95}]}`
		} else {
			content = `{"facts":[{"fact_key":"district","fact_type":"string","polarity":"positive","value_text":"Rawai","confidence":0.9}]}`
		}
		resp := map[string]any{
			"id": "chat-1",
			"choices": []map[string]any{
				{"index": 0, "message": map[string]any{"role": "assistant", "content": content}},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer gateway.Close()

	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "text_extractor",
		Version:     1,
		ContentKind: "text",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"llm","model":"text-model","response_format":"json_object"}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile text_extractor: %v", err)
	}
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "photo_extractor",
		Version:     1,
		ContentKind: "image",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"vlm","model":"vision-model","inline_image":true}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile photo_extractor: %v", err)
	}

	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-multi-1",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{Kind: knowledge.ContentKindText, TextBody: "Nice villa in Rawai"},
			{Kind: knowledge.ContentKindImage, MediaRef: gateway.URL + "/room.jpg", MimeType: "image/jpeg"},
		},
	})
	if err != nil {
		t.Fatalf("IngestRevision: %v", err)
	}

	client := llmclient.NewClient(llmclient.Config{BaseURL: gateway.URL, Model: "fallback-model"})
	worker := knowledge.NewExtractionWorker(svc, client, nil)
	for i := 0; i < 2; i++ {
		processed, err := worker.ProcessOne(ctx)
		if err != nil || !processed {
			t.Fatalf("ProcessOne %d: processed=%v err=%v", i, processed, err)
		}
	}

	if !sawImageDataURI {
		t.Fatalf("expected VLM request to contain inlined data:image/jpeg;base64 URI")
	}
	if len(gotModels) != 2 {
		t.Fatalf("expected 2 model calls, got %v", gotModels)
	}

	snap, err := svc.GetDocument(ctx, "doc-multi-1", nil, false)
	if err != nil {
		t.Fatalf("GetDocument: %v", err)
	}
	if len(snap.Facts) != 2 {
		t.Fatalf("expected 2 extracted facts (llm + vlm), got %d: %+v", len(snap.Facts), snap.Facts)
	}
}

func TestProfileBackfill_ZeroDowntimeVersionReplacement(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Register v1 profile and ingest a document.
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "prop_facts",
		Version:     1,
		ContentKind: "text",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"llm","model":"llm-v1"}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile v1: %v", err)
	}
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-bf-1",
		Source:         "web",
		SourceRevision: "r1",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "2br condo with old_tag"}},
	})
	if err != nil {
		t.Fatalf("IngestRevision: %v", err)
	}

	// Mock gateway returns v1 facts first, then v2 facts.
	gateway := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		var content string
		if req["model"] == "llm-v1" {
			content = `{"facts":[{"fact_key":"old_tag","fact_type":"string","polarity":"positive","value_text":"legacy"},{"fact_key":"bedrooms","fact_type":"number","polarity":"positive","value_num":2}]}`
		} else {
			content = `{"facts":[{"fact_key":"bedrooms","fact_type":"number","polarity":"positive","value_num":2},{"fact_key":"new_tag","fact_type":"string","polarity":"positive","value_text":"upgraded"}]}`
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "c",
			"choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": content}}},
		})
	}))
	defer gateway.Close()

	client := llmclient.NewClient(llmclient.Config{BaseURL: gateway.URL})
	worker := knowledge.NewExtractionWorker(svc, client, nil)
	if processed, err := worker.ProcessOne(ctx); err != nil || !processed {
		t.Fatalf("ProcessOne v1: processed=%v err=%v", processed, err)
	}

	// Register v2 and deactivate v1: v1 facts MUST remain active (zero downtime!).
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "prop_facts",
		Version:     1,
		ContentKind: "text",
		Active:      false,
		Config:      json.RawMessage(`{"extractor":"llm","model":"llm-v1"}`),
	})
	if err != nil {
		t.Fatalf("deactivate v1: %v", err)
	}
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "prop_facts",
		Version:     2,
		ContentKind: "text",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"llm","model":"llm-v2"}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile v2: %v", err)
	}

	snapBefore, err := svc.GetDocument(ctx, "doc-bf-1", nil, false)
	if err != nil {
		t.Fatalf("GetDocument before backfill: %v", err)
	}
	if len(snapBefore.Facts) != 2 {
		t.Fatalf("expected 2 v1 facts still active before v2 completes, got %d", len(snapBefore.Facts))
	}

	// Trigger explicit backfill for v2.
	bfRes, err := svc.BackfillProfile(ctx, "prop_facts", 2, knowledge.BackfillProfileRequest{Source: "web"})
	if err != nil {
		t.Fatalf("BackfillProfile: %v", err)
	}
	if bfRes.MatchedTargets != 1 || bfRes.EnqueuedCount != 1 {
		t.Fatalf("unexpected backfill result: %+v", bfRes)
	}

	// Worker processes v2 -> old_tag (only in v1) is closed, bedrooms stays active, new_tag is added.
	if processed, err := worker.ProcessOne(ctx); err != nil || !processed {
		t.Fatalf("ProcessOne v2: processed=%v err=%v", processed, err)
	}

	snapAfter, err := svc.GetDocument(ctx, "doc-bf-1", nil, false)
	if err != nil {
		t.Fatalf("GetDocument after backfill: %v", err)
	}
	activeKeys := make(map[string]bool)
	for _, f := range snapAfter.Facts {
		activeKeys[f.FactKey] = true
	}
	if activeKeys["old_tag"] {
		t.Fatalf("expected old_tag from v1 to be invalidated after v2 applied")
	}
	if !activeKeys["bedrooms"] || !activeKeys["new_tag"] {
		t.Fatalf("expected bedrooms and new_tag active, got %+v", activeKeys)
	}

	// Check history preserves closed old_tag with invalidated_reason = profile_superseded.
	snapHist, err := svc.GetDocument(ctx, "doc-bf-1", nil, true)
	if err != nil {
		t.Fatalf("GetDocument history: %v", err)
	}
	foundClosedOldTag := false
	for _, f := range snapHist.Facts {
		if f.FactKey == "old_tag" && f.ValidTo != nil && f.InvalidatedReason != nil && *f.InvalidatedReason == "profile_superseded" {
			foundClosedOldTag = true
		}
	}
	if !foundClosedOldTag {
		t.Fatalf("expected closed old_tag with profile_superseded in history: %+v", snapHist.Facts)
	}
}

type fakeLLMAndJSONBatchClient struct {
	prepareCalls int
	uploaded     []llmclient.BatchRequestLine
	outputLines  []llmclient.BatchOutputLine
}

func (f *fakeLLMAndJSONBatchClient) PrepareBatch(_ context.Context, model string) (llmclient.PreparedBatch, error) {
	f.prepareCalls++
	return llmclient.PreparedBatch{ID: "batch_llm_1", Model: model}, nil
}

func (f *fakeLLMAndJSONBatchClient) UploadBatchFile(_ context.Context, _ string, lines []llmclient.BatchRequestLine) (string, error) {
	f.uploaded = append(f.uploaded, lines...)
	return "file_in_1", nil
}

func (f *fakeLLMAndJSONBatchClient) CreateBatch(_ context.Context, _, _, _ string) (llmclient.BatchStatus, error) {
	return llmclient.BatchStatus{ID: "batch_llm_1", Status: "completed", OutputFileID: "file_out_1"}, nil
}

func (f *fakeLLMAndJSONBatchClient) GetBatch(_ context.Context, id string) (llmclient.BatchStatus, error) {
	return llmclient.BatchStatus{}, &llmclient.APIError{StatusCode: http.StatusNotFound, Message: "not found"}
}

func (f *fakeLLMAndJSONBatchClient) DownloadBatchOutput(_ context.Context, _ string) ([]llmclient.BatchOutputLine, error) {
	return f.outputLines, nil
}

func TestBatchWorker_LLMCanonicalAndLocalJSONRulesBackfill(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Ingest doc before profiles exist.
	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-batch-1",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{Kind: knowledge.ContentKindJSON, JSONBody: json.RawMessage(`{"rooms":4}`)},
			{Kind: knowledge.ContentKindText, TextBody: "Quiet neighborhood, no smoking"},
		},
	})
	if err != nil {
		t.Fatalf("IngestRevision: %v", err)
	}

	// Register json_rules + llm profiles and trigger backfill for both.
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "jr_prof",
		Version:     1,
		ContentKind: "json",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"json_rules","rules":[{"path":"rooms","fact_key":"rooms","fact_type":"number"}]}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile jr_prof: %v", err)
	}
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "llm_prof",
		Version:     1,
		ContentKind: "text",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"llm","model":"qwen-72b"}`),
	})
	if err != nil {
		t.Fatalf("UpsertProfile llm_prof: %v", err)
	}

	if _, err := svc.BackfillProfile(ctx, "jr_prof", 1, knowledge.BackfillProfileRequest{}); err != nil {
		t.Fatalf("BackfillProfile jr_prof: %v", err)
	}
	if _, err := svc.BackfillProfile(ctx, "llm_prof", 1, knowledge.BackfillProfileRequest{}); err != nil {
		t.Fatalf("BackfillProfile llm_prof: %v", err)
	}

	fakeClient := &fakeLLMAndJSONBatchClient{
		outputLines: []llmclient.BatchOutputLine{
			{
				CustomID:   "1",
				StatusCode: 200,
				Content:    `{"facts":[{"fact_key":"smoking_allowed","fact_type":"bool","polarity":"negative","value_bool":true,"confidence":0.99}]}`,
			},
		},
	}
	bw := knowledge.NewBatchExtractionWorker(svc, fakeClient, nil, knowledge.BatchWorkerConfig{MaxBatchSize: 10})
	created, err := bw.CollectOnce(ctx)
	if err != nil {
		t.Fatalf("CollectOnce: %v", err)
	}
	// Only llm_prof should create a remote batch; jr_prof runs locally.
	if created != 1 || fakeClient.prepareCalls != 1 {
		t.Fatalf("expected 1 remote batch (llm_prof only), got created=%d prepareCalls=%d", created, fakeClient.prepareCalls)
	}

	snap, err := svc.GetDocument(ctx, "doc-batch-1", nil, false)
	if err != nil {
		t.Fatalf("GetDocument: %v", err)
	}
	if len(snap.Facts) != 2 {
		t.Fatalf("expected 2 facts (rooms from local json_rules + smoking_allowed from batch llm), got %d: %+v", len(snap.Facts), snap.Facts)
	}
}

func TestBuildExtractionRequestBody_MediaSHA256Ref(t *testing.T) {
	const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	const mediaRef = "media://sha256/" + sha

	mediaSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/media/"+sha+"/presign":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"url":"https://s3.example.test/fresh-presigned"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/v1/media/"+sha:
			w.Header().Set("Content-Type", "image/jpeg")
			_, _ = w.Write([]byte{0xFF, 0xD8, 0xFF, 0xD9})
		default:
			http.NotFound(w, r)
		}
	}))
	defer mediaSrv.Close()

	client := llmclient.NewClient(llmclient.Config{MediaBaseURL: mediaSrv.URL})
	content := db.Content{
		ContentHash: "sha256:" + sha,
		Kind:        string(knowledge.ContentKindImage),
		MimeType:    "image/jpeg",
		MediaRef:    pgtype.Text{String: mediaRef, Valid: true},
	}

	// URL / batch mode: resolves via /presign.
	body, skip, err := knowledge.BuildExtractionRequestBody(context.Background(), knowledge.ProfileConfig{
		Extractor:   knowledge.ExtractorVLM,
		Model:       "vision-model",
		InlineImage: false,
	}, "", content, client)
	if err != nil || skip {
		t.Fatalf("BuildExtractionRequestBody presign: skip=%v err=%v", skip, err)
	}
	raw, _ := json.Marshal(body)
	if !strings.Contains(string(raw), "https://s3.example.test/fresh-presigned") {
		t.Fatalf("expected presigned URL in VLM body, got %s", raw)
	}

	// Inline mode: resolves via GET /v1/media/{sha} -> base64 data URI.
	bodyInline, skip, err := knowledge.BuildExtractionRequestBody(context.Background(), knowledge.ProfileConfig{
		Extractor:   knowledge.ExtractorVLM,
		Model:       "vision-model",
		InlineImage: true,
	}, "", content, client)
	if err != nil || skip {
		t.Fatalf("BuildExtractionRequestBody inline: skip=%v err=%v", skip, err)
	}
	rawInline, _ := json.Marshal(bodyInline)
	if !strings.Contains(string(rawInline), "data:image/jpeg;base64,") {
		t.Fatalf("expected data URI in VLM body, got %s", rawInline)
	}

	// Compact schema omits unused value_json/value_num/excerpt fields.
	bodyCompact, skip, err := knowledge.BuildExtractionRequestBody(context.Background(), knowledge.ProfileConfig{
		Extractor:      knowledge.ExtractorVLM,
		Model:          "vision-model",
		InlineImage:    true,
		ResponseFormat: "compact_json_schema",
	}, "", content, client)
	if err != nil || skip {
		t.Fatalf("BuildExtractionRequestBody compact: skip=%v err=%v", skip, err)
	}
	rawCompact, _ := json.Marshal(bodyCompact)
	if !strings.Contains(string(rawCompact), "knowledge_facts_extraction_compact") || strings.Contains(string(rawCompact), `"value_json"`) {
		t.Fatalf("expected compact json_schema without value_json, got %s", rawCompact)
	}

	// Negative image_max_dim is rejected.
	if _, err := knowledge.ParseProfileConfig(json.RawMessage(`{"extractor":"vlm","image_max_dim":-1}`)); err == nil {
		t.Fatalf("expected error for negative image_max_dim")
	}
}

func TestNormalizeAndValidateFactsEnglishAndTypedSpecs(t *testing.T) {
	raw := `{"facts":[
		{"fact_key":"area_m2","scope":"unit","fact_type":"number","polarity":"positive","value_num":65,"value_unit":"sqm","excerpt":"Площадь 65 м²"},
		{"fact_key":"sea_distance","scope":"nearby","fact_type":"number","polarity":"positive","value_num":1.2,"value_unit":"km","excerpt":"1.2 км до моря"},
		{"fact_key":"floor","scope":"unit","fact_type":"number","polarity":"positive","value_num":3,"value_num_max":6,"excerpt":"этажи 3-6"},
		{"fact_key":"electricity_fee","scope":"offer","fact_type":"string","polarity":"positive","value_text":"included","excerpt":"свет включён"},
		{"fact_key":"area_m2","scope":"unit","fact_type":"number","polarity":"positive","value_num":99999,"value_unit":"m2","excerpt":"Площадь 65 м²"},
		{"fact_key":"deposit","scope":"offer","fact_type":"statement","polarity":"positive","value_text":"2 месяца","excerpt":"депозит 2 месяца"},
		{"fact_key":"balcony","scope":"unit","fact_type":"statement","polarity":"positive","value_text":"balcony | spacious","excerpt":"просторный балкон"}
	]}`
	source := "Площадь 65 м², 1.2 км до моря, этажи 3-6, свет включён, депозит 2 месяца, просторный балкон"

	parsed, err := knowledge.ParseCanonicalFactsOutput(raw, knowledge.ExtractorLLM)
	if err != nil {
		t.Fatalf("ParseCanonicalFactsOutput: %v", err)
	}
	filtered := knowledge.FilterVerbatimExcerptFacts(parsed, source)
	if len(filtered) != 7 {
		t.Fatalf("expected all 7 facts to pass verbatim excerpt check, got %d", len(filtered))
	}

	minArea, maxArea := 8.0, 2000.0
	minDist, maxDist := 10.0, 5000.0
	minFloor, maxFloor := 1.0, 80.0
	cfg := knowledge.ProfileConfig{
		RequireVerbatimExcerpt: true,
		RequireEnglishValues:   true,
		FactSpecs: []knowledge.FactSpec{
			{
				Key: "area_m2", Scope: "unit", FactType: knowledge.FactTypeNumber, Unit: "m2",
				UnitAliases: []knowledge.UnitAlias{{From: "sqm"}, {From: "m²"}},
				Min:         &minArea, Max: &maxArea,
			},
			{
				Key: "sea_distance", Scope: "nearby", FactType: knowledge.FactTypeNumber, Unit: "m",
				UnitAliases: []knowledge.UnitAlias{{From: "meters"}, {From: "km", Scale: 1000}},
				Min:         &minDist, Max: &maxDist,
			},
			{
				Key: "floor", Scope: "unit", FactType: knowledge.FactTypeNumber,
				Min: &minFloor, Max: &maxFloor,
			},
			{
				Key: "electricity_fee", Scope: "offer", FactType: knowledge.FactTypeNumber, Unit: "vnd_kwh",
				Enum: []string{"included", "state_tariff"},
			},
		},
	}

	got := knowledge.NormalizeAndValidateFacts(filtered, cfg)
	if len(got) != 5 {
		t.Fatalf("expected 5 valid normalized facts (dropped out-of-range area and Russian deposit), got %d: %+v", len(got), got)
	}
	if got[0].FactKey != "area_m2" || *got[0].ValueNum != 65 || *got[0].ValueUnit != "m2" || got[0].Excerpt != "Площадь 65 м²" {
		t.Fatalf("unexpected area fact: %+v", got[0])
	}
	if got[1].FactKey != "sea_distance" || *got[1].ValueNum != 1200 || *got[1].ValueUnit != "m" {
		t.Fatalf("unexpected sea_distance fact (expected km->m conversion): %+v", got[1])
	}
	if got[2].FactKey != "floor" || *got[2].ValueNum != 3 || got[2].ValueNumMax == nil || *got[2].ValueNumMax != 6 {
		t.Fatalf("unexpected floor range fact: %+v", got[2])
	}
	if got[3].FactKey != "electricity_fee" || got[3].FactType != knowledge.FactTypeString || *got[3].ValueText != "included" {
		t.Fatalf("unexpected electricity status fact: %+v", got[3])
	}
	if got[4].FactKey != "balcony" || got[4].Scope != "unit" {
		t.Fatalf("unexpected balcony fact: %+v", got[4])
	}

	// Verify scope and value_num_max participate in fingerprints while unscoped fingerprints remain unchanged.
	fpFloorSingle := knowledge.ComputeFactFingerprint(knowledge.FactInput{FactKey: "floor", Scope: "unit", FactType: knowledge.FactTypeNumber, ValueNum: &minFloor})
	fpFloorRange := knowledge.ComputeFactFingerprint(got[2])
	if fpFloorSingle == fpFloorRange {
		t.Fatalf("expected range fingerprint to differ from single number fingerprint")
	}
	fpUnit := knowledge.ComputeFactFingerprint(knowledge.FactInput{FactKey: "pool", Scope: "unit", FactType: knowledge.FactTypeStatement, ValueText: got[4].ValueText})
	fpBldg := knowledge.ComputeFactFingerprint(knowledge.FactInput{FactKey: "pool", Scope: "building", FactType: knowledge.FactTypeStatement, ValueText: got[4].ValueText})
	if fpUnit == fpBldg {
		t.Fatalf("expected different scopes to produce distinct fingerprints")
	}
}
