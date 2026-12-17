package knowledge_test

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/db"
	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

type stage3FakeChatExtractor struct {
	calls        atomic.Int32
	lastReqBody  map[string]any
	responseJSON string
}

func (f *stage3FakeChatExtractor) ChatCompletions(ctx context.Context, reqBody map[string]any) (string, error) {
	f.calls.Add(1)
	f.lastReqBody = reqBody
	return f.responseJSON, nil
}

func (f *stage3FakeChatExtractor) DefaultModel() string {
	return "mock-chat-model"
}

type stage3CountingEmbedder struct {
	calls      atomic.Int32
	totalTexts atomic.Int32
}

func (e *stage3CountingEmbedder) CreateEmbeddings(ctx context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
	e.calls.Add(1)
	e.totalTexts.Add(int32(len(req.Input)))
	out := make([][]float32, len(req.Input))
	for i, txt := range req.Input {
		if strings.Contains(strings.ToLower(txt), "ocean") {
			out[i] = unitVec3(0, 1, 0)
		} else {
			out[i] = unitVec3(1, 0, 0)
		}
	}
	return out, nil
}

type stage3FakeBatchClient struct {
	prepareCalls atomic.Int32
	nextBatchSeq atomic.Int32
}

func (b *stage3FakeBatchClient) PrepareBatch(ctx context.Context, model string) (llmclient.PreparedBatch, error) {
	n := b.prepareCalls.Add(1)
	seq := b.nextBatchSeq.Add(1)
	return llmclient.PreparedBatch{
		ID:    "prov-batch-" + string(rune('0'+n+seq-seq)),
		Model: model,
	}, nil
}

func (b *stage3FakeBatchClient) UploadBatchFile(ctx context.Context, workspaceID string, lines []llmclient.BatchRequestLine) (string, error) {
	return "file-in-" + workspaceID, nil
}

func (b *stage3FakeBatchClient) CreateBatch(ctx context.Context, idempotencyKey, inputFileID, endpoint string) (llmclient.BatchStatus, error) {
	return llmclient.BatchStatus{
		ID:          idempotencyKey,
		Status:      "in_progress",
		InputFileID: inputFileID,
	}, nil
}

func (b *stage3FakeBatchClient) GetBatch(ctx context.Context, batchID string) (llmclient.BatchStatus, error) {
	return llmclient.BatchStatus{}, &llmclient.APIError{StatusCode: 404, Message: "not found"}
}

func (b *stage3FakeBatchClient) DownloadBatchOutput(ctx context.Context, fileID string) ([]llmclient.BatchOutputLine, error) {
	return nil, nil
}

func TestContentHashDeduplicationAndBroadcastFanOut(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.photo",
		Version:     1,
		ContentKind: "image",
		Active:      true,
		Config: json.RawMessage(`{
			"extractor": "vlm",
			"sources": ["relocateok", "telegram"],
			"roles": ["gallery"]
		}`),
	})
	if err != nil {
		t.Fatalf("upsert profile: %v", err)
	}

	// Ingest 3 apartments sharing the EXACT SAME photo hash before extraction runs.
	for _, doc := range []struct{ id, src string }{
		{"apt-1", "relocateok"},
		{"apt-2", "telegram"},
		{"apt-3", "relocateok"},
	} {
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     doc.id,
			Source:         doc.src,
			SourceRevision: "r1",
			Contents: []knowledge.ContentInput{
				{ContentHash: "shared-vlm-photo", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "https://cdn/shared.jpg"},
			},
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", doc.id, err)
		}
	}

	// Only 1 extract_facts job must exist in extraction_jobs due to content-hash deduplication!
	var jobCount int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM extraction_jobs WHERE job_kind = 'extract_facts'`).Scan(&jobCount); err != nil {
		t.Fatalf("count jobs: %v", err)
	}
	if jobCount != 1 {
		t.Fatalf("expected exactly 1 deduplicated extract_facts job for 3 docs sharing photo, got %d", jobCount)
	}

	// Remove the photo from apt-3 BEFORE the job finishes.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apt-3",
		Source:         "relocateok",
		SourceRevision: "r2",
		Contents: []knowledge.ContentInput{
			{ContentHash: "other-text", Kind: knowledge.ContentKindText, Role: "description", TextBody: "no photos"},
		},
	})
	if err != nil {
		t.Fatalf("update apt-3: %v", err)
	}

	// Process the single job -> MUST materialize onto apt-1 and apt-2, NOT onto apt-3!
	chat := &stage3FakeChatExtractor{
		responseJSON: `{"facts":[{"fact_key":"style","fact_type":"statement","polarity":"positive","value_text":"minimalist bright"}]}`,
	}
	worker := knowledge.NewExtractionWorker(svc, chat, nil)
	processed, err := worker.ProcessOne(ctx)
	if err != nil || !processed {
		t.Fatalf("process job: processed=%v err=%v", processed, err)
	}
	if chat.calls.Load() != 1 {
		t.Fatalf("expected 1 VLM call, got %d", chat.calls.Load())
	}

	for _, id := range []string{"apt-1", "apt-2"} {
		snap, err := svc.GetDocument(ctx, id, nil, false)
		if err != nil {
			t.Fatalf("get %s: %v", id, err)
		}
		if len(snap.Facts) != 1 || *snap.Facts[0].ValueText != "minimalist bright" {
			t.Fatalf("expected broadcast fact on %s, got %+v", id, snap.Facts)
		}
	}
	snap3, err := svc.GetDocument(ctx, "apt-3", nil, false)
	if err != nil {
		t.Fatalf("get apt-3: %v", err)
	}
	if len(snap3.Facts) != 0 {
		t.Fatalf("expected apt-3 (removed photo) to have 0 facts, got %+v", snap3.Facts)
	}
}

func TestFactEmbeddingCacheDeduplicationAndEvents(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("mock-emb-3d", 3)

	// Ingest 3 documents all sharing "unit.amenity: washing machine", plus 1 unique "ocean view".
	for _, doc := range []struct {
		id    string
		facts []knowledge.FactInput
	}{
		{"emb-1", []knowledge.FactInput{{FactKey: "unit.amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine")}}},
		{"emb-2", []knowledge.FactInput{{FactKey: "unit.amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine")}}},
		{"emb-3", []knowledge.FactInput{
			{FactKey: "unit.amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine")},
			{FactKey: "unit.view", FactType: knowledge.FactTypeStatement, ValueText: strPtr("ocean view")},
		}},
	} {
		_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:         doc.id,
			Source:             "relocateok",
			SourceRevision:     "r1",
			Contents:           []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: doc.id}},
			DeterministicFacts: doc.facts,
		})
		if err != nil {
			t.Fatalf("ingest %s: %v", doc.id, err)
		}
	}

	embedder := &stage3CountingEmbedder{}
	ew := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model:     "mock-emb-3d",
		Dims:      3,
		BatchSize: 16,
	})

	processed, err := ew.ProcessBatch(ctx)
	if err != nil || processed != 4 {
		t.Fatalf("process batch 1: processed=%d err=%v", processed, err)
	}
	// 4 jobs had only 2 unique formatted strings -> 1 API call with 2 texts!
	if embedder.calls.Load() != 1 || embedder.totalTexts.Load() != 2 {
		t.Fatalf("expected 1 embed API call with 2 deduplicated texts, got calls=%d texts=%d",
			embedder.calls.Load(), embedder.totalTexts.Load())
	}

	// Verify embeddings.updated events were emitted for emb-1, emb-2, emb-3.
	evPage, err := svc.ListEvents(ctx, 0, 50, "embeddings.updated", "")
	if err != nil {
		t.Fatalf("list embeddings.updated events: %v", err)
	}
	if len(evPage.Events) != 3 {
		t.Fatalf("expected 3 embeddings.updated events, got %d (%+v)", len(evPage.Events), evPage.Events)
	}

	// Ingest a 4th document with the same "washing machine" fact -> must hit fact_embedding_cache (0 API calls)!
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "emb-4",
		Source:         "telegram",
		SourceRevision: "r1",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "emb-4"}},
		DeterministicFacts: []knowledge.FactInput{
			{FactKey: "unit.amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine")},
		},
	})
	if err != nil {
		t.Fatalf("ingest emb-4: %v", err)
	}

	processed2, err := ew.ProcessBatch(ctx)
	if err != nil || processed2 != 1 {
		t.Fatalf("process batch 2: processed=%d err=%v", processed2, err)
	}
	if embedder.calls.Load() != 1 {
		t.Fatalf("expected 0 additional embed API calls on cache hit, got total calls=%d", embedder.calls.Load())
	}

	// Verify emb-4 is searchable via vector search and emitted embeddings.updated.
	ev4, err := svc.ListEvents(ctx, evPage.NextCursor, 10, "embeddings.updated", "emb-4")
	if err != nil || len(ev4.Events) != 1 {
		t.Fatalf("expected embeddings.updated event for emb-4, got %+v err=%v", ev4, err)
	}
	sr, err := svc.Search(ctx, knowledge.SearchQuery{
		DocumentIDs: []string{"emb-4"},
		Condition: &knowledge.Condition{
			Vector: &knowledge.VectorPredicate{
				Model:         "mock-emb-3d",
				Vector:        unitVec3(1, 0, 0),
				MinSimilarity: 0.99,
			},
		},
	})
	if err != nil || sr.Total != 1 || sr.Hits[0].DocumentID != "emb-4" {
		t.Fatalf("expected emb-4 searchable via cached vector, got %+v err=%v", sr, err)
	}

	// Also exercise the large candidate set (>500 DocumentIDs) exact-cache search path.
	largeIDs := make([]string, 0, 510)
	largeIDs = append(largeIDs, "emb-1", "emb-2", "emb-3", "emb-4")
	for i := 0; i < 506; i++ {
		largeIDs = append(largeIDs, fmt.Sprintf("missing-doc-%03d", i))
	}
	srLarge, err := svc.Search(ctx, knowledge.SearchQuery{
		DocumentIDs: largeIDs,
		Condition: &knowledge.Condition{
			Vector: &knowledge.VectorPredicate{
				Model:         "mock-emb-3d",
				Vector:        unitVec3(1, 0, 0),
				MinSimilarity: 0.99,
			},
		},
	})
	if err != nil || srLarge.Total != 4 {
		t.Fatalf("expected 4 hits on large candidate search, got %+v err=%v", srLarge, err)
	}
}

func TestProfileExecutionModeMaxTokensVerbatimExcerptAndBatchKnobs(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	// Invalid execution_mode must fail validation.
	if _, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "bad", Version: 1, ContentKind: "text", Active: true,
		Config: json.RawMessage(`{"extractor":"llm","execution_mode":"invalid"}`),
	}); err == nil {
		t.Fatalf("expected error for invalid execution_mode")
	}

	// Register one sync LLM profile (with max_tokens + require_verbatim_excerpt) and one batch VLM profile.
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "text.sync", Version: 1, ContentKind: "text", Active: true,
		Config: json.RawMessage(`{
			"extractor": "llm",
			"execution_mode": "sync",
			"max_tokens": 2048,
			"require_verbatim_excerpt": true
		}`),
	})
	if err != nil {
		t.Fatalf("upsert text.sync: %v", err)
	}
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "photo.batch", Version: 1, ContentKind: "image", Active: true,
		Config: json.RawMessage(`{
			"extractor": "vlm",
			"execution_mode": "batch",
			"max_tokens": 1024
		}`),
	})
	if err != nil {
		t.Fatalf("upsert photo.batch: %v", err)
	}

	// Verify BuildExtractionRequestBody sets max_tokens.
	cfgSync, _ := knowledge.ParseProfileConfig(json.RawMessage(`{"extractor":"llm","max_tokens":2048}`))
	body, skip, err := knowledge.BuildExtractionRequestBody(ctx, cfgSync, "gpt-4o-mini", db.Content{
		Kind: "text",
	}, nil)
	if err != nil || !skip || body != nil {
		t.Fatalf("expected empty content to skip")
	}

	// Ingest doc with 1 text + 2 photos.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "mode-doc-1",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "txt-1", Kind: knowledge.ContentKindText, TextBody: "Apartment has a washing machine inside."},
			{ContentHash: "img-1", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/1.jpg"},
			{ContentHash: "img-2", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/2.jpg"},
		},
	})
	if err != nil {
		t.Fatalf("ingest mode-doc-1: %v", err)
	}

	// Sync worker MUST process ONLY text.sync (1 job), ignoring photo.batch (execution_mode="batch")!
	// Also test require_verbatim_excerpt: "washing machine" has verbatim excerpt, "swimming pool" is hallucinated!
	chat := &stage3FakeChatExtractor{
		responseJSON: `{"facts":[
			{"fact_key":"amenity","fact_type":"statement","polarity":"positive","value_text":"washing machine","excerpt":"washing machine inside"},
			{"fact_key":"amenity","fact_type":"statement","polarity":"positive","value_text":"swimming pool","excerpt":"rooftop infinity pool"}
		]}`,
	}
	syncWorker := knowledge.NewExtractionWorker(svc, chat, nil)
	p1, err := syncWorker.ProcessOne(ctx)
	if err != nil || !p1 {
		t.Fatalf("sync worker step 1: processed=%v err=%v", p1, err)
	}
	// Second ProcessOne must return false (photo.batch jobs are skipped by sync worker).
	p2, err := syncWorker.ProcessOne(ctx)
	if err != nil || p2 {
		t.Fatalf("expected sync worker to skip execution_mode=batch jobs, got processed=%v err=%v", p2, err)
	}
	if mt, _ := chat.lastReqBody["max_tokens"].(int); mt != 2048 {
		t.Fatalf("expected max_tokens=2048 in LLM request body, got %#v", chat.lastReqBody["max_tokens"])
	}

	snap, err := svc.GetDocument(ctx, "mode-doc-1", nil, false)
	if err != nil {
		t.Fatalf("get mode-doc-1: %v", err)
	}
	if len(snap.Facts) != 1 || *snap.Facts[0].ValueText != "washing machine" {
		t.Fatalf("expected verbatim excerpt filter to keep only washing machine, got %+v", snap.Facts)
	}

	// Batch worker with MinBatchSize=3 and MaxOpenBatches=1:
	// With only 2 pending photo.batch jobs (and MaxBatchWait=0), CollectOnce creates 0 batches.
	fakeBatch := &stage3FakeBatchClient{}
	batchWorker := knowledge.NewBatchExtractionWorker(svc, fakeBatch, nil, knowledge.BatchWorkerConfig{
		MinBatchSize:      3,
		MaxBatchSize:      10,
		MaxOpenBatches:    1,
		OnlyExplicitBatch: true,
	})
	created, err := batchWorker.CollectOnce(ctx)
	if err != nil || created != 0 {
		t.Fatalf("expected 0 batches while pending (2) < MinBatchSize (3), got created=%d err=%v", created, err)
	}

	// Add a 3rd photo -> pending reaches 3 -> CollectOnce creates 1 batch!
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "mode-doc-2",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "img-3", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/3.jpg"},
		},
	})
	if err != nil {
		t.Fatalf("ingest mode-doc-2: %v", err)
	}
	created, err = batchWorker.CollectOnce(ctx)
	if err != nil || created != 1 {
		t.Fatalf("expected 1 batch created at MinBatchSize=3, got created=%d err=%v", created, err)
	}

	// Add 3 more photos -> MaxOpenBatches=1 prevents creating a 2nd open batch!
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "mode-doc-3",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "img-4", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/4.jpg"},
			{ContentHash: "img-5", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/5.jpg"},
			{ContentHash: "img-6", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/6.jpg"},
		},
	})
	if err != nil {
		t.Fatalf("ingest mode-doc-3: %v", err)
	}
	created, err = batchWorker.CollectOnce(ctx)
	if err != nil || created != 0 {
		t.Fatalf("expected MaxOpenBatches=1 to block 2nd batch, got created=%d err=%v", created, err)
	}
}

func TestDocumentProcessingStatusLifecycle(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("mock-emb-3d", 3)

	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "p.text", Version: 1, ContentKind: "text", Active: true,
		Config: json.RawMessage(`{"extractor":"llm"}`),
	})
	if err != nil {
		t.Fatalf("upsert p.text: %v", err)
	}
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "p.photo", Version: 1, ContentKind: "image", Active: true,
		Config: json.RawMessage(`{"extractor":"vlm"}`),
	})
	if err != nil {
		t.Fatalf("upsert p.photo: %v", err)
	}

	// 1. Fresh ingest: 1 text + 2 photos -> all pending.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "prog-doc",
		Source:         "relocateok",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "prog-txt", Kind: knowledge.ContentKindText, TextBody: "bright studio"},
			{ContentHash: "prog-img-1", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/1.jpg"},
			{ContentHash: "prog-img-2", Kind: knowledge.ContentKindImage, MediaRef: "https://cdn/2.jpg"},
		},
	})
	if err != nil {
		t.Fatalf("ingest prog-doc: %v", err)
	}

	snap1, err := svc.GetDocument(ctx, "prog-doc", nil, false)
	if err != nil || snap1.Processing == nil {
		t.Fatalf("get snap1: snap=%+v err=%v", snap1, err)
	}
	if snap1.Processing.State != "pending" || snap1.Processing.ContentsTotal != 3 ||
		snap1.Processing.ByKind["text"].Pending != 1 || snap1.Processing.ByKind["image"].Pending != 2 {
		t.Fatalf("unexpected initial processing status: %+v", snap1.Processing)
	}

	// 2. Extract text + 1 photo -> text ready, image partial, overall partial.
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash: "prog-txt", ProfileName: "p.text", ProfileVersion: 1,
		Facts: []knowledge.FactInput{{FactKey: "style", FactType: knowledge.FactTypeStatement, ValueText: strPtr("bright studio")}},
	})
	if err != nil {
		t.Fatalf("apply text: %v", err)
	}
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash: "prog-img-1", ProfileName: "p.photo", ProfileVersion: 1,
		Facts: []knowledge.FactInput{{FactKey: "amenity", FactType: knowledge.FactTypeStatement, ValueText: strPtr("washing machine")}},
	})
	if err != nil {
		t.Fatalf("apply img1: %v", err)
	}

	snap2, err := svc.GetDocument(ctx, "prog-doc", nil, false)
	if err != nil {
		t.Fatalf("get snap2: %v", err)
	}
	if snap2.Processing.State != "partial" ||
		snap2.Processing.ByKind["text"].State != "ready" ||
		snap2.Processing.ByKind["image"].State != "partial" ||
		snap2.Processing.ByKind["image"].Ready != 1 ||
		snap2.Processing.ByKind["image"].Pending != 1 {
		t.Fatalf("unexpected mid processing status: %+v", snap2.Processing)
	}

	// 3. Extract 2nd photo (0 facts) -> all contents extracted, but 2 embeddable facts not yet embedded -> still partial.
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash: "prog-img-2", ProfileName: "p.photo", ProfileVersion: 1,
		Facts: []knowledge.FactInput{},
	})
	if err != nil {
		t.Fatalf("apply img2: %v", err)
	}
	snap3, err := svc.GetDocument(ctx, "prog-doc", nil, false)
	if err != nil {
		t.Fatalf("get snap3: %v", err)
	}
	if snap3.Processing.ByKind["image"].State != "ready" || snap3.Processing.EmbeddableFacts != 2 || snap3.Processing.EmbeddedFacts != 0 || snap3.Processing.State != "partial" {
		t.Fatalf("expected contents ready but waiting on embeddings, got %+v", snap3.Processing)
	}

	// 4. Run embedding worker -> overall state becomes "ready"!
	ew := knowledge.NewEmbeddingWorker(svc, &stage3CountingEmbedder{}, nil, knowledge.EmbeddingWorkerConfig{
		Model: "mock-emb-3d", Dims: 3, BatchSize: 16,
	})
	if _, err := ew.ProcessBatch(ctx); err != nil {
		t.Fatalf("embed batch: %v", err)
	}

	snap4, err := svc.GetDocument(ctx, "prog-doc", nil, false)
	if err != nil {
		t.Fatalf("get snap4: %v", err)
	}
	if snap4.Processing.State != "ready" || snap4.Processing.EmbeddedFacts != 2 {
		t.Fatalf("expected ready processing status after embeddings, got %+v", snap4.Processing)
	}

	// 5. Verify BatchGetDocuments with IncludeProcessing=true returns the same status.
	batchRes, err := svc.BatchGetDocuments(ctx, knowledge.BatchGetDocumentsRequest{
		DocumentIDs:       []string{"prog-doc"},
		IncludeContents:   boolPtr(false),
		IncludeProcessing: true,
	})
	if err != nil || len(batchRes.Documents) != 1 || batchRes.Documents[0].Processing == nil || batchRes.Documents[0].Processing.State != "ready" {
		t.Fatalf("expected ready processing in BatchGetDocuments, got %+v err=%v", batchRes, err)
	}
}

func TestIngestRevisionInlineExtractionsSkipDuplicateJobs(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.text",
		Version:     1,
		ContentKind: "text",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"llm","roles":["description"]}`),
	})
	if err != nil {
		t.Fatalf("upsert text profile: %v", err)
	}
	_, err = svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.image",
		Version:     1,
		ContentKind: "image",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"vlm","roles":["gallery"]}`),
	})
	if err != nil {
		t.Fatalf("upsert image profile: %v", err)
	}

	val := "balcony with sea view"
	res, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "inline-doc-1",
		Source:         "telegram",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "sha256:text-inline-1", Kind: knowledge.ContentKindText, Role: "description", TextBody: "Nice flat with sea view balcony"},
			{ContentHash: "sha256:img-inline-1", Kind: knowledge.ContentKindImage, Role: "gallery", MediaRef: "https://cdn/1.jpg"},
		},
		Extractions: []knowledge.ContentExtractionInput{
			{
				ContentHash:    "sha256:text-inline-1",
				ProfileName:    "rentals.text",
				ProfileVersion: 1,
				Facts: []knowledge.FactInput{
					{FactKey: "fact:unit", FactType: knowledge.FactTypeStatement, Polarity: knowledge.PolarityPositive, ValueText: &val, Extractor: "llm"},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("ingest with inline extraction: %v", err)
	}
	// Only the image job should be enqueued; text extraction was supplied inline.
	if res.EnqueuedJobCount != 1 {
		t.Fatalf("expected 1 enqueued job (image only), got %d", res.EnqueuedJobCount)
	}

	var textPending, imagePending int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM extraction_jobs WHERE job_kind = 'extract_facts' AND profile_name = 'rentals.text' AND status = 'pending'`).Scan(&textPending); err != nil {
		t.Fatalf("count text jobs: %v", err)
	}
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM extraction_jobs WHERE job_kind = 'extract_facts' AND profile_name = 'rentals.image' AND status = 'pending'`).Scan(&imagePending); err != nil {
		t.Fatalf("count image jobs: %v", err)
	}
	if textPending != 0 || imagePending != 1 {
		t.Fatalf("expected textPending=0 imagePending=1, got text=%d image=%d", textPending, imagePending)
	}

	snap, err := svc.GetDocument(ctx, "inline-doc-1", nil, false)
	if err != nil {
		t.Fatalf("get doc: %v", err)
	}
	found := false
	for _, f := range snap.Facts {
		if f.FactKey == "fact:unit" && f.ValueText != nil && *f.ValueText == val {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected inline fact materialized on document, got %+v", snap.Facts)
	}
}

func TestApplyContentExtractionCompletesPendingJobs(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name:        "rentals.text",
		Version:     1,
		ContentKind: "text",
		Active:      true,
		Config:      json.RawMessage(`{"extractor":"llm","roles":["description"]}`),
	})
	if err != nil {
		t.Fatalf("upsert profile: %v", err)
	}

	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "apply-completes-doc",
		Source:         "telegram",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "sha256:text-pending-1", Kind: knowledge.ContentKindText, Role: "description", TextBody: "Studio near beach"},
		},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}

	var pendingBefore int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM extraction_jobs WHERE job_kind = 'extract_facts' AND content_hash = 'sha256:text-pending-1' AND status = 'pending'`).Scan(&pendingBefore); err != nil {
		t.Fatalf("count pending before: %v", err)
	}
	if pendingBefore != 1 {
		t.Fatalf("expected 1 pending job before ApplyContentExtraction, got %d", pendingBefore)
	}

	val := "near beach"
	_, err = svc.ApplyContentExtraction(ctx, knowledge.ApplyExtractionRequest{
		ContentHash:    "sha256:text-pending-1",
		ProfileName:    "rentals.text",
		ProfileVersion: 1,
		DocumentID:     "apply-completes-doc",
		Facts: []knowledge.FactInput{
			{FactKey: "fact:area", FactType: knowledge.FactTypeStatement, Polarity: knowledge.PolarityPositive, ValueText: &val, Extractor: "llm"},
		},
	})
	if err != nil {
		t.Fatalf("apply extraction: %v", err)
	}

	var pendingAfter, completedAfter int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FILTER (WHERE status = 'pending'), COUNT(*) FILTER (WHERE status = 'completed') FROM extraction_jobs WHERE job_kind = 'extract_facts' AND content_hash = 'sha256:text-pending-1'`).Scan(&pendingAfter, &completedAfter); err != nil {
		t.Fatalf("count after: %v", err)
	}
	if pendingAfter != 0 || completedAfter != 1 {
		t.Fatalf("expected pending=0 completed=1 after ApplyContentExtraction, got pending=%d completed=%d", pendingAfter, completedAfter)
	}
}

func TestPollRecoversEmptyBatchesAndContinuesPastErrors(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()
	_, err := pool.Exec(ctx, `INSERT INTO extraction_batches(profile_name,profile_version,model,status,provider_batch_id)
	VALUES ('img',1,'mock','failed',NULL),('img',1,'mock','in_progress','missing'),('img',1,'mock','prepared','empty')`)
	if err != nil {
		t.Fatal(err)
	}
	q := db.New(pool)
	if n, err := q.CountOpenExtractionBatches(ctx); err != nil || n != 2 {
		t.Fatalf("open=%d: %v", n, err)
	}
	w := knowledge.NewBatchExtractionWorker(svc, &stage3FakeBatchClient{}, nil, knowledge.BatchWorkerConfig{})
	if n, err := w.PollOnce(ctx); n != 3 || err == nil {
		t.Fatalf("polled=%d: %v", n, err)
	}
	var closed int
	if err := pool.QueryRow(ctx, `select count(*) from extraction_batches where imported_at is not null and status='failed'`).Scan(&closed); err != nil || closed != 2 {
		t.Fatalf("closed=%d: %v", closed, err)
	}
}
