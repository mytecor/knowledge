package knowledge_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

func TestBatchWorker_504RecoveryPartialFailureAndStaleProtection(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	var (
		mu             sync.Mutex
		submitCount    int
		failFirst504   = true
		batchCompleted = false
		batchSubmitted = map[string]bool{}
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/batches/prepare":
			_ = json.NewEncoder(w).Encode(map[string]string{
				"id":    "batch-001",
				"model": "test-llm",
			})
		case r.Method == http.MethodPost && r.URL.Path == "/v1/files":
			_ = json.NewEncoder(w).Encode(map[string]string{"id": "file-batch-001"})
		case r.Method == http.MethodPost && r.URL.Path == "/v1/batches":
			submitCount++
			batchSubmitted["batch-001"] = true
			if failFirst504 {
				failFirst504 = false
				// Simulate 504 AFTER provider accepted the batch!
				w.WriteHeader(http.StatusGatewayTimeout)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]string{"id": "batch-001", "status": "in_progress"})
		case r.Method == http.MethodGet && r.URL.Path == "/v1/batches/batch-001":
			if !batchSubmitted["batch-001"] {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			if !batchCompleted {
				_ = json.NewEncoder(w).Encode(map[string]string{"id": "batch-001", "status": "in_progress"})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]string{
				"id":             "batch-001",
				"status":         "completed",
				"output_file_id": "file-out-batch-001",
			})
		case r.Method == http.MethodGet && r.URL.Path == "/v1/files/file-out-batch-001/content":
			// custom_id 1 (doc-b1): ok
			// custom_id 2 (doc-b2): ok, but doc-b2 will have replaced its content before import!
			// custom_id 3 (doc-b3): upstream error -> only doc-b3 should be re-queued!
			lines := []string{
				`{"custom_id":"1","response":{"status_code":200,"body":{"choices":[{"message":{"content":"{\"facts\":[{\"fact_key\":\"feature\",\"fact_type\":\"statement\",\"polarity\":\"positive\",\"value_text\":\"ocean view\"}]}"}}]}}}`,
				`{"custom_id":"2","response":{"status_code":200,"body":{"choices":[{"message":{"content":"{\"facts\":[{\"fact_key\":\"feature\",\"fact_type\":\"statement\",\"polarity\":\"positive\",\"value_text\":\"old sofa\"}]}"}}]}}}`,
				`{"custom_id":"3","error":{"code":"upstream_failed","message":"rate limit"}}`,
			}
			_, _ = io.WriteString(w, strings.Join(lines, "\n")+"\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	cfg, _ := json.Marshal(knowledge.ProfileConfig{
		Extractor: knowledge.ExtractorLLM,
		Model:     "test-llm",
	})
	_, err := svc.UpsertProfile(ctx, knowledge.ExtractionProfile{
		Name: "batch.text", Version: 1, ContentKind: "text", Config: cfg, Active: true,
	})
	if err != nil {
		t.Fatalf("upsert profile: %v", err)
	}

	for _, tc := range []struct {
		id, text string
	}{
		{"doc-b1", "apartment with ocean view"},
		{"doc-b2", "room with old sofa"},
		{"doc-b3", "studio with terrace"},
	} {
		if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
			DocumentID:     tc.id,
			SourceRevision: "r1",
			Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: tc.text}},
		}); err != nil {
			t.Fatalf("ingest %s: %v", tc.id, err)
		}
	}

	client := llmclient.NewClient(llmclient.Config{BaseURL: srv.URL})
	worker := knowledge.NewBatchExtractionWorker(svc, client, nil, knowledge.BatchWorkerConfig{
		MaxBatchSize: 10,
		RetryDelay:   10 * time.Millisecond,
	})

	// 1. CollectOnce hits 504 on POST /v1/batches, AFTER gateway accepted it.
	created, err := worker.CollectOnce(ctx)
	if created != 1 || err == nil {
		t.Fatalf("expected 1 batch created with 504 error, got created=%d err=%v", created, err)
	}

	// 2. PollOnce recovers via GET /v1/batches/gw-batch-001 WITHOUT calling POST /v1/batches a second time!
	if _, err := worker.PollOnce(ctx); err != nil {
		t.Fatalf("poll recovery failed: %v", err)
	}
	mu.Lock()
	if submitCount != 1 {
		mu.Unlock()
		t.Fatalf("expected submitCount=1 (no duplicate submit after 504), got %d", submitCount)
	}
	mu.Unlock()

	// 3. While batch is in-flight, doc-b2 replaces its content with a new revision!
	if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "doc-b2",
		SourceRevision: "r2",
		Contents:       []knowledge.ContentInput{{Kind: knowledge.ContentKindText, TextBody: "brand new minimalist room"}},
	}); err != nil {
		t.Fatalf("ingest doc-b2 r2: %v", err)
	}

	// 4. Gateway finishes batch -> PollOnce downloads output and imports results.
	mu.Lock()
	batchCompleted = true
	mu.Unlock()

	if _, err := worker.PollOnce(ctx); err != nil {
		t.Fatalf("poll import failed: %v", err)
	}

	// Verify doc-b1 received "ocean view".
	snap1, err := svc.GetDocument(ctx, "doc-b1", nil, false)
	if err != nil {
		t.Fatalf("get doc-b1: %v", err)
	}
	if len(snap1.Facts) != 1 || *snap1.Facts[0].ValueText != "ocean view" {
		t.Fatalf("expected doc-b1 to have 'ocean view', got %+v", snap1.Facts)
	}

	// Verify doc-b2 did NOT receive stale "old sofa"!
	snap2, err := svc.GetDocument(ctx, "doc-b2", nil, false)
	if err != nil {
		t.Fatalf("get doc-b2: %v", err)
	}
	if len(snap2.Facts) != 0 {
		t.Fatalf("expected 0 active facts on doc-b2 (stale batch result rejected), got %+v", snap2.Facts)
	}

	// Verify doc-b3's job was re-queued as pending for retry, and batch is marked imported!
	var b3Status string
	if err := pool.QueryRow(ctx, `SELECT status FROM extraction_jobs WHERE document_id = 'doc-b3'`).Scan(&b3Status); err != nil {
		t.Fatalf("query doc-b3 job: %v", err)
	}
	if b3Status != "pending" {
		t.Fatalf("expected doc-b3 job status=pending for retry, got %q", b3Status)
	}

	var batchStatus string
	var imported bool
	if err := pool.QueryRow(ctx, `SELECT status, imported_at IS NOT NULL FROM extraction_batches WHERE provider_batch_id = 'batch-001'`).Scan(&batchStatus, &imported); err != nil {
		t.Fatalf("query batch status: %v", err)
	}
	if batchStatus != "imported" || !imported {
		t.Fatalf("expected batch imported, got status=%q imported=%v", batchStatus, imported)
	}
}
