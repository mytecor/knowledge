package knowledge_test

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

type fakeFactEmbedder struct {
	mu    sync.Mutex
	calls []llmclient.EmbeddingsRequest
	fn    func(ctx context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error)
}

func (f *fakeFactEmbedder) CreateEmbeddings(ctx context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
	f.mu.Lock()
	f.calls = append(f.calls, req)
	fn := f.fn
	f.mu.Unlock()
	if fn != nil {
		return fn(ctx, req)
	}
	out := make([][]float32, len(req.Input))
	for i := range req.Input {
		out[i] = []float32{float32(i + 1), 0.5, 0.25, 0.125}
	}
	return out, nil
}

func TestEmbeddingWorker_AutoEnqueueAndBatch(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("embedding-gemma", 4)

	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "emb-doc-1",
		Source:         "test",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "c1", Kind: knowledge.ContentKindText, TextBody: "Sunny flat with balcony"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "c1", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("balcony")},
			{ContentHash: "c1", FactKey: "district", FactType: knowledge.FactTypeString, ValueText: strPtr("central")},
			{ContentHash: "c1", FactKey: "price", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(1000)},
			{ContentHash: "c1", FactKey: "pets_allowed", FactType: knowledge.FactTypeBool, ValueBool: boolPtr(true)},
		},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}

	// Only statement and string facts should enqueue embed_fact jobs.
	jobsRes, err := svc.ListJobs(ctx, knowledge.ListJobsFilter{JobKind: "embed_fact"})
	if err != nil {
		t.Fatalf("list jobs: %v", err)
	}
	if len(jobsRes.Jobs) != 2 || jobsRes.Counts["pending"] != 2 {
		t.Fatalf("expected 2 pending embed_fact jobs, got len=%d counts=%v", len(jobsRes.Jobs), jobsRes.Counts)
	}

	// ExtractionWorker must NOT claim embed_fact jobs.
	extWorker := knowledge.NewExtractionWorker(svc, nil, nil)
	processedExt, err := extWorker.ProcessOne(ctx)
	if err != nil || processedExt {
		t.Fatalf("expected ExtractionWorker to skip embed_fact jobs, got processed=%v err=%v", processedExt, err)
	}

	embedder := &fakeFactEmbedder{}
	worker := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model:     "embedding-gemma",
		Dims:      4,
		BatchSize: 32,
	})

	n, err := worker.ProcessBatch(ctx)
	if err != nil || n != 2 {
		t.Fatalf("ProcessBatch failed: n=%d err=%v", n, err)
	}
	if len(embedder.calls) != 1 {
		t.Fatalf("expected 1 batched embedding call, got %d", len(embedder.calls))
	}
	call := embedder.calls[0]
	if call.Model != "embedding-gemma" || call.Dimensions != 4 || call.TaskType != llmclient.TaskTypeRetrievalDocument || !call.Truncate {
		t.Fatalf("unexpected embedding request config: %+v", call)
	}
	if len(call.Input) != 2 || call.Input[0] != "balcony" || call.Input[1] != "district: central" {
		t.Fatalf("unexpected formatted inputs: %+v", call.Input)
	}

	// Verify embeddings are stored and jobs are completed.
	var embCount int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM embeddings WHERE target_kind = 'fact' AND model = 'embedding-gemma' AND dims = 4`).Scan(&embCount); err != nil {
		t.Fatalf("count embeddings: %v", err)
	}
	if embCount != 2 {
		t.Fatalf("expected 2 stored fact embeddings, got %d", embCount)
	}

	jobsRes, err = svc.ListJobs(ctx, knowledge.ListJobsFilter{JobKind: "embed_fact"})
	if err != nil {
		t.Fatalf("list jobs after batch: %v", err)
	}
	if jobsRes.Counts["completed"] != 2 {
		t.Fatalf("expected 2 completed embed_fact jobs, got %v", jobsRes.Counts)
	}
}

func TestEmbeddingWorker_StaleClosedFact(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("embedding-gemma", 4)

	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "stale-emb-doc",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "c-old", Kind: knowledge.ContentKindText, TextBody: "has pool"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "c-old", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("pool")},
		},
	})
	if err != nil {
		t.Fatalf("ingest r1: %v", err)
	}

	// Rev-2 removes c-old, immediately closing the fact before EmbeddingWorker runs.
	_, err = svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "stale-emb-doc",
		SourceRevision: "r2",
		Contents:       []knowledge.ContentInput{},
	})
	if err != nil {
		t.Fatalf("ingest r2: %v", err)
	}

	embedder := &fakeFactEmbedder{}
	worker := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model: "embedding-gemma",
		Dims:  4,
	})
	n, err := worker.ProcessBatch(ctx)
	if err != nil || n != 1 {
		t.Fatalf("ProcessBatch failed: n=%d err=%v", n, err)
	}
	if len(embedder.calls) != 0 {
		t.Fatalf("expected 0 embedding calls for stale fact, got %d", len(embedder.calls))
	}

	jobsRes, err := svc.ListJobs(ctx, knowledge.ListJobsFilter{JobKind: "embed_fact"})
	if err != nil {
		t.Fatalf("list jobs: %v", err)
	}
	if jobsRes.Counts["stale"] != 1 {
		t.Fatalf("expected 1 stale embed_fact job, got %v", jobsRes.Counts)
	}
}

func TestEmbeddingWorker_IdleBackfill(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	// Ingest facts WITHOUT embedding config enabled (simulating pre-existing data).
	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "backfill-doc",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "c1", Kind: knowledge.ContentKindText, TextBody: "Quiet street"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "c1", FactKey: "note", FactType: knowledge.FactTypeStatement, ValueText: strPtr("quiet street")},
			{ContentHash: "c1", FactKey: "area", FactType: knowledge.FactTypeNumber, ValueNum: numPtr(55)},
		},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}

	embedder := &fakeFactEmbedder{}
	worker := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model: "embedding-gemma",
		Dims:  4,
	})

	// First idle ProcessBatch should discover and backfill the missing statement fact.
	n, err := worker.ProcessBatch(ctx)
	if err != nil || n != 1 {
		t.Fatalf("idle backfill ProcessBatch failed: n=%d err=%v", n, err)
	}
	if len(embedder.calls) != 1 || len(embedder.calls[0].Input) != 1 || embedder.calls[0].Input[0] != "quiet street" {
		t.Fatalf("unexpected backfill calls: %+v", embedder.calls)
	}

	// Second ProcessBatch should find nothing left to backfill.
	n, err = worker.ProcessBatch(ctx)
	if err != nil || n != 0 {
		t.Fatalf("expected 0 jobs on second idle pass, got n=%d err=%v", n, err)
	}

	var embCount int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM embeddings WHERE model = 'embedding-gemma'`).Scan(&embCount); err != nil {
		t.Fatalf("count embeddings: %v", err)
	}
	if embCount != 1 {
		t.Fatalf("expected 1 backfilled embedding, got %d", embCount)
	}
}

func TestEmbeddingWorker_IdleBackfillCooldownAndCursor(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	// Ingest initial fact without embedding config.
	if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "backfill-cooldown-1",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "bc-c1", Kind: knowledge.ContentKindText, TextBody: "Near park"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "bc-c1", FactKey: "note", FactType: knowledge.FactTypeStatement, ValueText: strPtr("near park")},
		},
	}); err != nil {
		t.Fatalf("ingest 1: %v", err)
	}

	embedder := &fakeFactEmbedder{}
	worker := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model:            "embedding-gemma",
		Dims:             4,
		BackfillInterval: 150 * time.Millisecond,
	})

	// Pass 1 discovers and embeds the first fact.
	n, err := worker.ProcessBatch(ctx)
	if err != nil || n != 1 {
		t.Fatalf("pass 1 failed: n=%d err=%v", n, err)
	}
	// Pass 2 observes 0 remaining facts and arms the cooldown timer.
	n, err = worker.ProcessBatch(ctx)
	if err != nil || n != 0 {
		t.Fatalf("pass 2 failed: n=%d err=%v", n, err)
	}

	// Ingest a second fact without embedding config while inside the cooldown window.
	if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "backfill-cooldown-2",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "bc-c2", Kind: knowledge.ContentKindText, TextBody: "Sea view"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "bc-c2", FactKey: "note", FactType: knowledge.FactTypeStatement, ValueText: strPtr("sea view")},
		},
	}); err != nil {
		t.Fatalf("ingest 2: %v", err)
	}

	// Inside BackfillInterval, idle ProcessBatch must skip scanning completely.
	n, err = worker.ProcessBatch(ctx)
	if err != nil || n != 0 {
		t.Fatalf("expected cooldown to suppress idle backfill, got n=%d err=%v", n, err)
	}

	// After BackfillInterval elapses, the cursor-based scan discovers only the new fact.
	time.Sleep(180 * time.Millisecond)
	n, err = worker.ProcessBatch(ctx)
	if err != nil || n != 1 {
		t.Fatalf("expected post-cooldown backfill to process 1 new fact, got n=%d err=%v", n, err)
	}

	var embCount int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM embeddings WHERE model = 'embedding-gemma'`).Scan(&embCount); err != nil {
		t.Fatalf("count embeddings: %v", err)
	}
	if embCount != 2 {
		t.Fatalf("expected 2 total embeddings, got %d", embCount)
	}
}

func TestEmbeddingWorker_CancelledJobNotReEnqueuedByIdleBackfill(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("embedding-gemma", 4)
	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "cancel-embed-doc",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "c1", Kind: knowledge.ContentKindText, TextBody: "Balcony"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "c1", FactKey: "feature", FactType: knowledge.FactTypeStatement, ValueText: strPtr("balcony")},
		},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}

	jobsRes, err := svc.ListJobs(ctx, knowledge.ListJobsFilter{JobKind: "embed_fact", Status: "pending"})
	if err != nil || len(jobsRes.Jobs) != 1 {
		t.Fatalf("expected 1 pending embed_fact job, got %+v err=%v", jobsRes, err)
	}

	if _, err := svc.CancelJob(ctx, jobsRes.Jobs[0].ID, "skip embedding"); err != nil {
		t.Fatalf("cancel embed_fact job: %v", err)
	}

	embedder := &fakeFactEmbedder{}
	worker := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model: "embedding-gemma",
		Dims:  4,
	})

	n, err := worker.ProcessBatch(ctx)
	if err != nil || n != 0 {
		t.Fatalf("expected cancelled embed_fact job to stay cancelled on idle pass, got n=%d err=%v", n, err)
	}

	// Explicit retry brings it back to pending so the worker processes it.
	if _, err := svc.RetryJob(ctx, jobsRes.Jobs[0].ID); err != nil {
		t.Fatalf("retry cancelled embed_fact job: %v", err)
	}
	n, err = worker.ProcessBatch(ctx)
	if err != nil || n != 1 {
		t.Fatalf("expected retried embed_fact job to process, got n=%d err=%v", n, err)
	}
}

func TestEmbeddingWorker_RetryAndSingleItemFallback(t *testing.T) {
	svc, _ := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("embedding-gemma", 4)

	_, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:     "fallback-doc",
		SourceRevision: "r1",
		Contents: []knowledge.ContentInput{
			{ContentHash: "c1", Kind: knowledge.ContentKindText, TextBody: "data"},
		},
		DeterministicFacts: []knowledge.FactInput{
			{ContentHash: "c1", FactKey: "good", FactType: knowledge.FactTypeStatement, ValueText: strPtr("valid text")},
			{ContentHash: "c1", FactKey: "bad", FactType: knowledge.FactTypeStatement, ValueText: strPtr("poison input")},
		},
	})
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}

	embedder := &fakeFactEmbedder{
		fn: func(_ context.Context, req llmclient.EmbeddingsRequest) ([][]float32, error) {
			for _, in := range req.Input {
				if strings.Contains(in, "poison") {
					return nil, &llmclient.APIError{StatusCode: http.StatusBadRequest, Code: "invalid_input", Message: "bad text"}
				}
			}
			out := make([][]float32, len(req.Input))
			for i := range req.Input {
				out[i] = []float32{1, 0, 0, 0}
			}
			return out, nil
		},
	}

	worker := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model:     "embedding-gemma",
		Dims:      4,
		RetryBase: 10 * time.Millisecond,
	})

	_, err = worker.ProcessBatch(ctx)
	if err == nil {
		t.Fatalf("expected error from poison item")
	}

	// One valid fact should complete via single-item fallback, and only the poison fact should fail.
	jobsRes, err := svc.ListJobs(ctx, knowledge.ListJobsFilter{JobKind: "embed_fact"})
	if err != nil {
		t.Fatalf("list jobs: %v", err)
	}
	if jobsRes.Counts["completed"] != 1 || jobsRes.Counts["failed"] != 1 {
		t.Fatalf("expected 1 completed and 1 failed job, got %v", jobsRes.Counts)
	}
}

func TestEmbeddingWorker_LargeBatchChunkingAndConcurrency(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()

	svc.SetEmbeddingConfig("embedding-gemma", 4)

	// Ingest 2 documents totaling 100 facts (75 unique + 25 duplicates).
	var factsDoc1 []knowledge.FactInput
	for i := 0; i < 75; i++ {
		val := fmt.Sprintf("feature-%03d", i)
		factsDoc1 = append(factsDoc1, knowledge.FactInput{
			ContentHash: "c-chunk-1",
			FactKey:     "feature",
			FactType:    knowledge.FactTypeStatement,
			ValueText:   &val,
		})
	}
	if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:         "chunk-doc-1",
		Source:             "test",
		SourceRevision:     "r1",
		Contents:           []knowledge.ContentInput{{ContentHash: "c-chunk-1", Kind: knowledge.ContentKindText, TextBody: "doc1"}},
		DeterministicFacts: factsDoc1,
	}); err != nil {
		t.Fatalf("ingest doc1: %v", err)
	}

	var factsDoc2 []knowledge.FactInput
	for i := 0; i < 25; i++ {
		val := fmt.Sprintf("feature-%03d", i)
		factsDoc2 = append(factsDoc2, knowledge.FactInput{
			ContentHash: "c-chunk-2",
			FactKey:     "feature",
			FactType:    knowledge.FactTypeStatement,
			ValueText:   &val,
		})
	}
	if _, err := svc.IngestRevision(ctx, knowledge.IngestRevisionRequest{
		DocumentID:         "chunk-doc-2",
		Source:             "test",
		SourceRevision:     "r1",
		Contents:           []knowledge.ContentInput{{ContentHash: "c-chunk-2", Kind: knowledge.ContentKindText, TextBody: "doc2"}},
		DeterministicFacts: factsDoc2,
	}); err != nil {
		t.Fatalf("ingest doc2: %v", err)
	}

	embedder := &fakeFactEmbedder{}
	worker := knowledge.NewEmbeddingWorker(svc, embedder, nil, knowledge.EmbeddingWorkerConfig{
		Model:       "embedding-gemma",
		Dims:        4,
		BatchSize:   256,
		Concurrency: 2,
	})

	n, err := worker.ProcessBatch(ctx)
	if err != nil || n != 100 {
		t.Fatalf("ProcessBatch failed: n=%d err=%v", n, err)
	}
	if len(embedder.calls) != 2 {
		t.Fatalf("expected 2 chunked /v1/embeddings calls (64 + 11), got %d", len(embedder.calls))
	}
	if len(embedder.calls[0].Input) != llmclient.MaxEmbeddingBatchSize || len(embedder.calls[1].Input) != 11 {
		t.Fatalf("unexpected chunk sizes: %d, %d", len(embedder.calls[0].Input), len(embedder.calls[1].Input))
	}

	var embCount int
	if err := pool.QueryRow(ctx, `SELECT COUNT(*) FROM embeddings WHERE target_kind = 'fact' AND model = 'embedding-gemma'`).Scan(&embCount); err != nil {
		t.Fatalf("count embeddings: %v", err)
	}
	if embCount != 100 {
		t.Fatalf("expected 100 stored embeddings, got %d", embCount)
	}
}
