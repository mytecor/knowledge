package knowledge_test

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
)

func addImages(t *testing.T, svc *knowledge.Service, id string, ids ...int) {
	t.Helper()
	var photos []knowledge.ContentInput
	for i, v := range ids {
		sha := fmt.Sprintf("%064x", v)
		photos = append(photos, knowledge.ContentInput{ContentHash: "sha256:" + sha, Kind: knowledge.ContentKindImage, MediaRef: "https://example.test/" + sha, Role: "photo", Position: int32(i)})
	}
	if _, err := svc.IngestRevision(context.Background(), knowledge.IngestRevisionRequest{DocumentID: id, Source: "test", SourceRevision: "v1", Contents: photos}); err != nil {
		t.Fatal(err)
	}
}

func imageProfile(t *testing.T, svc *knowledge.Service) {
	t.Helper()
	cfg, _ := json.Marshal(knowledge.ProfileConfig{Extractor: "vlm", ExecutionMode: "batch", Model: "vision", PreferNewDocuments: true})
	if _, err := svc.UpsertProfile(context.Background(), knowledge.ExtractionProfile{Name: "images", Version: 1, ContentKind: "image", Active: true, Config: cfg}); err != nil {
		t.Fatal(err)
	}
}

func TestBatchPriorityAndFairness(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()
	imageProfile(t, svc)
	addImages(t, svc, "old", 1, 2, 3, 4, 5)
	addImages(t, svc, "new", 6, 7, 8, 9, 10)
	addImages(t, svc, "delayed", 11)
	_, err := pool.Exec(ctx, `UPDATE extraction_jobs SET next_run_at=now()+interval '10 min' WHERE document_id='delayed'`)
	if err != nil {
		t.Fatal(err)
	}
	worker := knowledge.NewBatchExtractionWorker(svc, &stage3FakeBatchClient{}, nil, knowledge.BatchWorkerConfig{MaxBatchSize: 5})
	if n, err := worker.CollectOnce(ctx); n != 1 || err != nil {
		t.Fatalf("collect %d, %v", n, err)
	}
	var recent, old, delayed int
	err = pool.QueryRow(ctx, `select count(*) filter(where document_id='new'),count(*) filter(where document_id='old'),count(*) filter(where document_id='delayed') from extraction_batch_items`).Scan(&recent, &old, &delayed)
	if err != nil || recent != 4 || old != 1 || delayed != 0 {
		t.Fatalf("new=%d old=%d delayed=%d err=%v", recent, old, delayed, err)
	}
}
