package knowledge_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"strings"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/knowledge"
	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

type imageBatchFake struct {
	stage3FakeBatchClient
	uploads                                      [][]llmclient.BatchRequestLine
	failUpload, failEmbed, completed, failResult bool
	embedded                                     int
	image, other                                 string
}

func (c *imageBatchFake) FetchImageAsDataURI(context.Context, string, string) (string, error) {
	return "", errors.New("unexpected external image")
}

func (c *imageBatchFake) ResolveMediaURL(_ context.Context, ref string) (string, error) {
	return "https://example.org/" + strings.TrimPrefix(ref, "media://sha256/"), nil
}

func (c *imageBatchFake) FetchMediaAsDataURI(_ context.Context, ref, mime string) (string, error) {
	if strings.HasSuffix(ref, "ff") {
		return c.other, nil
	}
	return c.image, nil
}

func (c *imageBatchFake) EmbedImages(_ context.Context, inputs []string) ([][]float32, error) {
	if c.failEmbed {
		return nil, errors.New("gateway offline")
	}
	c.embedded += len(inputs)
	out := make([][]float32, len(inputs))
	for i := range out {
		out[i] = make([]float32, 768)
		out[i][0] = 1
	}
	return out, nil
}

func (c *imageBatchFake) UploadBatchFile(_ context.Context, id string, lines []llmclient.BatchRequestLine) (string, error) {
	c.uploads = append(c.uploads, lines)
	if c.failUpload {
		return "", errors.New("lost connection")
	}
	return "file-" + id, nil
}

func (c *imageBatchFake) GetBatch(ctx context.Context, id string) (llmclient.BatchStatus, error) {
	if c.completed {
		return llmclient.BatchStatus{ID: id, Status: "completed", OutputFileID: "done"}, nil
	}
	return c.stage3FakeBatchClient.GetBatch(ctx, id)
}

func (c *imageBatchFake) DownloadBatchOutput(context.Context, string) ([]llmclient.BatchOutputLine, error) {
	var out []llmclient.BatchOutputLine
	for _, line := range c.uploads[len(c.uploads)-1] {
		if c.failResult {
			out = append(out, llmclient.BatchOutputLine{CustomID: line.CustomID, ErrorCode: "failed"})
			continue
		}
		out = append(out, llmclient.BatchOutputLine{CustomID: line.CustomID, StatusCode: 200, Content: `{"facts":[{"fact_key":"feature","fact_type":"statement","polarity":"positive","value_text":"desk"}]}`})
	}
	return out, nil
}

func photoURI(t *testing.T, level uint8) string {
	img := image.NewGray(image.Rect(0, 0, 64, 64))
	for y := range 64 {
		for x := range 64 {
			img.SetGray(x, y, color.Gray{Y: level + uint8(x/2)})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

func addImages(t *testing.T, svc *knowledge.Service, id string, ids ...int) {
	t.Helper()
	var photos []knowledge.ContentInput
	for i, v := range ids {
		sha := fmt.Sprintf("%064x", v)
		photos = append(photos, knowledge.ContentInput{ContentHash: "sha256:" + sha, Kind: knowledge.ContentKindImage, MediaRef: "media://sha256/" + sha, Role: "photo", Position: int32(i)})
	}
	if _, err := svc.IngestRevision(context.Background(), knowledge.IngestRevisionRequest{DocumentID: id, Source: "test", SourceRevision: "v1", Contents: photos}); err != nil {
		t.Fatal(err)
	}
}

func imageProfile(t *testing.T, svc *knowledge.Service, threshold float64) {
	t.Helper()
	cfg, _ := json.Marshal(knowledge.ProfileConfig{Extractor: "vlm", ExecutionMode: "batch", Model: "vision", PreferNewDocuments: true, ImageDedupCosine: threshold})
	if _, err := svc.UpsertProfile(context.Background(), knowledge.ExtractionProfile{Name: "images", Version: 1, ContentKind: "image", Active: true, Config: cfg}); err != nil {
		t.Fatal(err)
	}
}

func TestBatchPriorityAndFairness(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()
	imageProfile(t, svc, 0)
	addImages(t, svc, "old", 1, 2, 3, 4, 5)
	addImages(t, svc, "new", 6, 7, 8, 9, 10)
	addImages(t, svc, "delayed", 11)
	_, err := pool.Exec(ctx, `UPDATE extraction_jobs SET next_run_at=now()+interval '10 min' WHERE document_id='delayed'`)
	if err != nil {
		t.Fatal(err)
	}
	worker := knowledge.NewBatchExtractionWorker(svc, &imageBatchFake{}, nil, knowledge.BatchWorkerConfig{MaxBatchSize: 5})
	if n, err := worker.CollectOnce(ctx); n != 1 || err != nil {
		t.Fatalf("collect %d, %v", n, err)
	}
	var recent, old, delayed int
	err = pool.QueryRow(ctx, `select count(*) filter(where document_id='new'),count(*) filter(where document_id='old'),count(*) filter(where document_id='delayed') from extraction_batch_items`).Scan(&recent, &old, &delayed)
	if err != nil || recent != 4 || old != 1 || delayed != 0 {
		t.Fatalf("new=%d old=%d delayed=%d err=%v", recent, old, delayed, err)
	}
}

func TestBatchImageDedupRestartAndPreviousResult(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()
	imageProfile(t, svc, .995)
	addImages(t, svc, "doc1", 1, 2)
	addImages(t, svc, "doc2", 3)
	addImages(t, svc, "different", 255)
	client := &imageBatchFake{failUpload: true, image: photoURI(t, 20), other: photoURI(t, 120)}
	newWorker := func() *knowledge.BatchExtractionWorker {
		return knowledge.NewBatchExtractionWorker(svc, client, nil, knowledge.BatchWorkerConfig{})
	}
	if _, err := newWorker().CollectOnce(ctx); err == nil || !strings.Contains(err.Error(), "lost connection") {
		t.Fatalf("expected upload interruption, got %v", err)
	}
	client.failUpload = false
	if _, err := newWorker().PollOnce(ctx); err != nil {
		t.Fatal(err)
	}
	if len(client.uploads) != 2 || len(client.uploads[0]) != 2 || len(client.uploads[1]) != 2 || client.embedded != 4 {
		t.Fatalf("unexpected upload plan %+v, embeds=%d", client.uploads, client.embedded)
	}
	client.completed = true
	if _, err := newWorker().PollOnce(ctx); err != nil {
		t.Fatal(err)
	}
	var done, reused int
	if err := pool.QueryRow(ctx, `select count(*),count(representative_id) from extraction_batch_items where status='completed'`).Scan(&done, &reused); err != nil || done != 4 || reused != 2 {
		t.Fatalf("done %d reused %d err %v", done, reused, err)
	}
	addImages(t, svc, "later", 4)
	if _, err := newWorker().CollectOnce(ctx); err != nil {
		t.Fatal(err)
	}
	if len(client.uploads) != 2 {
		t.Fatalf("cached result triggered another upload")
	}
	snap, err := svc.GetDocument(ctx, "later", nil, false)
	if err != nil || len(snap.Facts) != 1 || *snap.Facts[0].ValueText != "desk" {
		t.Fatalf("cached facts %+v %v", snap, err)
	}
	if err := pool.QueryRow(ctx, `select count(*) from extraction_batch_items where reused_hash is not null and status='completed'`).Scan(&reused); err != nil || reused != 1 {
		t.Fatalf("cached %d %v", reused, err)
	}
}

func TestBatchImageDedupUnavailable(t *testing.T) {
	svc, _ := openTestService(t)
	imageProfile(t, svc, .995)
	addImages(t, svc, "doc1", 1, 2)
	client := &imageBatchFake{failEmbed: true, image: photoURI(t, 20)}
	w := knowledge.NewBatchExtractionWorker(svc, client, nil, knowledge.BatchWorkerConfig{})
	if _, err := w.CollectOnce(context.Background()); err != nil {
		t.Fatal(err)
	}
	if len(client.uploads) != 1 || len(client.uploads[0]) != 2 {
		t.Fatal("missing vectors suppressed images")
	}
}

func TestBatchImageRetriesReuseVectors(t *testing.T) {
	svc, pool := openTestService(t)
	ctx := context.Background()
	imageProfile(t, svc, .995)
	addImages(t, svc, "doc", 1, 2)
	client := &imageBatchFake{image: photoURI(t, 30)}
	w := knowledge.NewBatchExtractionWorker(svc, client, nil, knowledge.BatchWorkerConfig{})
	if _, err := w.CollectOnce(ctx); err != nil {
		t.Fatal(err)
	}
	client.completed, client.failResult = true, true
	if _, err := w.PollOnce(ctx); err != nil {
		t.Fatal(err)
	}
	tag, err := pool.Exec(ctx, `update extraction_jobs set next_run_at=now() where status='pending' and job_kind='extract_facts'`)
	if err != nil || tag.RowsAffected() != 2 {
		t.Fatalf("representative and duplicate should both retry: %v %v", tag, err)
	}
	client.completed, client.failResult = false, false
	if _, err := w.CollectOnce(ctx); err != nil {
		t.Fatal(err)
	}
	if len(client.uploads) != 2 || len(client.uploads[1]) != 1 || client.embedded != 2 {
		t.Fatalf("unexpected retry or duplicate embedding calls: %+v", client)
	}
}
