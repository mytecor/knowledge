package llmclient

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBatchClient_FullLifecycle(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/batches/prepare":
			_ = json.NewEncoder(w).Encode(map[string]string{"id": "batch-ws-1", "model": "gpt-4o-mini"})
		case r.Method == http.MethodPost && r.URL.Path == "/v1/files":
			if got := r.FormValue("purpose"); got != "batch" {
				t.Errorf("expected purpose=batch, got %q", got)
			}
			if got := r.FormValue("workspace_id"); got != "batch-ws-1" {
				t.Errorf("expected workspace_id=batch-ws-1, got %q", got)
			}
			f, _, err := r.FormFile("file")
			if err != nil {
				t.Errorf("missing file part: %v", err)
				return
			}
			defer f.Close()
			raw, _ := io.ReadAll(f)
			if !strings.Contains(string(raw), `"custom_id":"1"`) {
				t.Errorf("unexpected jsonl body: %s", string(raw))
			}
			_ = json.NewEncoder(w).Encode(map[string]string{"id": "file-in-1"})
		case r.Method == http.MethodPost && r.URL.Path == "/v1/batches":
			if got := r.Header.Get("Idempotency-Key"); got != "batch-ws-1" {
				t.Errorf("expected Idempotency-Key=batch-ws-1, got %q", got)
			}
			if got := r.Header.Get("X-LLM-Priority"); got != "background" {
				t.Errorf("expected X-LLM-Priority=background, got %q", got)
			}
			_ = json.NewEncoder(w).Encode(map[string]string{"id": "batch-ws-1", "status": "in_progress"})
		case r.Method == http.MethodGet && r.URL.Path == "/v1/batches/batch-ws-1":
			_ = json.NewEncoder(w).Encode(map[string]string{
				"id":             "batch-ws-1",
				"status":         "completed",
				"output_file_id": "file-out-1",
			})
		case r.Method == http.MethodGet && r.URL.Path == "/v1/files/file-out-1/content":
			line1 := `{"custom_id":"1","response":{"status_code":200,"body":{"choices":[{"message":{"content":"{\"facts\":[{\"fact_key\":\"feature\",\"fact_type\":\"statement\",\"polarity\":\"positive\",\"value_text\":\"balcony\"}]}"}}]}}}`
			line2 := `{"custom_id":"2","error":{"code":"upstream_failed","message":"boom"}}`
			_, _ = io.WriteString(w, line1+"\n"+line2+"\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	c := NewClient(Config{BaseURL: srv.URL})
	ctx := context.Background()

	prep, err := c.PrepareBatch(ctx, "gpt-4o-mini")
	if err != nil || prep.ID != "batch-ws-1" {
		t.Fatalf("PrepareBatch: prep=%+v err=%v", prep, err)
	}

	fileID, err := c.UploadBatchFile(ctx, prep.ID, []BatchRequestLine{
		{CustomID: "1", Body: map[string]any{"model": prep.Model, "messages": []ChatMessage{{Role: "user", Content: "hi"}}}},
	})
	if err != nil || fileID != "file-in-1" {
		t.Fatalf("UploadBatchFile: fileID=%q err=%v", fileID, err)
	}

	st, err := c.CreateBatch(ctx, prep.ID, fileID, "/v1/chat/completions")
	if err != nil || st.Status != "in_progress" {
		t.Fatalf("CreateBatch: st=%+v err=%v", st, err)
	}

	st, err = c.GetBatch(ctx, st.ID)
	if err != nil || st.Status != "completed" || st.OutputFileID != "file-out-1" {
		t.Fatalf("GetBatch: st=%+v err=%v", st, err)
	}

	lines, err := c.DownloadBatchOutput(ctx, st.OutputFileID)
	if err != nil || len(lines) != 2 {
		t.Fatalf("DownloadBatchOutput: lines=%+v err=%v", lines, err)
	}
	if !lines[0].OK() || !strings.Contains(lines[0].Content, "balcony") {
		t.Fatalf("unexpected line 0: %+v", lines[0])
	}
	if lines[1].OK() || lines[1].ErrorCode != "upstream_failed" {
		t.Fatalf("unexpected line 1: %+v", lines[1])
	}
}
