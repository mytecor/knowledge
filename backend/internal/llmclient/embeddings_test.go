package llmclient_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mytecor/knowledge/backend/internal/llmclient"
)

func TestCreateEmbeddings_SuccessAndOrdering(t *testing.T) {
	var gotAuth string
	var gotReq llmclient.EmbeddingsRequest

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/embeddings" || r.Method != http.MethodPost {
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		gotAuth = r.Header.Get("Authorization")
		if err := json.NewDecoder(r.Body).Decode(&gotReq); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		// Intentionally return indices out of order to verify reordering.
		_, _ = w.Write([]byte(`{
			"object": "list",
			"model": "embedding",
			"data": [
				{"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
				{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}
			]
		}`))
	}))
	defer srv.Close()

	client := llmclient.NewClient(llmclient.Config{
		BaseURL: srv.URL,
		APIKey:  "secret-key",
		Model:   "embedding",
	})

	vecs, err := client.CreateEmbeddings(context.Background(), llmclient.EmbeddingsRequest{
		Input:      []string{"feature: balcony", "location: downtown"},
		Dimensions: 3,
		TaskType:   llmclient.TaskTypeRetrievalDocument,
		Truncate:   true,
	})
	if err != nil {
		t.Fatalf("CreateEmbeddings failed: %v", err)
	}
	if gotAuth != "Bearer secret-key" {
		t.Fatalf("unexpected auth header: %q", gotAuth)
	}
	if gotReq.Model != "embedding" || gotReq.Dimensions != 3 || gotReq.TaskType != "RETRIEVAL_DOCUMENT" || !gotReq.Truncate || gotReq.EncodingFormat != "float" {
		t.Fatalf("unexpected request payload: %+v", gotReq)
	}
	if len(vecs) != 2 || vecs[0][0] != 0.1 || vecs[1][0] != 0.4 {
		t.Fatalf("unexpected vectors ordering: %+v", vecs)
	}
}

func TestCreateEmbeddings_APIErrorsAndLimits(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"code":"rate_limit","message":"busy"}}`))
	}))
	defer srv.Close()

	client := llmclient.NewClient(llmclient.Config{BaseURL: srv.URL, Model: "embedding"})

	_, err := client.CreateEmbeddings(context.Background(), llmclient.EmbeddingsRequest{
		Input: []string{"hello"},
	})
	var apiErr *llmclient.APIError
	if !errors.As(err, &apiErr) || !apiErr.IsRetryable() || apiErr.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("expected retryable 429 APIError, got %v", err)
	}

	tooMany := make([]string, llmclient.MaxEmbeddingBatchSize+1)
	for i := range tooMany {
		tooMany[i] = "x"
	}
	if _, err := client.CreateEmbeddings(context.Background(), llmclient.EmbeddingsRequest{Input: tooMany}); err == nil {
		t.Fatalf("expected error for batch size exceeding %d", llmclient.MaxEmbeddingBatchSize)
	}
}

func TestImageEmbeddingGatewayFormat(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model      string
			Dimensions int
			Input      []struct {
				Parts []struct {
					InlineData struct{ MimeType, Data string }
				}
			}
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || r.URL.Path != "/v1/embeddings" || body.Model != "embedding" || body.Dimensions != 768 || len(body.Input) != 1 || len(body.Input[0].Parts) != 1 {
			t.Errorf("invalid image request: %+v, %v", body, err)
			w.WriteHeader(400)
			return
		}
		blob := body.Input[0].Parts[0].InlineData
		if blob.MimeType != "image/jpeg" || blob.Data != "AQI=" {
			t.Errorf("unexpected image part: %+v", blob)
		}
		_, _ = w.Write([]byte(`{"model":"embedding","data":[{"index":0,"embedding":[0.4,0.5]}]}`))
	}))
	defer srv.Close()
	c := llmclient.NewClient(llmclient.Config{BaseURL: srv.URL})
	if _, err := c.EmbedImages(context.Background(), []string{"data:image/jpeg;base64,AQI="}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.EmbedImages(context.Background(), []string{"https://external.invalid/x"}); err == nil {
		t.Fatal("unexpected URL accepted")
	}
}
