package llmclient

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestExtractGLiNER_Success(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/chat/completions" {
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Fatalf("expected bearer header, got %q", got)
		}

		var req GLiNERRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Fatalf("decode req: %v", err)
		}
		if req.Model != DefaultGLiNERModel {
			t.Fatalf("unexpected model: %q", req.Model)
		}
		if len(req.Messages) != 1 || req.Messages[0].Role != "user" {
			t.Fatalf("unexpected messages: %+v", req.Messages)
		}
		if req.Threshold != 0.6 || !req.IncludeConfidence || !req.IncludeSpans {
			t.Fatalf("unexpected options: %+v", req)
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "chatcmpl-test",
			"object": "chat.completion",
			"model":  DefaultGLiNERModel,
			"choices": []map[string]any{
				{
					"index":         0,
					"finish_reason": "stop",
					"message": map[string]any{
						"role":    "assistant",
						"content": `{"entities":{"feature":[{"text":"balcony","confidence":0.94}]}}`,
					},
				},
			},
		})
	}))
	defer srv.Close()

	client := NewClient(Config{
		BaseURL: srv.URL,
		APIKey:  "test-key",
	})
	out, err := client.ExtractGLiNER(
		context.Background(),
		"Sunny studio with balcony",
		map[string]any{"entities": []string{"feature"}},
		0.6,
		true,
		true,
	)
	if err != nil {
		t.Fatalf("ExtractGLiNER error: %v", err)
	}
	entities, ok := out["entities"].(map[string]any)
	if !ok {
		t.Fatalf("expected entities map, got %#v", out)
	}
	if _, ok := entities["feature"]; !ok {
		t.Fatalf("expected feature entity, got %#v", entities)
	}
}

func TestExtractGLiNER_Busy429IsRetryable(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"GLiNER is busy.","type":"invalid_request_error","code":"busy"}}`))
	}))
	defer srv.Close()

	client := NewClient(Config{BaseURL: srv.URL})
	_, err := client.ExtractGLiNER(context.Background(), "hello", map[string]any{"entities": []string{"x"}}, 0.5, false, false)
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected APIError, got %v", err)
	}
	if !apiErr.IsRetryable() || apiErr.Code != "busy" {
		t.Fatalf("expected retryable busy error, got %+v", apiErr)
	}
}

func TestChatCompletions_ModelOverrideAndResponseFormat(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Fatalf("decode req: %v", err)
		}
		_, _ = w.Write([]byte(`{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"{\"facts\":[]}"}}]}`))
	}))
	defer srv.Close()

	client := NewClient(Config{BaseURL: srv.URL, Model: "default-model"})
	out, err := client.ChatCompletions(context.Background(), map[string]any{
		"model":    "qwen2.5-vl-72b",
		"messages": []map[string]any{{"role": "user", "content": "hi"}},
	})
	if err != nil {
		t.Fatalf("ChatCompletions: %v", err)
	}
	if out != `{"facts":[]}` {
		t.Fatalf("unexpected content: %q", out)
	}
	if gotBody["model"] != "qwen2.5-vl-72b" {
		t.Fatalf("expected model override, got %v", gotBody["model"])
	}
}

func TestFetchImageAsDataURI(t *testing.T) {
	imgBytes := []byte("\x89PNG\r\n\x1a\nfake-png-bytes")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/png; charset=binary")
		_, _ = w.Write(imgBytes)
	}))
	defer srv.Close()

	client := NewClient(Config{BaseURL: srv.URL})

	uri, err := client.FetchImageAsDataURI(context.Background(), srv.URL+"/photo.png", "")
	if err != nil {
		t.Fatalf("FetchImageAsDataURI: %v", err)
	}
	if len(uri) == 0 || uri[:len("data:image/png;base64,")] != "data:image/png;base64," {
		t.Fatalf("unexpected data URI: %q", uri)
	}

	// Reject local file paths for security.
	if _, err := client.FetchImageAsDataURI(context.Background(), "/etc/passwd", ""); err == nil {
		t.Fatalf("expected error for local file path")
	}
	if _, err := client.FetchImageAsDataURI(context.Background(), "file:///etc/passwd", ""); err == nil {
		t.Fatalf("expected error for file:// URI")
	}
}
