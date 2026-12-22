package llmclient

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"net/http"
	"net/http/httptest"
	"strings"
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

func TestFetchImageAsDataURI_GIFTranscodedToPNG(t *testing.T) {
	img := image.NewPaletted(image.Rect(0, 0, 2, 2), color.Palette{color.Black, color.White})
	img.SetColorIndex(0, 0, 1)
	var gifBuf bytes.Buffer
	if err := gif.Encode(&gifBuf, img, nil); err != nil {
		t.Fatalf("encode gif: %v", err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/gif")
		_, _ = w.Write(gifBuf.Bytes())
	}))
	defer srv.Close()

	client := NewClient(Config{BaseURL: srv.URL})
	uri, err := client.FetchImageAsDataURI(context.Background(), srv.URL+"/anim.gif", "image/gif")
	if err != nil {
		t.Fatalf("FetchImageAsDataURI gif: %v", err)
	}
	const prefix = "data:image/png;base64,"
	if !strings.HasPrefix(uri, prefix) {
		t.Fatalf("expected gif normalized to png data URI, got prefix %q", uri[:min(len(uri), 40)])
	}
	raw, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(uri, prefix))
	if err != nil {
		t.Fatalf("decode base64 png: %v", err)
	}
	decoded, err := png.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("decode normalized png: %v", err)
	}
	if decoded.Bounds().Dx() != 2 || decoded.Bounds().Dy() != 2 {
		t.Fatalf("unexpected decoded png bounds: %v", decoded.Bounds())
	}
}

func TestMediaSHA256Resolver(t *testing.T) {
	const sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	const mediaRef = "media://sha256/" + sha

	var gotPresignAuth, gotGetAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/media/"+sha+"/presign":
			gotPresignAuth = r.Header.Get("Authorization")
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"url":"https://s3.example.test/signed/` + sha + `"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/v1/media/"+sha:
			gotGetAuth = r.Header.Get("Authorization")
			w.Header().Set("Content-Type", "image/jpeg")
			_, _ = w.Write([]byte{0xFF, 0xD8, 0xFF, 0xD9})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client := NewClient(Config{
		MediaBaseURL: srv.URL,
		MediaAPIKey:  "secret-media-token",
	})

	resolved, err := client.ResolveMediaURL(context.Background(), mediaRef)
	if err != nil {
		t.Fatalf("ResolveMediaURL: %v", err)
	}
	if resolved != "https://s3.example.test/signed/"+sha {
		t.Fatalf("unexpected resolved URL: %q", resolved)
	}
	if gotPresignAuth != "Bearer secret-media-token" {
		t.Fatalf("expected Bearer auth on presign, got %q", gotPresignAuth)
	}

	uri, err := client.FetchMediaAsDataURI(context.Background(), mediaRef, "image/jpeg")
	if err != nil {
		t.Fatalf("FetchMediaAsDataURI: %v", err)
	}
	if !strings.HasPrefix(uri, "data:image/jpeg;base64,") {
		t.Fatalf("unexpected data URI: %q", uri)
	}
	if gotGetAuth != "Bearer secret-media-token" {
		t.Fatalf("expected Bearer auth on GET, got %q", gotGetAuth)
	}

	// MediaPublicURL bypasses /presign.
	pubClient := NewClient(Config{MediaPublicURL: "https://media.example.test"})
	pubURL, err := pubClient.ResolveMediaURL(context.Background(), mediaRef)
	if err != nil {
		t.Fatalf("ResolveMediaURL public: %v", err)
	}
	if pubURL != "https://media.example.test/v1/media/"+sha {
		t.Fatalf("unexpected public URL: %q", pubURL)
	}

	// Reject malformed hashes.
	if _, err := client.ResolveMediaURL(context.Background(), "media://sha256/not-a-sha"); err == nil {
		t.Fatalf("expected error for malformed sha256")
	}
	if _, err := client.FetchMediaAsDataURI(context.Background(), "media://sha256/UPPER", ""); err == nil {
		t.Fatalf("expected error for uppercase/short sha256")
	}
}

func TestFetchImageAsDataURIWithMaxDim(t *testing.T) {
	// Create a 1200x800 JPEG image.
	big := image.NewRGBA(image.Rect(0, 0, 1200, 800))
	var bigBuf bytes.Buffer
	if err := jpeg.Encode(&bigBuf, big, &jpeg.Options{Quality: 90}); err != nil {
		t.Fatalf("encode big jpeg: %v", err)
	}
	bigBytes := bigBuf.Bytes()

	// Create a small 200x100 JPEG image (should not be re-encoded).
	small := image.NewRGBA(image.Rect(0, 0, 200, 100))
	var smallBuf bytes.Buffer
	if err := jpeg.Encode(&smallBuf, small, &jpeg.Options{Quality: 90}); err != nil {
		t.Fatalf("encode small jpeg: %v", err)
	}
	smallBytes := smallBuf.Bytes()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/jpeg")
		switch r.URL.Path {
		case "/big.jpg":
			_, _ = w.Write(bigBytes)
		case "/small.jpg":
			_, _ = w.Write(smallBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	client := NewClient(Config{})

	uriBig, err := client.FetchImageAsDataURIWithMaxDim(context.Background(), srv.URL+"/big.jpg", "image/jpeg", 512)
	if err != nil {
		t.Fatalf("FetchImageAsDataURIWithMaxDim big: %v", err)
	}
	const jpegPrefix = "data:image/jpeg;base64,"
	if !strings.HasPrefix(uriBig, jpegPrefix) {
		t.Fatalf("expected jpeg data URI, got prefix %q", uriBig[:min(30, len(uriBig))])
	}
	decoded, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(uriBig, jpegPrefix))
	if err != nil {
		t.Fatalf("decode base64: %v", err)
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(decoded))
	if err != nil {
		t.Fatalf("decode resized jpeg config: %v", err)
	}
	if cfg.Width != 512 || cfg.Height != 341 {
		t.Fatalf("expected 512x341, got %dx%d", cfg.Width, cfg.Height)
	}

	uriSmall, err := client.FetchImageAsDataURIWithMaxDim(context.Background(), srv.URL+"/small.jpg", "image/jpeg", 512)
	if err != nil {
		t.Fatalf("FetchImageAsDataURIWithMaxDim small: %v", err)
	}
	decodedSmall, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(uriSmall, jpegPrefix))
	if err != nil {
		t.Fatalf("decode small base64: %v", err)
	}
	if !bytes.Equal(decodedSmall, smallBytes) {
		t.Fatalf("expected small image bytes to pass through untouched")
	}
}
