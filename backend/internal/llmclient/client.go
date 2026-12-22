package llmclient

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"
)

const DefaultGLiNERModel = "fastino/gliner2.5-multi-v1"

// Config configures the OpenAI-compatible LLM API client.
type Config struct {
	BaseURL        string
	APIKey         string
	Model          string
	HTTPClient     *http.Client
	MediaBaseURL   string
	MediaAPIKey    string
	MediaPublicURL string
}

// GLiNERRequest matches the Chat Completions contract for GLiNER2.5.
type GLiNERRequest struct {
	Model             string         `json:"model"`
	Messages          []ChatMessage  `json:"messages"`
	Schema            map[string]any `json:"schema"`
	Threshold         float64        `json:"threshold,omitempty"`
	IncludeConfidence bool           `json:"include_confidence,omitempty"`
	IncludeSpans      bool           `json:"include_spans,omitempty"`
}

// ChatMessage is a single OpenAI chat message.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatCompletionResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Choices []struct {
		Index        int         `json:"index"`
		FinishReason string      `json:"finish_reason"`
		Message      ChatMessage `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    string `json:"code"`
	} `json:"error,omitempty"`
}

// APIError represents a non-2xx response from the LLM API.
type APIError struct {
	StatusCode int
	Code       string
	Message    string
}

func (e *APIError) Error() string {
	if e.Code != "" {
		return fmt.Sprintf("llm api error (%d %s): %s", e.StatusCode, e.Code, e.Message)
	}
	return fmt.Sprintf("llm api error (%d): %s", e.StatusCode, e.Message)
}

// IsRetryable reports whether the error is transient (e.g., 429 busy or 5xx).
func (e *APIError) IsRetryable() bool {
	return e.StatusCode == http.StatusTooManyRequests || e.StatusCode >= 500
}

// Client calls an OpenAI-compatible LLM API over HTTP.
type Client struct {
	baseURL        string
	apiKey         string
	defaultModel   string
	httpClient     *http.Client
	mediaBaseURL   string
	mediaAPIKey    string
	mediaPublicURL string
}

// NewClient creates a new OpenAI-compatible LLM API client.
func NewClient(cfg Config) *Client {
	model := strings.TrimSpace(cfg.Model)
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 35 * time.Second}
	}
	return &Client{
		baseURL:        strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/"),
		apiKey:         strings.TrimSpace(cfg.APIKey),
		defaultModel:   model,
		httpClient:     httpClient,
		mediaBaseURL:   strings.TrimRight(strings.TrimSpace(cfg.MediaBaseURL), "/"),
		mediaAPIKey:    strings.TrimSpace(cfg.MediaAPIKey),
		mediaPublicURL: strings.TrimRight(strings.TrimSpace(cfg.MediaPublicURL), "/"),
	}
}

// DefaultModel returns the configured default model name.
func (c *Client) DefaultModel() string {
	return c.defaultModel
}

// ChatCompletions sends an OpenAI-compatible /v1/chat/completions request body
// (supporting LLM structured outputs and VLM multimodal messages) and
// returns choices[0].message.content.
func (c *Client) ChatCompletions(ctx context.Context, reqBody map[string]any) (string, error) {
	if c.baseURL == "" {
		return "", errors.New("llm base URL is not configured")
	}
	if len(reqBody) == 0 {
		return "", errors.New("request body is required")
	}

	bodyCopy := make(map[string]any, len(reqBody)+1)
	for k, v := range reqBody {
		bodyCopy[k] = v
	}
	if model, _ := bodyCopy["model"].(string); strings.TrimSpace(model) == "" && c.defaultModel != "" {
		bodyCopy["model"] = c.defaultModel
	}

	payload, err := json.Marshal(bodyCopy)
	if err != nil {
		return "", fmt.Errorf("marshal chat completions request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return "", fmt.Errorf("create request: %w", err)
	}
	c.setCommonHeaders(req, true)

	body, status, err := c.do(req)
	if err != nil {
		return "", err
	}

	var parsed chatCompletionResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		if status >= 400 {
			return "", &APIError{StatusCode: status, Message: strings.TrimSpace(string(body))}
		}
		return "", fmt.Errorf("decode llm api response: %w", err)
	}

	if status >= 400 {
		apiErr := &APIError{StatusCode: status, Message: http.StatusText(status)}
		if parsed.Error != nil {
			apiErr.Code = parsed.Error.Code
			apiErr.Message = parsed.Error.Message
		}
		return "", apiErr
	}

	if len(parsed.Choices) == 0 {
		return "", errors.New("llm api returned empty choices")
	}
	return parsed.Choices[0].Message.Content, nil
}

// ParseMediaSHA256Ref extracts the 64-char lowercase hex SHA-256 hash from
// a canonical media://sha256/<hex> reference.
func ParseMediaSHA256Ref(mediaRef string) (string, bool) {
	const prefix = "media://sha256/"
	trimmed := strings.TrimSpace(mediaRef)
	if !strings.HasPrefix(trimmed, prefix) {
		return "", false
	}
	sha := strings.TrimPrefix(trimmed, prefix)
	if len(sha) != 64 || strings.ToLower(sha) != sha {
		return "", false
	}
	if _, err := hex.DecodeString(sha); err != nil {
		return "", false
	}
	return sha, true
}

// ResolveMediaURL resolves a canonical media://sha256/<hex> reference into an
// external http(s) URL (via MEDIA_PUBLIC_URL or POST {MEDIA_BASE_URL}/v1/media/{sha256}/presign).
func (c *Client) ResolveMediaURL(ctx context.Context, mediaRef string) (string, error) {
	sha, ok := ParseMediaSHA256Ref(mediaRef)
	if !ok {
		return "", fmt.Errorf("invalid media_ref %q (expected media://sha256/<64-hex>)", mediaRef)
	}
	if c.mediaPublicURL != "" {
		return c.mediaPublicURL + "/v1/media/" + sha, nil
	}
	if c.mediaBaseURL == "" {
		return "", fmt.Errorf("media:// reference %q requires MEDIA_BASE_URL or MEDIA_PUBLIC_URL", mediaRef)
	}

	endpoint := c.mediaBaseURL + "/v1/media/" + sha + "/presign"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, nil)
	if err != nil {
		return "", fmt.Errorf("create media presign request: %w", err)
	}
	if c.mediaAPIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.mediaAPIKey)
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("presign media %s: %w", sha, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return "", &APIError{
			StatusCode: resp.StatusCode,
			Message:    fmt.Sprintf("media presign failed (%s): %s", http.StatusText(resp.StatusCode), strings.TrimSpace(string(msg))),
		}
	}

	var parsed struct {
		URL string `json:"url"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&parsed); err != nil {
		return "", fmt.Errorf("decode media presign response: %w", err)
	}
	resolved := strings.TrimSpace(parsed.URL)
	u, err := url.Parse(resolved)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", fmt.Errorf("media presign returned invalid url %q", resolved)
	}
	return resolved, nil
}

// FetchMediaAsDataURI fetches a canonical media://sha256/<hex> object from the
// configured media service and encodes it as a base64 data URI.
func (c *Client) FetchMediaAsDataURI(ctx context.Context, mediaRef string, fallbackMIME string) (string, error) {
	sha, ok := ParseMediaSHA256Ref(mediaRef)
	if !ok {
		return "", fmt.Errorf("invalid media_ref %q (expected media://sha256/<64-hex>)", mediaRef)
	}
	base := c.mediaBaseURL
	if base == "" {
		base = c.mediaPublicURL
	}
	if base == "" {
		return "", fmt.Errorf("media:// reference %q requires MEDIA_BASE_URL or MEDIA_PUBLIC_URL", mediaRef)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/v1/media/"+sha, nil)
	if err != nil {
		return "", fmt.Errorf("create media fetch request: %w", err)
	}
	if c.mediaAPIKey != "" && base == c.mediaBaseURL {
		req.Header.Set("Authorization", "Bearer "+c.mediaAPIKey)
	}
	return c.fetchImageRequestAsDataURI(ctx, req, fallbackMIME, 0)
}

// FetchMediaAsDataURIWithMaxDim fetches a canonical media://sha256/<hex> object and,
// when maxDim > 0, proportionally downscales it so its longest side does not exceed maxDim.
func (c *Client) FetchMediaAsDataURIWithMaxDim(ctx context.Context, mediaRef string, fallbackMIME string, maxDim int) (string, error) {
	sha, ok := ParseMediaSHA256Ref(mediaRef)
	if !ok {
		return "", fmt.Errorf("invalid media_ref %q (expected media://sha256/<64-hex>)", mediaRef)
	}
	base := c.mediaBaseURL
	if base == "" {
		base = c.mediaPublicURL
	}
	if base == "" {
		return "", errors.New("media base URL is not configured (set MEDIA_BASE_URL)")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/v1/media/"+sha, nil)
	if err != nil {
		return "", fmt.Errorf("create media fetch request: %w", err)
	}
	if c.mediaAPIKey != "" && base == c.mediaBaseURL {
		req.Header.Set("Authorization", "Bearer "+c.mediaAPIKey)
	}
	return c.fetchImageRequestAsDataURI(ctx, req, fallbackMIME, maxDim)
}

// FetchImageAsDataURI downloads an image from an http(s) URL and encodes it as
// a base64 data URI. Local file paths and non-HTTP(S) schemes are rejected.
func (c *Client) FetchImageAsDataURI(ctx context.Context, rawURL string, fallbackMIME string) (string, error) {
	return c.FetchImageAsDataURIWithMaxDim(ctx, rawURL, fallbackMIME, 0)
}

// FetchImageAsDataURIWithMaxDim downloads an image from an http(s) URL, optionally
// downscales it so its longest side does not exceed maxDim pixels (0 disables resizing),
// and encodes it as a base64 data URI.
func (c *Client) FetchImageAsDataURIWithMaxDim(ctx context.Context, rawURL string, fallbackMIME string, maxDim int) (string, error) {
	trimmed := strings.TrimSpace(rawURL)
	if strings.HasPrefix(trimmed, "data:") {
		return trimmed, nil
	}
	u, err := url.Parse(trimmed)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", fmt.Errorf("inline image requires http(s) URL or data URI, got %q", rawURL)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, trimmed, nil)
	if err != nil {
		return "", fmt.Errorf("create image fetch request: %w", err)
	}
	return c.fetchImageRequestAsDataURI(ctx, req, fallbackMIME, maxDim)
}

func (c *Client) fetchImageRequestAsDataURI(ctx context.Context, req *http.Request, fallbackMIME string, maxDim int) (string, error) {
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("fetch image: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		return "", &APIError{StatusCode: resp.StatusCode, Message: fmt.Sprintf("image fetch failed: %s", http.StatusText(resp.StatusCode))}
	}

	const maxImageBytes = 20 << 20 // 20 MiB
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxImageBytes+1))
	if err != nil {
		return "", fmt.Errorf("read image body: %w", err)
	}
	if len(data) > maxImageBytes {
		return "", fmt.Errorf("image exceeds maximum size of %d bytes", maxImageBytes)
	}
	if len(data) == 0 {
		return "", errors.New("fetched image is empty")
	}

	mimeType := strings.TrimSpace(strings.Split(resp.Header.Get("Content-Type"), ";")[0])
	if mimeType == "" || mimeType == "application/octet-stream" {
		if strings.TrimSpace(fallbackMIME) != "" {
			mimeType = strings.TrimSpace(fallbackMIME)
		} else {
			mimeType = http.DetectContentType(data)
		}
	}

	// Guard pixel limits, optionally downscale to maxDim, and normalize GIF/WebP to PNG/JPEG.
	const maxImagePixels int64 = 40_000_000
	if cfg, format, cfgErr := image.DecodeConfig(bytes.NewReader(data)); cfgErr == nil {
		if cfg.Width <= 0 || cfg.Height <= 0 || int64(cfg.Width)*int64(cfg.Height) > maxImagePixels {
			return "", fmt.Errorf("image dimensions %dx%d exceed maximum pixel limit", cfg.Width, cfg.Height)
		}
		needsResize := maxDim > 0 && (cfg.Width > maxDim || cfg.Height > maxDim)
		needsNormalize := format == "gif" || format == "webp"
		if needsResize || needsNormalize {
			img, _, decErr := image.Decode(bytes.NewReader(data))
			if decErr != nil {
				return "", fmt.Errorf("decode %s image: %w", format, decErr)
			}
			if needsResize {
				newW, newH := fitDimensions(cfg.Width, cfg.Height, maxDim)
				dst := image.NewRGBA(image.Rect(0, 0, newW, newH))
				draw.BiLinear.Scale(dst, dst.Bounds(), img, img.Bounds(), draw.Over, nil)
				img = dst
			}
			var buf bytes.Buffer
			if needsResize && format != "png" {
				if encErr := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85}); encErr != nil {
					return "", fmt.Errorf("encode resized jpeg: %w", encErr)
				}
				mimeType = "image/jpeg"
			} else {
				if encErr := png.Encode(&buf, img); encErr != nil {
					return "", fmt.Errorf("encode normalized png: %w", encErr)
				}
				mimeType = "image/png"
			}
			if buf.Len() > maxImageBytes {
				return "", fmt.Errorf("processed image exceeds maximum size of %d bytes", maxImageBytes)
			}
			data = buf.Bytes()
		}
	}

	return "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(data), nil
}

func fitDimensions(w, h, maxDim int) (int, int) {
	if maxDim <= 0 || (w <= maxDim && h <= maxDim) {
		return w, h
	}
	if w >= h {
		newH := max(1, (h*maxDim+w/2)/w)
		return maxDim, newH
	}
	newW := max(1, (w*maxDim+h/2)/h)
	return newW, maxDim
}

// ExtractGLiNER sends text and a GLiNER schema to /v1/chat/completions and returns
// the parsed JSON extraction result from choices[0].message.content.
func (c *Client) ExtractGLiNER(
	ctx context.Context,
	text string,
	schema map[string]any,
	threshold float64,
	includeConfidence bool,
	includeSpans bool,
) (map[string]any, error) {
	if c.baseURL == "" {
		return nil, errors.New("llm base URL is not configured")
	}
	if strings.TrimSpace(text) == "" {
		return nil, errors.New("text is required")
	}
	if len(schema) == 0 {
		return nil, errors.New("schema is required")
	}
	if threshold <= 0 {
		threshold = 0.5
	}

	model := c.defaultModel
	if model == "" {
		model = DefaultGLiNERModel
	}

	reqBody := GLiNERRequest{
		Model: model,
		Messages: []ChatMessage{
			{Role: "user", Content: text},
		},
		Schema:            schema,
		Threshold:         threshold,
		IncludeConfidence: includeConfidence,
		IncludeSpans:      includeSpans,
	}

	payload, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal gliner request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("call llm api: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return nil, fmt.Errorf("read llm api response: %w", err)
	}

	var parsed chatCompletionResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		if resp.StatusCode >= 400 {
			return nil, &APIError{StatusCode: resp.StatusCode, Message: strings.TrimSpace(string(body))}
		}
		return nil, fmt.Errorf("decode llm api response: %w", err)
	}

	if resp.StatusCode >= 400 {
		apiErr := &APIError{StatusCode: resp.StatusCode, Message: http.StatusText(resp.StatusCode)}
		if parsed.Error != nil {
			apiErr.Code = parsed.Error.Code
			apiErr.Message = parsed.Error.Message
		}
		return nil, apiErr
	}

	if len(parsed.Choices) == 0 {
		return nil, errors.New("llm api returned empty choices")
	}

	var result map[string]any
	if err := json.Unmarshal([]byte(parsed.Choices[0].Message.Content), &result); err != nil {
		return nil, fmt.Errorf("decode gliner content json: %w", err)
	}
	return result, nil
}
