package llmclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const DefaultGLiNERModel = "fastino/gliner2.5-multi-v1"

// Config configures the OpenAI-compatible LLM API client.
type Config struct {
	BaseURL     string
	APIKey      string
	Model       string
	HTTPClient  *http.Client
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
	baseURL      string
	apiKey       string
	defaultModel string
	httpClient   *http.Client
}

// NewClient creates a new OpenAI-compatible LLM API client.
func NewClient(cfg Config) *Client {
	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		model = DefaultGLiNERModel
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 35 * time.Second}
	}
	return &Client{
		baseURL:      strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/"),
		apiKey:       strings.TrimSpace(cfg.APIKey),
		defaultModel: model,
		httpClient:   httpClient,
	}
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

	reqBody := GLiNERRequest{
		Model: c.defaultModel,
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
