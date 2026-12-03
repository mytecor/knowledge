package llmclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

const (
	// MaxEmbeddingBatchSize matches llm-gateway's POST /v1/embeddings batch limit.
	MaxEmbeddingBatchSize = 64

	// DefaultEmbeddingDims is the default EmbeddingGemma 2 output dimension on llm-gateway.
	DefaultEmbeddingDims = 768

	// TaskTypeRetrievalDocument is the llm-gateway task_type for indexing documents/facts.
	TaskTypeRetrievalDocument = "RETRIEVAL_DOCUMENT"

	// TaskTypeRetrievalQuery is the llm-gateway task_type for search queries.
	TaskTypeRetrievalQuery = "RETRIEVAL_QUERY"
)

// EmbeddingsRequest is the payload for POST /v1/embeddings (OpenAI + llm-gateway extensions).
type EmbeddingsRequest struct {
	Model          string   `json:"model,omitempty"`
	Input          []string `json:"input"`
	Dimensions     int      `json:"dimensions,omitempty"`
	EncodingFormat string   `json:"encoding_format,omitempty"`
	TaskType       string   `json:"task_type,omitempty"`
	Truncate       bool     `json:"truncate,omitempty"`
}

type embeddingsResponse struct {
	Model string `json:"model"`
	Data  []struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
}

// CreateEmbeddings calls POST /v1/embeddings and returns one float32 vector per input string
// in the exact order of req.Input.
func (c *Client) CreateEmbeddings(ctx context.Context, req EmbeddingsRequest) ([][]float32, error) {
	if c.baseURL == "" {
		return nil, errors.New("llm base URL is not configured")
	}
	if len(req.Input) == 0 {
		return nil, errors.New("embeddings input is required")
	}
	if len(req.Input) > MaxEmbeddingBatchSize {
		return nil, fmt.Errorf("embeddings batch size %d exceeds maximum %d", len(req.Input), MaxEmbeddingBatchSize)
	}

	reqCopy := req
	if strings.TrimSpace(reqCopy.Model) == "" {
		reqCopy.Model = c.defaultModel
	}
	if strings.TrimSpace(reqCopy.EncodingFormat) == "" {
		reqCopy.EncodingFormat = "float"
	}

	payload, err := json.Marshal(reqCopy)
	if err != nil {
		return nil, fmt.Errorf("marshal embeddings request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/embeddings", bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("create embeddings request: %w", err)
	}
	c.setCommonHeaders(httpReq, true)

	body, status, err := c.do(httpReq)
	if err != nil {
		return nil, err
	}
	if status >= 400 {
		return nil, parseAPIError(status, body)
	}

	var parsed embeddingsResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("decode embeddings response: %w", err)
	}
	if len(parsed.Data) != len(req.Input) {
		return nil, fmt.Errorf("embeddings api returned %d vectors for %d inputs", len(parsed.Data), len(req.Input))
	}

	vectors := make([][]float32, len(req.Input))
	seen := make([]bool, len(req.Input))
	for _, item := range parsed.Data {
		if item.Index < 0 || item.Index >= len(req.Input) {
			return nil, fmt.Errorf("embeddings api returned out-of-range index %d", item.Index)
		}
		if seen[item.Index] {
			return nil, fmt.Errorf("embeddings api returned duplicate index %d", item.Index)
		}
		if len(item.Embedding) == 0 {
			return nil, fmt.Errorf("embeddings api returned empty vector at index %d", item.Index)
		}
		seen[item.Index] = true
		vectors[item.Index] = item.Embedding
	}
	return vectors, nil
}
