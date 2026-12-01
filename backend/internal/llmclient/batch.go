package llmclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
)

// PreparedBatch is returned by POST /v1/batches/prepare.
type PreparedBatch struct {
	ID    string `json:"id"`
	Model string `json:"model"`
}

// BatchRequestLine is a single JSONL line uploaded to POST /v1/files for purpose=batch.
type BatchRequestLine struct {
	CustomID string         `json:"custom_id"`
	Method   string         `json:"method"`
	URL      string         `json:"url"`
	Body     map[string]any `json:"body"`
}

// BatchStatus represents the batch state returned by POST/GET /v1/batches.
type BatchStatus struct {
	ID           string `json:"id"`
	Status       string `json:"status"`
	InputFileID  string `json:"input_file_id,omitempty"`
	OutputFileID string `json:"output_file_id,omitempty"`
	ErrorFileID  string `json:"error_file_id,omitempty"`
}

// BatchOutputLine is a parsed line from GET /v1/files/{output_file_id}/content.
type BatchOutputLine struct {
	CustomID     string
	StatusCode   int
	Content      string
	ErrorCode    string
	ErrorMessage string
}

// OK reports whether this batch item completed with a 2xx response and no error.
func (l BatchOutputLine) OK() bool {
	return l.ErrorCode == "" && l.StatusCode >= 200 && l.StatusCode < 300
}

// PrepareBatch reserves a batch workspace ID and resolved model via POST /v1/batches/prepare.
func (c *Client) PrepareBatch(ctx context.Context, model string) (PreparedBatch, error) {
	if c.baseURL == "" {
		return PreparedBatch{}, errors.New("llm base URL is not configured")
	}
	if strings.TrimSpace(model) == "" {
		model = c.defaultModel
	}
	payload, err := json.Marshal(map[string]string{"model": model})
	if err != nil {
		return PreparedBatch{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/batches/prepare", bytes.NewReader(payload))
	if err != nil {
		return PreparedBatch{}, err
	}
	c.setCommonHeaders(req, true)

	body, status, err := c.do(req)
	if err != nil {
		return PreparedBatch{}, err
	}
	if status >= 400 {
		return PreparedBatch{}, parseAPIError(status, body)
	}
	var out PreparedBatch
	if err := json.Unmarshal(body, &out); err != nil {
		return PreparedBatch{}, fmt.Errorf("decode prepare batch response: %w", err)
	}
	if out.ID == "" {
		return PreparedBatch{}, errors.New("llm api returned empty batch id from prepare")
	}
	if out.Model == "" {
		out.Model = model
	}
	return out, nil
}

// UploadBatchFile uploads JSONL batch requests to POST /v1/files with purpose=batch.
func (c *Client) UploadBatchFile(ctx context.Context, workspaceID string, lines []BatchRequestLine) (string, error) {
	if c.baseURL == "" {
		return "", errors.New("llm base URL is not configured")
	}
	if len(lines) == 0 {
		return "", errors.New("batch lines must not be empty")
	}

	var jsonl bytes.Buffer
	for _, line := range lines {
		if line.Method == "" {
			line.Method = http.MethodPost
		}
		if line.URL == "" {
			line.URL = "/v1/chat/completions"
		}
		b, err := json.Marshal(line)
		if err != nil {
			return "", fmt.Errorf("marshal batch line %s: %w", line.CustomID, err)
		}
		jsonl.Write(b)
		jsonl.WriteByte('\n')
	}

	var form bytes.Buffer
	mw := multipart.NewWriter(&form)
	_ = mw.WriteField("purpose", "batch")
	if workspaceID != "" {
		_ = mw.WriteField("workspace_id", workspaceID)
	}
	fw, err := mw.CreateFormFile("file", "batch.jsonl")
	if err != nil {
		return "", err
	}
	if _, err := fw.Write(jsonl.Bytes()); err != nil {
		return "", err
	}
	if err := mw.Close(); err != nil {
		return "", err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/files", &form)
	if err != nil {
		return "", err
	}
	c.setCommonHeaders(req, false)
	req.Header.Set("Content-Type", mw.FormDataContentType())

	body, status, err := c.do(req)
	if err != nil {
		return "", err
	}
	if status >= 400 {
		return "", parseAPIError(status, body)
	}
	var out struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return "", fmt.Errorf("decode upload file response: %w", err)
	}
	if out.ID == "" {
		return "", errors.New("llm api returned empty file id")
	}
	return out.ID, nil
}

// CreateBatch submits an uploaded batch file to POST /v1/batches with Idempotency-Key.
func (c *Client) CreateBatch(ctx context.Context, idempotencyKey, inputFileID, endpoint string) (BatchStatus, error) {
	if c.baseURL == "" {
		return BatchStatus{}, errors.New("llm base URL is not configured")
	}
	if endpoint == "" {
		endpoint = "/v1/chat/completions"
	}
	payload, err := json.Marshal(map[string]string{
		"input_file_id":     inputFileID,
		"endpoint":          endpoint,
		"completion_window": "24h",
	})
	if err != nil {
		return BatchStatus{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/batches", bytes.NewReader(payload))
	if err != nil {
		return BatchStatus{}, err
	}
	c.setCommonHeaders(req, true)
	req.Header.Set("X-LLM-Priority", "background")
	if idempotencyKey != "" {
		req.Header.Set("Idempotency-Key", idempotencyKey)
	}

	body, status, err := c.do(req)
	if err != nil {
		return BatchStatus{}, err
	}
	if status >= 400 {
		return BatchStatus{}, parseAPIError(status, body)
	}
	var out BatchStatus
	if err := json.Unmarshal(body, &out); err != nil {
		return BatchStatus{}, fmt.Errorf("decode create batch response: %w", err)
	}
	if out.ID == "" {
		return BatchStatus{}, errors.New("llm api returned empty batch id")
	}
	return out, nil
}

// GetBatch polls GET /v1/batches/{batchID}.
func (c *Client) GetBatch(ctx context.Context, batchID string) (BatchStatus, error) {
	if c.baseURL == "" {
		return BatchStatus{}, errors.New("llm base URL is not configured")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/v1/batches/"+batchID, nil)
	if err != nil {
		return BatchStatus{}, err
	}
	c.setCommonHeaders(req, false)

	body, status, err := c.do(req)
	if err != nil {
		return BatchStatus{}, err
	}
	if status >= 400 {
		return BatchStatus{}, parseAPIError(status, body)
	}
	var out BatchStatus
	if err := json.Unmarshal(body, &out); err != nil {
		return BatchStatus{}, fmt.Errorf("decode get batch response: %w", err)
	}
	return out, nil
}

// DownloadBatchOutput fetches and parses JSONL output from GET /v1/files/{fileID}/content.
func (c *Client) DownloadBatchOutput(ctx context.Context, fileID string) ([]BatchOutputLine, error) {
	if c.baseURL == "" {
		return nil, errors.New("llm base URL is not configured")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/v1/files/"+fileID+"/content", nil)
	if err != nil {
		return nil, err
	}
	c.setCommonHeaders(req, false)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("download batch output: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return nil, parseAPIError(resp.StatusCode, body)
	}

	var results []BatchOutputLine
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64<<10), 16<<20)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var raw struct {
			CustomID string `json:"custom_id"`
			Response *struct {
				StatusCode int                    `json:"status_code"`
				Body       chatCompletionResponse `json:"body"`
			} `json:"response"`
			Error *struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			return nil, fmt.Errorf("decode batch output line: %w", err)
		}
		out := BatchOutputLine{CustomID: raw.CustomID}
		if raw.Error != nil {
			out.ErrorCode = raw.Error.Code
			out.ErrorMessage = raw.Error.Message
		}
		if raw.Response != nil {
			out.StatusCode = raw.Response.StatusCode
			if len(raw.Response.Body.Choices) > 0 {
				out.Content = raw.Response.Body.Choices[0].Message.Content
			}
			if raw.Response.Body.Error != nil && out.ErrorCode == "" {
				out.ErrorCode = raw.Response.Body.Error.Code
				out.ErrorMessage = raw.Response.Body.Error.Message
			}
		}
		results = append(results, out)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("scan batch output: %w", err)
	}
	return results, nil
}

func (c *Client) setCommonHeaders(req *http.Request, jsonBody bool) {
	if jsonBody {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
}

func (c *Client) do(req *http.Request) ([]byte, int, error) {
	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, 0, fmt.Errorf("call llm api: %w", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return nil, resp.StatusCode, fmt.Errorf("read llm api response: %w", err)
	}
	return body, resp.StatusCode, nil
}

func parseAPIError(status int, body []byte) *APIError {
	apiErr := &APIError{StatusCode: status, Message: http.StatusText(status)}
	var parsed struct {
		Error *struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    string `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &parsed) == nil && parsed.Error != nil {
		apiErr.Code = parsed.Error.Code
		if apiErr.Code == "" {
			apiErr.Code = parsed.Error.Type
		}
		if parsed.Error.Message != "" {
			apiErr.Message = parsed.Error.Message
		}
	} else if trimmed := strings.TrimSpace(string(body)); trimmed != "" {
		apiErr.Message = trimmed
	}
	return apiErr
}
