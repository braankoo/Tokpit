// Package ollama is a small client for the Ollama HTTP API.
package ollama

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

// DefaultPort is Ollama's default port.
const DefaultPort = "11434"

// BaseURL derives the API address from OLLAMA_HOST the way the Ollama CLI
// does. A bind-all address is turned into loopback, since that is where a
// client can reach it.
func BaseURL() string { return baseURL(os.Getenv("OLLAMA_HOST")) }

func baseURL(env string) string {
	env = strings.TrimSpace(env)
	// Same defaults as the Ollama CLI: 11434 without a scheme, otherwise
	// the scheme's own port.
	scheme, defaultPort := "http", DefaultPort
	if s, rest, ok := strings.Cut(env, "://"); ok {
		scheme, env = s, rest
		defaultPort = "80"
		if scheme == "https" {
			defaultPort = "443"
		}
	}
	env, _, _ = strings.Cut(env, "/")
	host, port, err := net.SplitHostPort(env)
	if err != nil {
		host, port = strings.Trim(env, "[]"), defaultPort
	}
	if port == "" {
		port = defaultPort
	}
	switch host {
	case "", "0.0.0.0", "::", "[::]":
		host = "127.0.0.1"
	}
	return (&url.URL{Scheme: scheme, Host: net.JoinHostPort(host, port)}).String()
}

// Client talks to one Ollama server.
type Client struct {
	Base string
	HTTP *http.Client
}

// New returns a client for base, e.g. "http://127.0.0.1:11434".
func New(base string) *Client {
	return &Client{Base: strings.TrimSuffix(base, "/"), HTTP: &http.Client{}}
}

// Details is Ollama's summary of a model.
type Details struct {
	Family            string `json:"family"`
	ParameterSize     string `json:"parameter_size"`
	QuantizationLevel string `json:"quantization_level"`
}

// Model is an installed model.
type Model struct {
	Name       string    `json:"name"`
	Size       uint64    `json:"size"`
	Digest     string    `json:"digest"`
	ModifiedAt time.Time `json:"modified_at"`
	Details    Details   `json:"details"`
}

// Running is a model loaded in memory.
type Running struct {
	Name          string    `json:"name"`
	Size          uint64    `json:"size"`
	SizeVRAM      uint64    `json:"size_vram"`
	ExpiresAt     time.Time `json:"expires_at"`
	ContextLength int       `json:"context_length"`
}

// ShowResponse is the detail of one installed model.
type ShowResponse struct {
	ModelInfo    map[string]any `json:"model_info"`
	Details      Details        `json:"details"`
	Parameters   string         `json:"parameters"`
	License      string         `json:"license"`
	Capabilities []string       `json:"capabilities"`
}

// Version returns the server version.
func (c *Client) Version(ctx context.Context) (string, error) {
	var v struct {
		Version string `json:"version"`
	}
	err := c.do(ctx, http.MethodGet, "/api/version", nil, &v)
	return v.Version, err
}

// List returns installed models.
func (c *Client) List(ctx context.Context) ([]Model, error) {
	var v struct {
		Models []Model `json:"models"`
	}
	err := c.do(ctx, http.MethodGet, "/api/tags", nil, &v)
	return v.Models, err
}

// Running returns models loaded in memory.
func (c *Client) Running(ctx context.Context) ([]Running, error) {
	var v struct {
		Models []Running `json:"models"`
	}
	err := c.do(ctx, http.MethodGet, "/api/ps", nil, &v)
	return v.Models, err
}

// Show returns details of an installed model.
func (c *Client) Show(ctx context.Context, name string) (*ShowResponse, error) {
	var v ShowResponse
	if err := c.do(ctx, http.MethodPost, "/api/show", map[string]any{"model": name}, &v); err != nil {
		return nil, err
	}
	return &v, nil
}

// Delete removes an installed model.
func (c *Client) Delete(ctx context.Context, name string) error {
	return c.do(ctx, http.MethodDelete, "/api/delete", map[string]any{"model": name}, nil)
}

// Unload frees the memory of a loaded model.
func (c *Client) Unload(ctx context.Context, name string) error {
	return c.do(ctx, http.MethodPost, "/api/generate", map[string]any{"model": name, "keep_alive": 0}, nil)
}

// Load brings a model into memory with the given context, without
// generating anything. It returns once the model is loaded.
func (c *Client) Load(ctx context.Context, name string, numCtx int) error {
	body := map[string]any{"model": name, "stream": false}
	if numCtx > 0 {
		body["options"] = map[string]any{"num_ctx": numCtx}
	}
	return c.do(ctx, http.MethodPost, "/api/generate", body, nil)
}

// Create makes name a copy of from with its own default context. The two
// share their files.
func (c *Client) Create(ctx context.Context, name, from string, numCtx int) error {
	return c.do(ctx, http.MethodPost, "/api/create", map[string]any{
		"model": name, "from": from, "stream": false,
		"parameters": map[string]any{"num_ctx": numCtx},
	}, nil)
}

// PullProgress is one status update while downloading.
type PullProgress struct {
	Status    string `json:"status"`
	Digest    string `json:"digest"`
	Total     uint64 `json:"total"`
	Completed uint64 `json:"completed"`
}

// Pull downloads a model, reporting progress to fn.
func (c *Client) Pull(ctx context.Context, name string, fn func(PullProgress)) error {
	return c.stream(ctx, "/api/pull", map[string]any{"model": name, "stream": true}, func(line []byte) error {
		var p PullProgress
		if err := json.Unmarshal(line, &p); err != nil {
			return err
		}
		fn(p)
		return nil
	})
}

// Message is one chat message.
type Message struct {
	Role     string `json:"role"`
	Content  string `json:"content"`
	Thinking string `json:"thinking,omitempty"`
}

// ChatRequest is a chat call. NumCtx is always sent: Ollama's default
// context is far smaller than most models support.
type ChatRequest struct {
	Model    string
	Messages []Message
	NumCtx   int
	// MaxTokens cuts the reply off; 0 means no limit.
	MaxTokens int
}

// ChatChunk is one streamed piece of a reply. The timing fields are set on
// the final chunk.
type ChatChunk struct {
	Message            Message `json:"message"`
	Done               bool    `json:"done"`
	DoneReason         string  `json:"done_reason"`
	PromptEvalCount    int     `json:"prompt_eval_count"`
	PromptEvalDuration int64   `json:"prompt_eval_duration"`
	EvalCount          int     `json:"eval_count"`
	EvalDuration       int64   `json:"eval_duration"`
	// CachedCount is how many prompt tokens were reused from the previous
	// turn and are not in PromptEvalCount. Only llama.cpp reports it.
	CachedCount int `json:"-"`
}

// TokensPerSecond is the generation speed of a final chunk.
func (c ChatChunk) TokensPerSecond() float64 {
	if c.EvalDuration <= 0 {
		return 0
	}
	return float64(c.EvalCount) / (float64(c.EvalDuration) / 1e9)
}

// PromptTokensPerSecond is the prompt processing speed of a final chunk.
func (c ChatChunk) PromptTokensPerSecond() float64 {
	if c.PromptEvalDuration <= 0 {
		return 0
	}
	return float64(c.PromptEvalCount) / (float64(c.PromptEvalDuration) / 1e9)
}

// Chat streams a reply, calling fn for each chunk.
func (c *Client) Chat(ctx context.Context, req ChatRequest, fn func(ChatChunk)) error {
	body := map[string]any{
		"model":    req.Model,
		"messages": req.Messages,
		"stream":   true,
	}
	options := map[string]any{}
	if req.NumCtx > 0 {
		options["num_ctx"] = req.NumCtx
	}
	if req.MaxTokens > 0 {
		options["num_predict"] = req.MaxTokens
	}
	if len(options) > 0 {
		body["options"] = options
	}
	return c.stream(ctx, "/api/chat", body, func(line []byte) error {
		var ch ChatChunk
		if err := json.Unmarshal(line, &ch); err != nil {
			return err
		}
		fn(ch)
		return nil
	})
}

// APIError is an error reported by the server.
type APIError struct {
	Status  int
	Message string
}

func (e *APIError) Error() string {
	if e.Message == "" {
		return fmt.Sprintf("ollama: HTTP %d", e.Status)
	}
	return "ollama: " + e.Message
}

func (c *Client) request(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.Base+path, r)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		defer resp.Body.Close()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		var e struct {
			Error string `json:"error"`
		}
		_ = json.Unmarshal(b, &e)
		return nil, &APIError{Status: resp.StatusCode, Message: e.Error}
	}
	return resp, nil
}

func (c *Client) do(ctx context.Context, method, path string, body, out any) error {
	resp, err := c.request(ctx, method, path, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if out == nil {
		_, _ = io.Copy(io.Discard, resp.Body)
		return nil
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// stream reads newline-delimited JSON. A line carrying "error" ends the
// stream with that error.
func (c *Client) stream(ctx context.Context, path string, body any, fn func([]byte) error) error {
	resp, err := c.request(ctx, http.MethodPost, path, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64<<10), 8<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var e struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(line, &e) == nil && e.Error != "" {
			return &APIError{Status: resp.StatusCode, Message: e.Error}
		}
		if err := fn(line); err != nil {
			return err
		}
	}
	if err := sc.Err(); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return err
	}
	return nil
}

// IsNotRunning reports whether err means nothing is listening.
func IsNotRunning(err error) bool {
	var op *net.OpError
	return errors.As(err, &op)
}
