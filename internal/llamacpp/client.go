package llamacpp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/braankoo/Tokpit/internal/ollama"
)

// Client talks to a llama-server in router mode. It speaks in Ollama's
// types, so the interface treats both runners alike.
type Client struct {
	Base string
	HTTP *http.Client
	// PID is the router's process, used to measure memory; 0 if unknown.
	PID int
}

// NewClient returns a client for a server Tokpit started.
func NewClient(s Server) *Client {
	return &Client{Base: s.URL(), HTTP: &http.Client{}, PID: s.PID}
}

type routerModel struct {
	ID      string   `json:"id"`
	Aliases []string `json:"aliases"`
	Status  struct {
		Value    string `json:"value"`
		Failed   bool   `json:"failed"`
		ExitCode int    `json:"exit_code"`
	} `json:"status"`
	ContextLength int `json:"context_length"`
}

// name is the model's name in Ollama, which Preset sets as the alias.
func (m routerModel) name() string {
	if len(m.Aliases) > 0 {
		return m.Aliases[0]
	}
	return m.ID
}

func (c *Client) models(ctx context.Context, query string) ([]routerModel, error) {
	var v struct {
		Data []routerModel `json:"data"`
	}
	err := c.do(ctx, http.MethodGet, "/models"+query, nil, &v)
	return v.Data, err
}

// Wait returns once the server answers.
func (c *Client) Wait(ctx context.Context) error {
	for {
		if err := c.do(ctx, http.MethodGet, "/health", nil, nil); err == nil {
			return nil
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("llama.cpp did not answer at %s: %w", c.Base, ctx.Err())
		case <-time.After(200 * time.Millisecond):
		}
	}
}

// Reload makes the server read its preset again. Models whose settings
// changed are unloaded; the others stay in memory.
func (c *Client) Reload(ctx context.Context) error {
	_, err := c.models(ctx, "?reload=1")
	return err
}

// Running returns the models in memory. Size is 0 when it cannot be measured.
func (c *Client) Running(ctx context.Context) ([]ollama.Running, error) {
	ms, err := c.models(ctx, "")
	if err != nil {
		return nil, err
	}
	var out []ollama.Running
	var mem map[string]uint64
	for _, m := range ms {
		if m.Status.Value != "loaded" && m.Status.Value != "sleeping" {
			continue
		}
		if mem == nil {
			mem = childMemory(c.PID)
		}
		out = append(out, ollama.Running{Name: m.name(), Size: mem[m.ID], ContextLength: m.ContextLength})
	}
	return out, nil
}

// Load brings a model into memory and returns once it is ready. The context
// comes from the preset, so numCtx must already be in it.
func (c *Client) Load(ctx context.Context, name string, _ int) error {
	find := func() (routerModel, error) {
		ms, err := c.models(ctx, "")
		if err != nil {
			return routerModel{}, err
		}
		for _, m := range ms {
			if m.name() == name {
				return m, nil
			}
		}
		return routerModel{}, fmt.Errorf("llama.cpp does not know %s", name)
	}
	m, err := find()
	if err != nil {
		return err
	}
	if m.Status.Value == "unloaded" {
		if err := c.do(ctx, http.MethodPost, "/models/load", map[string]any{"model": name}, nil); err != nil {
			return err
		}
	}
	for {
		if m, err = find(); err != nil {
			return err
		}
		switch {
		case m.Status.Value == "loaded" || m.Status.Value == "sleeping":
			return nil
		case m.Status.Value == "unloaded" && m.Status.Failed:
			return fmt.Errorf("llama.cpp could not load %s (exit %d); its log says why, or run it with Ollama", name, m.Status.ExitCode)
		case m.Status.Value == "unloaded":
			return fmt.Errorf("llama.cpp unloaded %s while it was loading", name)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(150 * time.Millisecond):
		}
	}
}

// Unload frees a model's memory and returns once it is gone.
func (c *Client) Unload(ctx context.Context, name string) error {
	if err := c.do(ctx, http.MethodPost, "/models/unload", map[string]any{"model": name}, nil); err != nil {
		return err
	}
	for {
		ms, err := c.models(ctx, "")
		if err != nil {
			return err
		}
		gone := true
		for _, m := range ms {
			gone = gone && (m.name() != name || m.Status.Value == "unloaded")
		}
		if gone {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
}

type timings struct {
	CacheN      int     `json:"cache_n"`
	PromptN     int     `json:"prompt_n"`
	PromptMS    float64 `json:"prompt_ms"`
	PredictedN  int     `json:"predicted_n"`
	PredictedMS float64 `json:"predicted_ms"`
}

func (t timings) fill(c *ollama.ChatChunk) {
	c.CachedCount = t.CacheN
	c.PromptEvalCount, c.PromptEvalDuration = t.PromptN, int64(t.PromptMS*1e6)
	c.EvalCount, c.EvalDuration = t.PredictedN, int64(t.PredictedMS*1e6)
}

// Chat streams a reply. Every chunk carries the counts so far.
func (c *Client) Chat(ctx context.Context, req ollama.ChatRequest, fn func(ollama.ChatChunk)) error {
	body := map[string]any{
		"model": req.Model, "messages": req.Messages, "stream": true,
		"stream_options": map[string]any{"include_usage": true}, "timings_per_token": true,
	}
	if req.MaxTokens > 0 {
		body["max_tokens"] = req.MaxTokens
	}
	resp, err := c.request(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	var last timings
	reason := ""
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64<<10), 8<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if bytes.HasPrefix(line, []byte("error:")) {
			return apiError(resp.StatusCode, bytes.TrimPrefix(line, []byte("error:")))
		}
		data, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok {
			continue
		}
		data = bytes.TrimSpace(data)
		if string(data) == "[DONE]" {
			done := ollama.ChatChunk{Done: true, DoneReason: reason}
			last.fill(&done)
			fn(done)
			return nil
		}
		var ev struct {
			Choices []struct {
				FinishReason string `json:"finish_reason"`
				Delta        struct {
					Content   string `json:"content"`
					Reasoning string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
			Timings *timings        `json:"timings"`
			Error   json.RawMessage `json:"error"`
		}
		if err := json.Unmarshal(data, &ev); err != nil {
			return fmt.Errorf("llama.cpp sent an unreadable reply: %w", err)
		}
		if len(ev.Error) > 0 && string(ev.Error) != "null" {
			return apiError(resp.StatusCode, data)
		}
		if ev.Timings != nil {
			last = *ev.Timings
		}
		for _, ch := range ev.Choices {
			if ch.FinishReason != "" {
				reason = ch.FinishReason
			}
			if ch.Delta.Content == "" && ch.Delta.Reasoning == "" {
				continue
			}
			chunk := ollama.ChatChunk{Message: ollama.Message{Role: "assistant", Content: ch.Delta.Content, Thinking: ch.Delta.Reasoning}}
			last.fill(&chunk)
			fn(chunk)
		}
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err := sc.Err(); err != nil {
		return err
	}
	return errors.New("llama.cpp ended the reply early; the model may have crashed (see its log)")
}

func apiError(status int, body []byte) error {
	var e struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &e) == nil && e.Error.Message != "" {
		return errors.New("llama.cpp: " + e.Error.Message)
	}
	return fmt.Errorf("llama.cpp: HTTP %d", status)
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
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimSuffix(c.Base, "/")+path, r)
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
		return nil, apiError(resp.StatusCode, b)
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
