package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestBaseURL(t *testing.T) {
	cases := map[string]string{
		"":                        "http://127.0.0.1:11434",
		"0.0.0.0":                 "http://127.0.0.1:11434",
		"0.0.0.0:8000":            "http://127.0.0.1:8000",
		"192.168.1.10":            "http://192.168.1.10:11434",
		"http://example.lan:9999": "http://example.lan:9999",
		"https://ollama.lan/":     "https://ollama.lan:443",
		"http://ollama.lan":       "http://ollama.lan:80",
		"[::1]:11434":             "http://[::1]:11434",
		":5000":                   "http://127.0.0.1:5000",
	}
	for in, want := range cases {
		if got := baseURL(in); got != want {
			t.Errorf("baseURL(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestChatStream(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &gotBody)
		_, _ = io.WriteString(w, `{"message":{"role":"assistant","content":"Hel"},"done":false}
{"message":{"role":"assistant","content":"lo"},"done":false}
{"message":{"role":"assistant","content":""},"done":true,"eval_count":20,"eval_duration":2000000000}
`)
	}))
	defer srv.Close()

	var text string
	var last ChatChunk
	err := New(srv.URL).Chat(context.Background(), ChatRequest{Model: "m", NumCtx: 8192}, func(c ChatChunk) {
		text += c.Message.Content
		last = c
	})
	if err != nil {
		t.Fatal(err)
	}
	if text != "Hello" || !last.Done || last.TokensPerSecond() != 10 {
		t.Errorf("text %q, last %+v", text, last)
	}
	opts, _ := gotBody["options"].(map[string]any)
	if opts["num_ctx"] != float64(8192) {
		t.Errorf("num_ctx not sent: %v", gotBody)
	}
}

func TestStreamError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"status":"pulling manifest"}
{"error":"pull model manifest: file does not exist"}
`)
	}))
	defer srv.Close()
	err := New(srv.URL).Pull(context.Background(), "nope", func(PullProgress) {})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Message == "" {
		t.Errorf("err = %v", err)
	}
}

func TestHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		_, _ = io.WriteString(w, `{"error":"model 'x' not found"}`)
	}))
	defer srv.Close()
	_, err := New(srv.URL).Show(context.Background(), "x")
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Status != 404 || apiErr.Message != "model 'x' not found" {
		t.Errorf("err = %v", err)
	}
}
