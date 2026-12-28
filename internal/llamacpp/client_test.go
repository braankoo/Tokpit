package llamacpp

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/braankoo/Tokpit/internal/ollama"
)

func serve(t *testing.T, h http.HandlerFunc) *Client {
	t.Helper()
	s := httptest.NewServer(h)
	t.Cleanup(s.Close)
	return &Client{Base: s.URL, HTTP: s.Client()}
}

// Recorded from llama-server b13729.
const chatStream = `data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}]}

data: {"choices":[{"finish_reason":null,"index":0,"delta":{"reasoning_content":"Hm"}}],"timings":{"cache_n":7,"prompt_n":11,"prompt_ms":2000,"predicted_n":1,"predicted_ms":0.001}}

data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":"Hi"}}],"timings":{"cache_n":7,"prompt_n":11,"prompt_ms":2000,"predicted_n":2,"predicted_ms":40}}

data: {"choices":[{"finish_reason":"length","index":0,"delta":{}}]}

data: {"choices":[],"usage":{"completion_tokens":3},"timings":{"cache_n":7,"prompt_n":11,"prompt_ms":2000,"predicted_n":3,"predicted_ms":100}}

data: [DONE]
`

func TestChat(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, chatStream) })
	var text, thinking string
	var last ollama.ChatChunk
	if err := c.Chat(context.Background(), ollama.ChatRequest{Model: "m"}, func(ch ollama.ChatChunk) {
		text += ch.Message.Content
		thinking += ch.Message.Thinking
		last = ch
	}); err != nil {
		t.Fatal(err)
	}
	if text != "Hi" || thinking != "Hm" {
		t.Errorf("text %q thinking %q", text, thinking)
	}
	if !last.Done || last.DoneReason != "length" || last.PromptEvalCount != 11 || last.CachedCount != 7 || last.EvalCount != 3 {
		t.Errorf("final chunk %+v", last)
	}
	if v := last.TokensPerSecond(); v != 30 {
		t.Errorf("speed %v, want 30", v)
	}
}

func TestChatErrors(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(400)
		fmt.Fprint(w, `{"error":{"code":400,"message":"request (5009 tokens) exceeds the available context size"}}`)
	})
	err := c.Chat(context.Background(), ollama.ChatRequest{}, func(ollama.ChatChunk) {})
	if err == nil || !strings.Contains(err.Error(), "exceeds the available context") {
		t.Errorf("err = %v", err)
	}
	c = serve(t, func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, chatStream[:300]) })
	if err := c.Chat(context.Background(), ollama.ChatRequest{}, func(ollama.ChatChunk) {}); err == nil {
		t.Error("a stream that ends without [DONE] must be an error")
	}
}

func TestLoadReportsFailure(t *testing.T) {
	asked := false
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models/load" {
			asked = true
			fmt.Fprint(w, `{"success":true}`)
			return
		}
		status := `{"value":"unloaded"}`
		if asked {
			status = `{"value":"unloaded","failed":true,"exit_code":1}`
		}
		fmt.Fprintf(w, `{"data":[{"id":"bad","aliases":["bad:1"],"status":%s}]}`, status)
	})
	if err := c.Load(context.Background(), "bad:1", 4096); err == nil || !strings.Contains(err.Error(), "could not load bad:1") {
		t.Errorf("err = %v", err)
	}
	if err := c.Load(context.Background(), "other", 4096); err == nil {
		t.Error("an unknown model must be an error")
	}
}

func TestDRMResident(t *testing.T) {
	a := "drm-client-id:\t62\ndrm-resident-system0:\t100 KiB\ndrm-resident-stolen-system0:\t50 KiB\ndrm-total-system0:\t900 KiB\n"
	b := "drm-client-id:\t59\ndrm-resident-system0:\t1 MiB\n"
	if got, want := drmResident([]string{a, a, b}), uint64(100<<10+1<<20); got != want {
		t.Errorf("got %d, want %d", got, want)
	}
}
