package backend

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

const procNetTCP = `  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:2CAA 00000000:0000 0A 00000000:00000000 00:00000000 00000000   998        0 1 1
   1: 00000000:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 2 1
   2: 00000000:2CAA 0100007F:D431 01 00000000:00000000 00:00000000 00000000   998        0 3 1
`

func TestProcNetTCP(t *testing.T) {
	if parseProcNetTCP(procNetTCP, 11434) {
		t.Error("11434 is bound to loopback only")
	}
	if !parseProcNetTCP(procNetTCP, 8080) {
		t.Error("8080 is bound to 0.0.0.0")
	}
	v6 := "   0: 00000000000000000000000000000000:2CAA 00000000000000000000000000000000:0000 0A 0 0 0 0 0 1 1\n"
	if !parseProcNetTCP(v6, 11434) {
		t.Error("tcp6 wildcard not detected")
	}
}

func TestLsof(t *testing.T) {
	out := "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\nollama 1 me 3u IPv4 0x0 0t0 TCP *:11434 (LISTEN)\n"
	if !parseLsofListen(out, 11434) {
		t.Error("wildcard not detected")
	}
	if parseLsofListen("ollama 1 me 3u IPv4 0x0 0t0 TCP 127.0.0.1:11434 (LISTEN)\n", 11434) {
		t.Error("loopback reported as wildcard")
	}
}

func serve(routes map[string]string) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, ok := routes[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = io.WriteString(w, body)
	}))
}

// Fingerprints must not mistake one server for another.
func TestProbesFingerprint(t *testing.T) {
	ctx := context.Background()
	llama := serve(map[string]string{
		"/props":     `{"default_generation_settings":{},"build_info":"b5000"}`,
		"/v1/models": `{"data":[{"id":"m"}]}`,
	})
	defer llama.Close()
	generic := serve(map[string]string{"/v1/models": `{"data":[]}`})
	defer generic.Close()
	ollamaSrv := serve(map[string]string{"/api/version": `{"version":"0.40.16"}`, "/api/tags": `{"models":[{},{}]}`})
	defer ollamaSrv.Close()

	if r, ok := probeLlamaCpp(ctx, llama.URL); !ok || r.version != "b5000" {
		t.Errorf("llama.cpp not recognised: %+v %v", r, ok)
	}
	if _, ok := probeLlamaCpp(ctx, generic.URL); ok {
		t.Error("generic server taken for llama.cpp")
	}
	if _, ok := probeOllama(ctx, llama.URL); ok {
		t.Error("llama.cpp taken for Ollama")
	}
	if r, ok := probeOllama(ctx, ollamaSrv.URL); !ok || r.version != "0.40.16" || r.models != 2 {
		t.Errorf("ollama: %+v %v", r, ok)
	}
	if r, ok := probeOpenAI(ctx, generic.URL); !ok || r.models != 0 {
		t.Errorf("generic: %+v %v", r, ok)
	}
}

func TestIsLocalURL(t *testing.T) {
	local := []string{"http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434", "http://0.0.0.0:11434"}
	for _, u := range local {
		if !isLocalURL(u) {
			t.Errorf("%s should be local", u)
		}
	}
	// TEST-NET-3 addresses are never assigned to a real interface.
	remote := []string{"http://203.0.113.7:11434", "http://gpu-box.example:11434"}
	for _, u := range remote {
		if isLocalURL(u) {
			t.Errorf("%s should not be local", u)
		}
	}
}

func TestRemoteOllamaHostIgnored(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "203.0.113.7:11434")
	if got := localOllamaURL(); got != "http://127.0.0.1:11434" {
		t.Errorf("localOllamaURL = %s, want the local default", got)
	}
	if host, ok := remoteOllamaHost(); !ok || host != "203.0.113.7:11434" {
		t.Errorf("remoteOllamaHost = %q %v", host, ok)
	}
	t.Setenv("OLLAMA_HOST", "127.0.0.1:12345")
	if got := localOllamaURL(); got != "http://127.0.0.1:12345" {
		t.Errorf("local OLLAMA_HOST not honoured: %s", got)
	}
}
