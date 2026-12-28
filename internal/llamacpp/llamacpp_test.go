package llamacpp

import (
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestOllamaModels(t *testing.T) {
	dir := t.TempDir()
	write := func(p, s string) {
		os.MkdirAll(filepath.Dir(filepath.Join(dir, p)), 0o755)
		os.WriteFile(filepath.Join(dir, p), []byte(s), 0o644)
	}
	manifest := func(digest string) string {
		return `{"layers":[{"mediaType":"application/vnd.ollama.image.template","digest":"sha256:t"},
		{"mediaType":"application/vnd.ollama.image.model","digest":"` + digest + `"}]}`
	}
	write("manifests/registry.ollama.ai/library/qwen3/8b", manifest("sha256:aaa"))
	write("manifests/registry.ollama.ai/someone/tiny/latest", manifest("sha256:bbb"))
	write("manifests/hf.co/org/repo/Q4_K_M", manifest("sha256:ccc"))
	write("manifests/registry.ollama.ai/library/gone/1b", manifest("sha256:missing"))
	write("blobs/sha256-aaa", "gguf")
	write("blobs/sha256-bbb", "gguf")
	write("blobs/sha256-ccc", "gguf")

	got := OllamaModels(dir)
	want := map[string]string{
		"qwen3:8b":              "sha256-aaa",
		"someone/tiny:latest":   "sha256-bbb",
		"hf.co/org/repo:Q4_K_M": "sha256-ccc",
	}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for name, blob := range want {
		if filepath.Base(got[name]) != blob {
			t.Errorf("%s → %q, want %s", name, got[name], blob)
		}
	}
}

func TestPreset(t *testing.T) {
	p := Preset([]Model{
		{Name: "smollm2:135m", Path: "/b/1", Ctx: 4096},
		{Name: "a/b:c", Path: "/b/2"},
		{Name: "evil\n[x]", Path: "/b/3"},
	})
	for _, want := range []string{
		"[smollm2-135m]\nmodel = /b/1\nalias = smollm2:135m\nctx-size = 4096\n",
		"[a-b-c]\nmodel = /b/2\nalias = a/b:c\n",
	} {
		if !strings.Contains(p, want) {
			t.Errorf("preset lacks %q:\n%s", want, p)
		}
	}
	if strings.Contains(p, "evil") {
		t.Error("names with newlines must be dropped")
	}
	if strings.Index(p, "[a-b-c]") > strings.Index(p, "[smollm2-135m]") {
		t.Error("sections should be sorted")
	}
}

func TestFreePort(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skip(err)
	}
	defer l.Close()
	busy := l.Addr().(*net.TCPAddr).Port
	p, err := freePort(busy, 5)
	if err != nil || p == busy {
		t.Errorf("freePort(%d) = %d, %v", busy, p, err)
	}
}

func TestRunningIgnoresStaleState(t *testing.T) {
	m := Manager{Dir: t.TempDir()}
	os.WriteFile(m.statePath(), []byte(`{"pid":`+strconv.Itoa(os.Getpid())+`,"port":9931}`), 0o644)
	if _, ok := m.Running(); ok {
		t.Error("a PID that is not llama-server must not count as running")
	}
	if err := m.Stop(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(m.statePath()); err == nil {
		t.Error("Stop should remove the state file")
	}
}
