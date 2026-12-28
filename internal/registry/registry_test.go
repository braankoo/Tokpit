package registry

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/braankoo/Tokpit/internal/fit"
)

func TestParseRef(t *testing.T) {
	cases := []struct {
		in   string
		want string
		ok   bool
	}{
		{"qwen3", "qwen3:latest", true},
		{"qwen3:8b", "qwen3:8b", true},
		{"library/qwen3:8b", "qwen3:8b", true},
		{"someone/model:q4", "someone/model:q4", true},
		{"registry.ollama.ai/library/llama3.1:8b", "llama3.1:8b", true},
		{"hf.co/org/repo:Q4_K_M", "", false},
		{"a/b/c:d", "", false},
		{"../etc:passwd", "", false},
		{"", "", false},
	}
	for _, c := range cases {
		r, err := ParseRef(c.in)
		if (err == nil) != c.ok {
			t.Errorf("%q: err = %v, want ok=%v", c.in, err, c.ok)
			continue
		}
		if c.ok && r.String() != c.want {
			t.Errorf("%q → %q, want %q", c.in, r.String(), c.want)
		}
	}
}

// TestLiveFetch talks to the real registry. Run with TOKPIT_LIVE=1.
func TestLiveFetch(t *testing.T) {
	if os.Getenv("TOKPIT_LIVE") == "" {
		t.Skip("set TOKPIT_LIVE=1 to run against registry.ollama.ai")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	ref, _ := ParseRef(os.Getenv("TOKPIT_LIVE_MODEL"))
	if ref.Model == "" {
		ref, _ = ParseRef("qwen3:8b")
	}
	info, err := New("", "tokpit-test").Fetch(ctx, ref)
	if err != nil {
		t.Fatal(err)
	}
	a, err := info.Arch()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %s %s, weights %d bytes, arch %+v", info.Ref, info.ModelType, info.FileType, info.Weights, a)
	t.Logf("KV per token f16: %d bytes", a.KVBytes(1, fit.KVF16))
	if a.Layers == 0 || !a.KVKnown() {
		t.Errorf("incomplete architecture: %+v", a)
	}
}
