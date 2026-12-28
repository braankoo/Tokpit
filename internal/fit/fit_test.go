package fit

import "testing"

const mib = 1 << 20

// llama31_8B mirrors the metadata of Llama 3.1 8B as Ollama's /api/show
// reports it (JSON numbers).
func llama31_8B() map[string]any {
	return map[string]any{
		"general.architecture":          "llama",
		"llama.block_count":             float64(32),
		"llama.context_length":          float64(131072),
		"llama.embedding_length":        float64(4096),
		"llama.attention.head_count":    float64(32),
		"llama.attention.head_count_kv": float64(8),
	}
}

func TestArchFromMetadata(t *testing.T) {
	a, err := ArchFromMetadata(llama31_8B())
	if err != nil {
		t.Fatal(err)
	}
	if a.KeyLen != 128 || a.ValueLen != 128 {
		t.Errorf("head dim = %d/%d, want 128", a.KeyLen, a.ValueLen)
	}
	if len(a.KVHeads) != 32 {
		t.Fatalf("KVHeads len = %d", len(a.KVHeads))
	}
	// 32 layers × 8 heads × (128 + 128)
	if got := a.KVElementsPerToken(); got != 65536 {
		t.Errorf("KV elements/token = %d, want 65536", got)
	}
}

func TestKVBytes(t *testing.T) {
	a, _ := ArchFromMetadata(llama31_8B())
	// 128 KiB per token in f16, so 16k tokens = 2 GiB exactly.
	if got := a.KVBytes(16384, KVF16); got != 2*gib {
		t.Errorf("f16 16k = %d, want %d", got, 2*gib)
	}
	if got := a.KVBytes(16384, KVQ8); got != 2*gib*34/64 {
		t.Errorf("q8 16k = %d", got)
	}
}

func TestPerLayerKVHeads(t *testing.T) {
	// Hybrid model: recurrent layers have no KV heads.
	md := map[string]any{
		"general.architecture":           "hybrid",
		"hybrid.block_count":             float64(4),
		"hybrid.embedding_length":        float64(1024),
		"hybrid.attention.head_count":    float64(8),
		"hybrid.attention.head_count_kv": []any{float64(0), float64(2), float64(0), float64(2)},
	}
	a, err := ArchFromMetadata(md)
	if err != nil {
		t.Fatal(err)
	}
	// 2 attention layers × 2 heads × (128 + 128)
	if got := a.KVElementsPerToken(); got != 1024 {
		t.Errorf("KV elements/token = %d, want 1024", got)
	}
}

func TestMaxContext(t *testing.T) {
	a, _ := ArchFromMetadata(llama31_8B())
	weights := uint64(4700 * mib)
	fixed := weights + Overhead(weights)

	// Exactly 2 GiB above the fixed cost → 16k context.
	if got := MaxContext(a, weights, KVF16, fixed+2*gib); got != 16384 {
		t.Errorf("MaxContext = %d, want 16384", got)
	}
	// Plenty of memory → capped at the trained context.
	if got := MaxContext(a, weights, KVF16, 1<<40); got != 131072 {
		t.Errorf("MaxContext = %d, want 131072", got)
	}
	// Weights alone do not fit.
	if got := MaxContext(a, weights, KVF16, weights); got != 0 {
		t.Errorf("MaxContext = %d, want 0", got)
	}
}

func TestEvaluate(t *testing.T) {
	a, _ := ArchFromMetadata(llama31_8B())
	weights := uint64(4700 * mib)
	fixed := weights + Overhead(weights)
	small := fixed + a.KVBytes(1024, KVF16)
	big := fixed + a.KVBytes(32768, KVF16)

	cases := []struct {
		name string
		r    Resources
		want Verdict
	}{
		{"fits now", Resources{Now: big, Freed: big}, Fits},
		{"needs freeing", Resources{Now: small, Freed: big}, FitsIfFreed},
		{"too big", Resources{Now: small, Freed: small}, TooBig},
	}
	for _, c := range cases {
		if got := Evaluate(a, weights, KVF16, c.r).Verdict; got != c.want {
			t.Errorf("%s: verdict = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestContextSteps(t *testing.T) {
	got := ContextSteps(40960)
	want := []int{2048, 4096, 8192, 16384, 32768, 40960}
	if len(got) != len(want) {
		t.Fatalf("steps = %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("steps = %v, want %v", got, want)
		}
	}
}
