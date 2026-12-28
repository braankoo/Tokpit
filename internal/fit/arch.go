// Package fit turns model metadata into memory estimates and decides whether
// a model fits on this machine, and with how much context.
package fit

import (
	"errors"
	"strings"
)

// Arch is the part of a model's architecture that determines its memory use.
type Arch struct {
	Architecture  string
	Layers        int
	TrainCtx      int
	Embedding     int
	Heads         int
	KVHeads       []int // per layer; len == Layers
	KeyLen        int
	ValueLen      int
	SlidingWindow int
	Experts       int
	ExpertsUsed   int
}

// ErrNoArchitecture means the metadata lacks general.architecture.
var ErrNoArchitecture = errors.New("metadata has no general.architecture")

// ArchFromMetadata reads an Arch from GGUF-style metadata. It accepts both the
// output of the gguf package and Ollama's /api/show model_info (JSON numbers
// and []any arrays).
func ArchFromMetadata(md map[string]any) (Arch, error) {
	name, _ := md["general.architecture"].(string)
	if name == "" {
		return Arch{}, ErrNoArchitecture
	}
	get := func(suffix string) []int { return ints(md[name+"."+suffix]) }
	first := func(suffix string) int { return firstNonZero(get(suffix)) }

	a := Arch{
		Architecture:  name,
		Layers:        first("block_count"),
		TrainCtx:      first("context_length"),
		Embedding:     first("embedding_length"),
		Heads:         first("attention.head_count"),
		KeyLen:        first("attention.key_length"),
		ValueLen:      first("attention.value_length"),
		SlidingWindow: first("attention.sliding_window"),
		Experts:       first("expert_count"),
		ExpertsUsed:   first("expert_used_count"),
	}

	kv := get("attention.head_count_kv")
	if len(kv) == 0 {
		// No KV head count: plain multi-head attention, one KV head per head.
		kv = get("attention.head_count")
	}
	switch {
	case len(kv) == a.Layers:
		a.KVHeads = kv
	case len(kv) == 1 && a.Layers > 0:
		a.KVHeads = make([]int, a.Layers)
		for i := range a.KVHeads {
			a.KVHeads[i] = kv[0]
		}
	}

	headDim := 0
	if a.Heads > 0 && a.Embedding > 0 {
		headDim = a.Embedding / a.Heads
	}
	if a.KeyLen == 0 {
		a.KeyLen = headDim
	}
	if a.ValueLen == 0 {
		a.ValueLen = a.KeyLen
	}
	return a, nil
}

// KVKnown reports whether enough is known to estimate the KV cache.
func (a Arch) KVKnown() bool {
	return len(a.KVHeads) > 0 && a.KeyLen > 0 && a.ValueLen > 0
}

// KVElementsPerToken is the number of cached K and V elements per token,
// summed over all layers.
func (a Arch) KVElementsPerToken() int64 {
	var n int64
	for _, h := range a.KVHeads {
		n += int64(h) * int64(a.KeyLen+a.ValueLen)
	}
	return n
}

// HasSlidingWindow reports whether some layers attend to a window shorter
// than the context. Some models declare a window as large as the context
// itself, which is no window at all.
func (a Arch) HasSlidingWindow() bool {
	return a.SlidingWindow > 0 && (a.TrainCtx == 0 || a.SlidingWindow < a.TrainCtx)
}

// IsMoE reports whether the model is a mixture of experts.
func (a Arch) IsMoE() bool { return a.Experts > 1 }

func ints(v any) []int {
	switch x := v.(type) {
	case float64:
		return []int{int(x)}
	case int:
		return []int{x}
	case int64:
		return []int{int(x)}
	case []float64:
		out := make([]int, len(x))
		for i, f := range x {
			out[i] = int(f)
		}
		return out
	case []any:
		out := make([]int, 0, len(x))
		for _, e := range x {
			if f, ok := e.(float64); ok {
				out = append(out, int(f))
			}
		}
		return out
	}
	return nil
}

func firstNonZero(xs []int) int {
	for _, x := range xs {
		if x != 0 {
			return x
		}
	}
	return 0
}

// StopAfterArchitecture is a gguf.StopFunc-compatible predicate: it stops
// parsing at the tokenizer section once the architecture keys have been seen.
// In practice that means reading a few kilobytes instead of several megabytes.
func StopAfterArchitecture(key string, collected map[string]any) bool {
	name, _ := collected["general.architecture"].(string)
	if name == "" {
		return false
	}
	if _, ok := collected[name+".block_count"]; !ok {
		return false
	}
	return strings.HasPrefix(key, "tokenizer.")
}
