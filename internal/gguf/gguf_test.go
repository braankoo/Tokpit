package gguf

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"testing"
)

type builder struct {
	buf   bytes.Buffer
	pairs int
	body  bytes.Buffer
}

func (b *builder) w(v any) { _ = binary.Write(&b.body, binary.LittleEndian, v) }

func (b *builder) str(s string) {
	b.w(uint64(len(s)))
	b.body.WriteString(s)
}

func (b *builder) kvU32(k string, v uint32) {
	b.pairs++
	b.str(k)
	b.w(uint32(typeUint32))
	b.w(v)
}

func (b *builder) kvStr(k, v string) {
	b.pairs++
	b.str(k)
	b.w(uint32(typeString))
	b.str(v)
}

func (b *builder) kvI32Array(k string, vs []int32) {
	b.pairs++
	b.str(k)
	b.w(uint32(typeArray))
	b.w(uint32(typeInt32))
	b.w(uint64(len(vs)))
	for _, v := range vs {
		b.w(v)
	}
}

func (b *builder) kvStrArray(k string, vs []string) {
	b.pairs++
	b.str(k)
	b.w(uint32(typeArray))
	b.w(uint32(typeString))
	b.w(uint64(len(vs)))
	for _, v := range vs {
		b.str(v)
	}
}

func (b *builder) bytes() []byte {
	b.buf.WriteString("GGUF")
	_ = binary.Write(&b.buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b.buf, binary.LittleEndian, uint64(0))
	_ = binary.Write(&b.buf, binary.LittleEndian, uint64(b.pairs))
	b.buf.Write(b.body.Bytes())
	return b.buf.Bytes()
}

func sample() []byte {
	var b builder
	b.kvStr("general.architecture", "llama")
	b.kvU32("llama.block_count", 32)
	b.kvI32Array("llama.attention.head_count_kv", []int32{8, 8, 0})
	b.kvStrArray("tokenizer.ggml.tokens", []string{"a", "b", "c"})
	b.kvU32("llama.context_length", 131072)
	return b.bytes()
}

func TestRead(t *testing.T) {
	md, err := Read(bytes.NewReader(sample()), nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := md["general.architecture"]; got != "llama" {
		t.Errorf("architecture = %v", got)
	}
	if got := md["llama.block_count"]; got != float64(32) {
		t.Errorf("block_count = %v", got)
	}
	if got, ok := md["llama.attention.head_count_kv"].([]float64); !ok || len(got) != 3 || got[0] != 8 {
		t.Errorf("head_count_kv = %v", md["llama.attention.head_count_kv"])
	}
	if _, ok := md["tokenizer.ggml.tokens"]; ok {
		t.Error("string arrays should be skipped")
	}
	if got := md["llama.context_length"]; got != float64(131072) {
		t.Errorf("context_length after skipped array = %v", got)
	}
}

func TestReadStopsEarly(t *testing.T) {
	data := sample()
	// Truncate right after the tokenizer key: parsing must still succeed
	// because the stop function ends it before the value is read.
	key := []byte("tokenizer.ggml.tokens")
	truncated := data[:bytes.Index(data, key)+len(key)]
	md, err := Read(bytes.NewReader(truncated), func(key string, _ Metadata) bool {
		return key == "tokenizer.ggml.tokens"
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := md["llama.block_count"]; !ok {
		t.Error("keys before the stop point should be kept")
	}
}

func TestNonFiniteDropped(t *testing.T) {
	var b builder
	b.kvStr("general.architecture", "x")
	b.pairs++
	b.str("x.scale")
	b.w(uint32(typeArray))
	b.w(uint32(typeFloat32))
	b.w(uint64(2))
	b.w(float32(1))
	b.w(float32(math.Inf(-1)))
	b.pairs++
	b.str("x.nan")
	b.w(uint32(typeFloat64))
	b.w(math.NaN())
	b.kvU32("x.block_count", 4)
	md, err := Read(bytes.NewReader(b.bytes()), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := md["x.scale"]; ok {
		t.Error("array with -Inf should be dropped")
	}
	if _, ok := md["x.nan"]; ok {
		t.Error("NaN should be dropped")
	}
	if md["x.block_count"] != float64(4) {
		t.Error("parsing must continue after dropped values")
	}
	if _, err := json.Marshal(md); err != nil {
		t.Errorf("metadata must be JSON-encodable: %v", err)
	}
}

func TestNotGGUF(t *testing.T) {
	_, err := Read(bytes.NewReader([]byte("NOPE\x03\x00\x00\x00")), nil)
	if !errors.Is(err, ErrNotGGUF) {
		t.Errorf("err = %v, want ErrNotGGUF", err)
	}
}

func TestHostileLength(t *testing.T) {
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(0))
	_ = binary.Write(&b, binary.LittleEndian, uint64(1))
	_ = binary.Write(&b, binary.LittleEndian, uint64(1<<62)) // key length
	if _, err := Read(&b, nil); err == nil {
		t.Error("expected an error for an absurd string length")
	}
}
