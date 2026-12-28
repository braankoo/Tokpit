// Package gguf reads the metadata block at the start of a GGUF file.
//
// Only the key/value metadata is parsed; tensor data is never touched. The
// reader works on a stream, so it can be fed the first bytes of a remote file
// fetched with an HTTP Range request.
package gguf

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

// Value types defined by the GGUF format.
const (
	typeUint8   = 0
	typeInt8    = 1
	typeUint16  = 2
	typeInt16   = 3
	typeUint32  = 4
	typeInt32   = 5
	typeFloat32 = 6
	typeBool    = 7
	typeString  = 8
	typeArray   = 9
	typeUint64  = 10
	typeInt64   = 11
	typeFloat64 = 12
)

// Limits that protect against corrupt or hostile files.
const (
	maxStringLen     = 64 << 20
	maxKeptArrayLen  = 4096
	maxMetadataPairs = 1 << 20
)

// Metadata holds the parsed key/value pairs. Numbers are stored as float64,
// strings as string, booleans as bool and small numeric arrays as []float64.
// String arrays and large arrays (tokenizer vocabularies) are skipped, and so
// are values holding NaN or ±Inf, which JSON (and so the cache) cannot store.
type Metadata map[string]any

// ErrNotGGUF is returned when the stream does not start with the GGUF magic.
var ErrNotGGUF = errors.New("not a GGUF file")

// StopFunc is consulted before each key is read. Returning true ends parsing
// early and returns what has been collected so far.
type StopFunc func(key string, collected Metadata) bool

// Read parses metadata from r. If stop is nil, all pairs are read.
func Read(r io.Reader, stop StopFunc) (Metadata, error) {
	br := bufio.NewReaderSize(r, 64<<10)
	p := &parser{r: br}

	var magic [4]byte
	if _, err := io.ReadFull(br, magic[:]); err != nil {
		return nil, fmt.Errorf("read magic: %w", err)
	}
	if string(magic[:]) != "GGUF" {
		return nil, ErrNotGGUF
	}
	version := p.u32()
	if p.err != nil {
		return nil, p.err
	}
	if version < 2 {
		return nil, fmt.Errorf("unsupported GGUF version %d", version)
	}
	_ = p.u64() // tensor count
	kvCount := p.u64()
	if p.err != nil {
		return nil, p.err
	}
	if kvCount > maxMetadataPairs {
		return nil, fmt.Errorf("implausible metadata count %d", kvCount)
	}

	md := Metadata{}
	for i := uint64(0); i < kvCount; i++ {
		key := p.str()
		if p.err != nil {
			return md, p.err
		}
		if stop != nil && stop(key, md) {
			return md, nil
		}
		typ := p.u32()
		v := p.value(typ)
		if p.err != nil {
			return md, fmt.Errorf("key %q: %w", key, p.err)
		}
		if v != nil {
			md[key] = v
		}
	}
	return md, nil
}

type parser struct {
	r   *bufio.Reader
	err error
	buf [8]byte
}

func (p *parser) read(n int) []byte {
	if p.err != nil {
		return p.buf[:n]
	}
	_, p.err = io.ReadFull(p.r, p.buf[:n])
	return p.buf[:n]
}

func (p *parser) u8() uint8   { return p.read(1)[0] }
func (p *parser) u16() uint16 { return binary.LittleEndian.Uint16(p.read(2)) }
func (p *parser) u32() uint32 { return binary.LittleEndian.Uint32(p.read(4)) }
func (p *parser) u64() uint64 { return binary.LittleEndian.Uint64(p.read(8)) }

func (p *parser) str() string {
	n := p.u64()
	if p.err != nil {
		return ""
	}
	if n > maxStringLen {
		p.err = fmt.Errorf("string length %d too large", n)
		return ""
	}
	b := make([]byte, n)
	_, p.err = io.ReadFull(p.r, b)
	return string(b)
}

func (p *parser) skip(n uint64) {
	if p.err != nil {
		return
	}
	_, p.err = io.CopyN(io.Discard, p.r, int64(n))
}

func finite(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) }

func scalarSize(typ uint32) (uint64, bool) {
	switch typ {
	case typeUint8, typeInt8, typeBool:
		return 1, true
	case typeUint16, typeInt16:
		return 2, true
	case typeUint32, typeInt32, typeFloat32:
		return 4, true
	case typeUint64, typeInt64, typeFloat64:
		return 8, true
	}
	return 0, false
}

func (p *parser) number(typ uint32) float64 {
	switch typ {
	case typeUint8:
		return float64(p.u8())
	case typeInt8:
		return float64(int8(p.u8()))
	case typeUint16:
		return float64(p.u16())
	case typeInt16:
		return float64(int16(p.u16()))
	case typeUint32:
		return float64(p.u32())
	case typeInt32:
		return float64(int32(p.u32()))
	case typeFloat32:
		return float64(math.Float32frombits(p.u32()))
	case typeUint64:
		return float64(p.u64())
	case typeInt64:
		return float64(int64(p.u64()))
	case typeFloat64:
		return math.Float64frombits(p.u64())
	}
	p.err = fmt.Errorf("unknown numeric type %d", typ)
	return 0
}

// value reads one value of the given type. It returns nil for values that are
// deliberately skipped.
func (p *parser) value(typ uint32) any {
	switch typ {
	case typeBool:
		return p.u8() != 0
	case typeString:
		return p.str()
	case typeArray:
		return p.array()
	}
	if _, ok := scalarSize(typ); ok {
		if f := p.number(typ); finite(f) {
			return f
		}
		return nil
	}
	p.err = fmt.Errorf("unknown value type %d", typ)
	return nil
}

func (p *parser) array() any {
	elem := p.u32()
	n := p.u64()
	if p.err != nil {
		return nil
	}
	if size, ok := scalarSize(elem); ok && elem != typeBool {
		if n > maxKeptArrayLen {
			if n > math.MaxUint64/size {
				p.err = fmt.Errorf("array length %d too large", n)
				return nil
			}
			p.skip(n * size)
			return nil
		}
		out := make([]float64, n)
		ok := true
		for i := range out {
			out[i] = p.number(elem)
			ok = ok && finite(out[i])
		}
		if !ok {
			return nil
		}
		return out
	}
	// Strings, bools and nested arrays: skip element by element.
	for i := uint64(0); i < n && p.err == nil; i++ {
		switch elem {
		case typeString:
			l := p.u64()
			if l > maxStringLen {
				p.err = fmt.Errorf("string length %d too large", l)
				return nil
			}
			p.skip(l)
		case typeBool:
			p.u8()
		case typeArray:
			p.array()
		default:
			p.err = fmt.Errorf("unknown array element type %d", elem)
		}
	}
	return nil
}
