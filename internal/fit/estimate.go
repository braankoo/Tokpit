package fit

// KVType is the element type of the KV cache.
type KVType int

const (
	KVF16 KVType = iota
	KVQ8
	KVQ4
)

// KVTypes lists all cache types, in display order.
var KVTypes = []KVType{KVF16, KVQ8, KVQ4}

func (k KVType) String() string {
	switch k {
	case KVQ8:
		return "q8_0"
	case KVQ4:
		return "q4_0"
	}
	return "f16"
}

// bytesPerElement is the storage cost of one cached element. q8_0 and q4_0
// store blocks of 32 values with one f16 scale: 34 and 18 bytes per block.
func (k KVType) bytesPerElement() float64 {
	switch k {
	case KVQ8:
		return 34.0 / 32
	case KVQ4:
		return 18.0 / 32
	}
	return 2
}

const (
	gib = 1 << 30

	// baseOverhead and overheadFraction approximate the runtime's compute
	// buffers and bookkeeping. Rough by design; benchmarks will refine them.
	baseOverhead     = gib / 2
	overheadFraction = 0.05

	// ctxStep is the granularity of suggested context sizes.
	ctxStep = 1024
)

// Estimate is the memory a model needs at a given context.
type Estimate struct {
	Weights  uint64
	KV       uint64
	Overhead uint64
	Total    uint64
	// UpperBound is set for sliding-window models: runtimes that cap the
	// window layers' cache use less than this.
	UpperBound bool
	// KVKnown is false when the architecture did not give enough to size
	// the KV cache; KV is then zero and Total is a lower bound.
	KVKnown bool
}

// Overhead returns the estimated runtime overhead for the given weights.
func Overhead(weights uint64) uint64 {
	return baseOverhead + uint64(float64(weights)*overheadFraction)
}

// KVBytes is the KV cache size for ctx tokens.
func (a Arch) KVBytes(ctx int, kv KVType) uint64 {
	return uint64(float64(a.KVElementsPerToken()) * float64(ctx) * kv.bytesPerElement())
}

// EstimateMemory estimates the memory needed to run a model with the given
// weight size at context ctx.
func EstimateMemory(a Arch, weights uint64, ctx int, kv KVType) Estimate {
	e := Estimate{
		Weights:    weights,
		Overhead:   Overhead(weights),
		UpperBound: a.HasSlidingWindow(),
		KVKnown:    a.KVKnown(),
	}
	if e.KVKnown {
		e.KV = a.KVBytes(ctx, kv)
	}
	e.Total = e.Weights + e.KV + e.Overhead
	return e
}

// MaxContext returns the largest context, a multiple of 1024 and at most the
// trained context, whose estimate fits in budget. It returns 0 if not even
// 1024 tokens fit, or if the KV cache cannot be sized.
func MaxContext(a Arch, weights uint64, kv KVType, budget uint64) int {
	if !a.KVKnown() {
		return 0
	}
	fixed := weights + Overhead(weights)
	if fixed >= budget {
		return 0
	}
	perToken := float64(a.KVElementsPerToken()) * kv.bytesPerElement()
	if perToken <= 0 {
		return 0
	}
	ctx := int(float64(budget-fixed) / perToken)
	if a.TrainCtx > 0 && ctx > a.TrainCtx {
		ctx = a.TrainCtx
	}
	ctx -= ctx % ctxStep
	if ctx < ctxStep {
		return 0
	}
	return ctx
}

// ContextSteps returns the context sizes to show in a table: powers of two
// from 2k up to the trained context, plus the trained context itself.
func ContextSteps(trained int) []int {
	if trained <= 0 {
		trained = 8192
	}
	var steps []int
	for c := 2048; c < trained; c *= 2 {
		steps = append(steps, c)
	}
	return append(steps, trained)
}
