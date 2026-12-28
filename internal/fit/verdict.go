package fit

// Resources is the memory a model may use on this machine.
type Resources struct {
	// Now is the budget available at this moment.
	Now uint64
	// Freed is the budget reachable by closing applications and unloading
	// other models.
	Freed uint64
	// VRAM is the free memory of discrete GPUs, already included in Now
	// and Freed. Zero on CPU-only and unified-memory machines.
	VRAM uint64
}

// Verdict says whether a model can run here.
type Verdict int

const (
	Unknown Verdict = iota
	Fits
	FitsIfFreed
	TooBig
)

// MinUsefulCtx is the smallest context counted as a fit.
const MinUsefulCtx = 4096

// Placement says where the model would run.
type Placement int

const (
	CPU Placement = iota
	GPU
	Split
)

func (p Placement) String() string {
	switch p {
	case GPU:
		return "GPU"
	case Split:
		return "GPU+CPU"
	}
	return "CPU"
}

// Result is the outcome of evaluating a model against Resources.
type Result struct {
	Verdict     Verdict
	MaxCtxNow   int
	MaxCtxFreed int
	Placement   Placement
}

// Evaluate decides whether a model fits.
func Evaluate(a Arch, weights uint64, kv KVType, r Resources) Result {
	minCtx := MinUsefulCtx
	if a.TrainCtx > 0 && a.TrainCtx < minCtx {
		minCtx = a.TrainCtx
	}

	res := Result{
		MaxCtxNow:   MaxContext(a, weights, kv, r.Now),
		MaxCtxFreed: MaxContext(a, weights, kv, r.Freed),
	}
	switch {
	case !a.KVKnown():
		// Without a KV size only the weights can be judged.
		if weights+Overhead(weights) > r.Freed {
			res.Verdict = TooBig
		} else {
			res.Verdict = Unknown
		}
	case res.MaxCtxNow >= minCtx:
		res.Verdict = Fits
	case res.MaxCtxFreed >= minCtx:
		res.Verdict = FitsIfFreed
	default:
		res.Verdict = TooBig
	}

	if r.VRAM > 0 {
		need := EstimateMemory(a, weights, minCtx, kv).Total
		if need <= r.VRAM {
			res.Placement = GPU
		} else {
			res.Placement = Split
		}
	}
	return res
}
