// Package state holds everything the interface shows. Producers (scans,
// timers, background tasks) change it through the UI's update loop; panels
// only read it. All derived answers (budgets, fit, defaults) live here so
// every panel agrees on them.
package state

import (
	"slices"
	"strings"
	"time"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/config"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/sysinfo"
)

// ModelInfo is everything known about one model, from the registry or from
// the installed copy.
type ModelInfo struct {
	Ref       string
	Params    string // "8.2B"
	Quant     string // "Q4_K_M"
	Family    string
	Weights   uint64
	Arch      fit.Arch
	HasArch   bool
	License   string // first line
	RecParams string // recommended sampling parameters
	Tools     bool   // can call tools; known for installed models only
	Local     bool   // metadata came from the installed copy
	Err       error
	Loading   bool
}

// Evaluate judges the model against r with the default (f16) KV cache.
func (m *ModelInfo) Evaluate(r fit.Resources) fit.Result {
	if m == nil || !m.HasArch {
		return fit.Result{Verdict: fit.Unknown}
	}
	return fit.Evaluate(m.Arch, m.Weights, fit.KVF16, r)
}

// Estimate is the memory needed at ctx.
func (m *ModelInfo) Estimate(ctx int, kv fit.KVType) fit.Estimate {
	return fit.EstimateMemory(m.Arch, m.Weights, ctx, kv)
}

// CatalogRow is one suggested or searched model.
type CatalogRow struct {
	Ref    string
	Tags   []string
	New    bool // came with the last refresh
	Online bool // from Ollama's library, not built in
}

// Runner IDs, the same as the backends'.
const (
	Ollama   = "ollama"
	LlamaCpp = "llamacpp"
)

// RunnerName is how a runner is shown.
func RunnerName(id string) string {
	if id == LlamaCpp {
		return "llama.cpp"
	}
	return "Ollama"
}

// Loaded is a model in memory and the runner holding it.
type Loaded struct {
	ollama.Running
	Runner    string
	Estimated bool // Size is computed, not reported or measured
}

// State is the single source of truth for the interface.
type State struct {
	Sys      sysinfo.Info
	SysReady bool

	Report      backend.Report
	ReportReady bool
	// OllamaURL is set when Ollama answered during the last scan.
	OllamaURL string
	// OllamaDown is set when Ollama stopped answering since that scan.
	OllamaDown bool

	Installed []ollama.Model
	Running   []Loaded
	Info      map[string]*ModelInfo
	Catalog   []CatalogRow
	Tasks     []*Task

	Config *config.Config
	Now    func() time.Time
}

// New returns an empty state.
func New(cfg *config.Config, now func() time.Time) *State {
	if cfg == nil {
		cfg = &config.Config{}
	}
	if now == nil {
		now = time.Now
	}
	return &State{Info: map[string]*ModelInfo{}, Config: cfg, Now: now}
}

// OllamaUp reports whether Ollama can be used right now.
func (s *State) OllamaUp() bool { return s.OllamaURL != "" && !s.OllamaDown }

// Budget is the memory budget with the configured reserve.
func (s *State) Budget() sysinfo.Budget { return s.Sys.Budget(s.Config.ReserveBytes) }

// Resources is what a new model may use.
func (s *State) Resources() fit.Resources {
	b := s.Budget()
	return fit.Resources{Now: b.Now, Freed: b.Freed, VRAM: b.VRAM}
}

// ResourcesFor counts memory already held by ref itself as available.
func (s *State) ResourcesFor(ref string) fit.Resources {
	r := s.Resources()
	if m, ok := s.Loaded(ref); ok {
		r.Now += m.Size
	}
	return r
}

// IsInstalled reports whether Ollama has the model.
func (s *State) IsInstalled(ref string) bool {
	_, ok := s.InstalledModel(ref)
	return ok
}

// InstalledModel returns the installed model named ref.
func (s *State) InstalledModel(ref string) (ollama.Model, bool) {
	for _, m := range s.Installed {
		if m.Name == ref {
			return m, true
		}
	}
	return ollama.Model{}, false
}

// Loaded returns the loaded model named ref, preferring the copy in its
// chosen runner should two runners hold it.
func (s *State) Loaded(ref string) (Loaded, bool) {
	if m, ok := s.LoadedIn(ref, s.Config.ModelRunner(ref)); ok {
		return m, true
	}
	for _, m := range s.Running {
		if m.Name == ref {
			return m, true
		}
	}
	return Loaded{}, false
}

// LoadedIn returns the copy of ref that runner holds.
func (s *State) LoadedIn(ref, runner string) (Loaded, bool) {
	for _, m := range s.Running {
		if m.Name == ref && m.Runner == runner {
			return m, true
		}
	}
	return Loaded{}, false
}

// RunnerFor is the runner ref starts with: the chosen one, else the one
// already holding it, else Ollama.
func (s *State) RunnerFor(ref string) string {
	if r := s.Config.ModelRunner(ref); r != "" {
		return r
	}
	if m, ok := s.Loaded(ref); ok {
		return m.Runner
	}
	return Ollama
}

// SetRunning replaces the models runner holds. Sizes it could not measure
// are filled in with the estimate for their context.
func (s *State) SetRunning(runner string, models []ollama.Running) {
	var out []Loaded
	for _, m := range s.Running {
		if m.Runner != runner {
			out = append(out, m)
		}
	}
	for _, m := range models {
		l := Loaded{Running: m, Runner: runner}
		if l.Size == 0 {
			l.Estimated = true
			if mi := s.Info[m.Name]; mi != nil && mi.HasArch {
				l.Size = mi.Estimate(m.ContextLength, fit.KVF16).Total
			} else if im, ok := s.InstalledModel(m.Name); ok {
				l.Size = im.Size
			}
		}
		out = append(out, l)
	}
	// Ollama's first, whichever answered last.
	slices.SortStableFunc(out, func(a, b Loaded) int { return strings.Compare(b.Runner, a.Runner) })
	s.Running = out
}

// LoadedBytes is the RAM (not VRAM) held by loaded models.
func (s *State) LoadedBytes() uint64 {
	var n uint64
	for _, r := range s.Running {
		n += r.Size - min(r.Size, r.SizeVRAM)
	}
	return n
}

// CPUOnly reports whether no GPU helps inference.
func (s *State) CPUOnly() bool {
	for _, g := range s.Sys.GPUs {
		if g.Unified || g.Discrete() {
			return false
		}
	}
	return true
}

// DefaultCtx is the context a run starts with: the remembered one, else the
// largest that fits now, capped at 8k so prompts stay quick on CPUs.
func (s *State) DefaultCtx(ref string) int {
	mi := s.Info[ref]
	train := 0
	if mi != nil {
		train = mi.Arch.TrainCtx
	}
	capTrain := func(c int) int {
		if train > 0 {
			return min(c, train)
		}
		return c
	}
	if c := s.Config.ModelCtx(ref); c > 0 {
		return capTrain(c)
	}
	c := 4096
	if r := mi.Evaluate(s.ResourcesFor(ref)); r.MaxCtxNow > 0 {
		c = min(r.MaxCtxNow, 8192)
	}
	return capTrain(c)
}

// ActiveTask returns the running model download, if any. Runtime installs
// run beside it.
func (s *State) ActiveTask() *Task {
	for _, t := range s.Tasks {
		if t.State == TaskRunning && t.Kind == TaskModel {
			return t
		}
	}
	return nil
}

// TaskFor returns the newest task for ref.
func (s *State) TaskFor(ref string) *Task {
	for _, t := range s.Tasks {
		if t.Ref == ref {
			return t
		}
	}
	return nil
}
