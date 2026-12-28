package ui

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/llamacpp"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
)

// runnerAPI is what Tokpit needs to run a model. Every runner answers in
// Ollama's types, so the rest of the interface does not care which it is.
type runnerAPI interface {
	Running(ctx context.Context) ([]ollama.Running, error)
	Load(ctx context.Context, name string, numCtx int) error
	Unload(ctx context.Context, name string) error
	Chat(ctx context.Context, req ollama.ChatRequest, fn func(ollama.ChatChunk)) error
}

// llamaAPI is a running llama.cpp server.
type llamaAPI interface {
	runnerAPI
	Wait(ctx context.Context) error
	Reload(ctx context.Context) error
}

// llamaRunner runs Ollama's models in llama.cpp, starting the server when
// it is needed.
type llamaRunner struct {
	env    Env
	mu     *sync.Mutex // one change to the server's model list at a time
	bin    string
	models []llamacpp.Model
}

func (r *llamaRunner) api() (llamaAPI, bool) {
	s, ok := r.env.LlamaCppServer()
	if !ok {
		return nil, false
	}
	return r.env.LlamaCpp(s), true
}

func (r *llamaRunner) Running(ctx context.Context) ([]ollama.Running, error) {
	api, ok := r.api()
	if !ok {
		return nil, nil
	}
	return api.Running(ctx)
}

// ready loads name with numCtx, starting or updating the server first.
func (r *llamaRunner) ready(ctx context.Context, name string, numCtx int) (llamaAPI, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	api, up := r.api()
	loaded := map[string]int{}
	if up {
		if err := r.waitReady(ctx, api); err != nil {
			return nil, err
		}
		running, err := api.Running(ctx)
		if err != nil {
			return nil, err
		}
		for _, m := range running {
			loaded[m.Name] = m.ContextLength
		}
		if c, ok := loaded[name]; ok && c == numCtx {
			return api, nil
		}
	}

	// Models in memory keep their context, or the server would unload them.
	models, known := make([]llamacpp.Model, len(r.models)), false
	for i, m := range r.models {
		if c, ok := loaded[m.Name]; ok {
			m.Ctx = c
		}
		if m.Name == name {
			m.Ctx, known = numCtx, true
		}
		models[i] = m
	}
	if !known {
		return nil, fmt.Errorf("llama.cpp cannot read the file of %s; run it with Ollama", name)
	}
	if up {
		if err := r.env.WriteLlamaPreset(models); err != nil {
			return nil, err
		}
		if err := api.Reload(ctx); err != nil {
			return nil, err
		}
	} else {
		s, err := r.env.StartLlamaCpp(r.bin, models)
		if err != nil {
			return nil, fmt.Errorf("starting llama.cpp: %w", err)
		}
		api = r.env.LlamaCpp(s)
		if err := r.waitReady(ctx, api); err != nil {
			return nil, err
		}
	}
	return api, api.Load(ctx, name, numCtx)
}

// llamaStartTimeout is generous: the first start after an install or a
// reboot can take well over 10 seconds on macOS.
const llamaStartTimeout = 60 * time.Second

// waitReady returns once the server answers, or as soon as it has died.
func (r *llamaRunner) waitReady(ctx context.Context, api llamaAPI) error {
	ctx, cancel := context.WithTimeout(ctx, llamaStartTimeout)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- api.Wait(ctx) }()
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case err := <-done:
			return err
		case <-tick.C:
			if _, ok := r.env.LlamaCppServer(); !ok {
				return errors.New("llama.cpp stopped while it was starting; its log says why")
			}
		}
	}
}

func (r *llamaRunner) Load(ctx context.Context, name string, numCtx int) error {
	_, err := r.ready(ctx, name, numCtx)
	return err
}

func (r *llamaRunner) Unload(ctx context.Context, name string) error {
	api, ok := r.api()
	if !ok {
		return nil
	}
	return api.Unload(ctx, name)
}

func (r *llamaRunner) Chat(ctx context.Context, req ollama.ChatRequest, fn func(ollama.ChatChunk)) error {
	api, err := r.ready(ctx, req.Model, req.NumCtx)
	if err != nil {
		return err
	}
	return api.Chat(ctx, req, fn)
}

// movingRunner frees the copies of a model other runners hold before using
// it, so a model is never in memory twice.
type movingRunner struct {
	runnerAPI
	name string
	from []runnerAPI
}

func (r movingRunner) move(ctx context.Context) error {
	for _, f := range r.from {
		if err := f.Unload(ctx, r.name); err != nil {
			return fmt.Errorf("unloading it from the other runner: %w", err)
		}
	}
	return nil
}

func (r movingRunner) Load(ctx context.Context, name string, numCtx int) error {
	if err := r.move(ctx); err != nil {
		return err
	}
	return r.runnerAPI.Load(ctx, name, numCtx)
}

func (r movingRunner) Chat(ctx context.Context, req ollama.ChatRequest, fn func(ollama.ChatChunk)) error {
	if err := r.move(ctx); err != nil {
		return err
	}
	return r.runnerAPI.Chat(ctx, req, fn)
}

// ─── Choosing ──────────────────────────────────────────────────────────────

// runner returns the runner with the given ID; nil if it cannot be used.
func (a *App) runner(id string) runnerAPI {
	if id == state.LlamaCpp {
		b, ok := a.st.Report.Find(state.LlamaCpp)
		if !ok || b.Binary == "" {
			if _, up := a.env.LlamaCppServer(); !up {
				return nil
			}
		}
		return &llamaRunner{env: a.env, mu: &a.llamaMu, bin: b.Binary, models: a.llamaCppModels()}
	}
	if a.ol == nil {
		return nil
	}
	return a.ol
}

// runnerForUse is the chosen runner of ref, set up to take the model over
// from any other runner.
func (a *App) runnerForUse(ref string) runnerAPI {
	id := a.st.RunnerFor(ref)
	m := movingRunner{runnerAPI: a.runner(id), name: ref}
	for _, l := range a.st.Running {
		if l.Name == ref && l.Runner != id {
			if r := a.runner(l.Runner); r != nil {
				m.from = append(m.from, r)
			}
		}
	}
	return m
}

// requireRunner reports whether the runner chosen for ref can be used, and
// says what to do if not.
func (a *App) requireRunner(ref string) bool {
	if a.st.RunnerFor(ref) == state.Ollama {
		return a.requireOllama()
	}
	if a.runner(state.LlamaCpp) == nil {
		a.setStatus("llama.cpp is not installed. Install it from panel 2, or press r to pick another runner.", true)
		return false
	}
	return true
}

func (a *App) chooseRunner() tea.Cmd {
	ref := a.selectedRef()
	if ref == "" || a.agentHolds(ref) || a.comparing() {
		return nil
	}
	if s := a.chats[ref]; s != nil && s.streaming {
		a.setStatus("Wait for the reply to finish, or stop it with esc, before changing the runner.", true)
		return nil
	}
	current := a.st.RunnerFor(ref)
	d := &dialog{title: "Run " + ref + " with…"}
	add := func(key, id, detail string, usable bool) {
		mark := "  "
		if id == current {
			mark = sGood.Render("● ")
		}
		d.lines = append(d.lines, mark+pad(state.RunnerName(id), 11)+sDim.Render(detail))
		if usable {
			d.keys = append(d.keys, dialogKey{key: key, label: state.RunnerName(id), run: func() tea.Cmd { return a.setRunner(ref, id) }})
		}
	}

	detail := "running"
	if !a.st.OllamaUp() {
		detail = "not running, start it from panel 2"
	}
	add("o", state.Ollama, detail, a.ol != nil)

	hasFile := false
	for _, m := range a.llamaCppModels() {
		hasFile = hasFile || m.Name == ref
	}
	b, _ := a.st.Report.Find(state.LlamaCpp)
	_, up := a.env.LlamaCppServer()
	switch {
	case b.State == backend.NotInstalled && !up:
		detail = "not installed, install it from panel 2"
	case !hasFile:
		detail = "cannot read this model's file"
	case up:
		detail = "running, uses the file Ollama downloaded"
	default:
		detail = "starts when needed, uses the file Ollama downloaded"
	}
	add("l", state.LlamaCpp, detail, hasFile && a.runner(state.LlamaCpp) != nil)
	a.dialog = d
	return nil
}

// setRunner remembers the runner for ref and starts the model in it.
func (a *App) setRunner(ref, id string) tea.Cmd {
	a.st.Config.SetModelRunner(ref, id)
	if s := a.chats[ref]; s != nil {
		s.checked = false
	}
	a.saveConfig()
	if _, ok := a.st.LoadedIn(ref, id); ok {
		if !a.statusErr {
			a.setStatus(ref+" is already running in "+state.RunnerName(id)+" · c chats with it", false)
		}
		return nil
	}
	return a.loadModel(ref)
}

// ─── What is running ───────────────────────────────────────────────────────

// runningSet is what each runner holds in memory.
type runningSet struct {
	ollama   []ollama.Running
	llama    []ollama.Running
	olErr    error
	llamaErr error
}

// pollRunning returns a function that asks every runner what it holds.
func (a *App) pollRunning() func(ctx context.Context) runningSet {
	ol, lc := a.ol, &llamaRunner{env: a.env}
	return func(ctx context.Context) runningSet {
		var s runningSet
		if ol != nil {
			s.ollama, s.olErr = ol.Running(ctx)
		}
		s.llama, s.llamaErr = lc.Running(ctx)
		return s
	}
}

// applyRunning updates the state and keeps the cursor on its model.
func (a *App) applyRunning(s runningSet) {
	ref := a.installedAt()
	a.setRunning(s)
	a.reselectInstalled(ref)
}

// setRunning updates the state; a runner that did not answer keeps its
// last known models.
func (a *App) setRunning(s runningSet) {
	if s.olErr == nil {
		for i := range s.ollama { // the agent's alias is its model
			if s.ollama[i].Name == agentAlias && a.agent.ref != "" {
				s.ollama[i].Name = a.agent.ref
			}
		}
		a.st.SetRunning(state.Ollama, s.ollama)
	}
	if s.llamaErr == nil {
		a.st.SetRunning(state.LlamaCpp, s.llama)
	}
}

// refresh updates the models after an action, and rescans when the action
// started llama.cpp, so the Runtimes panel shows Tokpit's server, also when it
// showed another one before.
func (a *App) refresh() tea.Cmd {
	if b, ok := a.st.Report.Find(state.LlamaCpp); ok && (b.State != backend.Running || b.Service != "tokpit") {
		if _, up := a.env.LlamaCppServer(); up {
			return a.detect() // reloads the models too
		}
	}
	if a.st.OllamaUp() {
		return a.loadLocal()
	}
	return a.readMem()
}

// ─── Making room ───────────────────────────────────────────────────────────

// proceedMsg continues an action once memory was freed.
type proceedMsg struct{ run func() tea.Cmd }

// otherLoaded lists models that could be unloaded to make room for ref.
func (a *App) otherLoaded(ref string) (out []state.Loaded, size uint64) {
	for _, l := range a.st.Running {
		if s := a.chats[l.Name]; l.Name == ref || l.Name == a.agent.ref || s != nil && s.streaming {
			continue
		}
		out = append(out, l)
		size += l.Size
	}
	return out, size
}

func (a *App) unloadThen(models []state.Loaded, then func() tea.Cmd) tea.Cmd {
	type job struct {
		api  runnerAPI
		name string
	}
	var jobs []job
	var names []string
	for _, m := range models {
		if r := a.runner(m.Runner); r != nil {
			jobs = append(jobs, job{r, m.Name})
			names = append(names, m.Name)
		}
	}
	a.setStatus("Unloading "+strings.Join(names, ", ")+"…", false)
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		var errs []error
		for _, j := range jobs {
			errs = append(errs, j.api.Unload(ctx, j.name))
		}
		if err := errors.Join(errs...); err != nil {
			return errStatus("unload", err)
		}
		return proceedMsg{then}
	}
}

// ─── Reply statistics ──────────────────────────────────────────────────────

// replyStats says what one reply cost.
type replyStats struct {
	runner     string
	read       int // prompt tokens processed for this reply
	cached     int // prompt tokens reused from the previous turn
	wrote      int // tokens generated, thinking included
	readSpeed  float64
	writeSpeed float64
	partial    bool // stopped early: counted by Tokpit, not by the runner
	numCtx     int
	memory     uint64 // context memory the conversation fills; 0 if unknown
	upperBound bool
}

func (r replyStats) used() int { return r.read + r.cached + r.wrote }

func (a *App) statsOf(s *chatSession, c ollama.ChatChunk) *replyStats {
	r := &replyStats{
		runner: s.runner, read: c.PromptEvalCount, cached: c.CachedCount, wrote: c.EvalCount,
		readSpeed: c.PromptTokensPerSecond(), writeSpeed: c.TokensPerSecond(), numCtx: s.numCtx,
	}
	if mi := a.st.Info[s.model]; mi != nil && mi.HasArch && mi.Arch.KVKnown() {
		r.memory = mi.Arch.KVBytes(r.used(), fit.KVF16)
		r.upperBound = mi.Arch.HasSlidingWindow()
	}
	return r
}

// lines renders the statistics shown under a reply.
func (r replyStats) lines(w int) string {
	if r.partial {
		s := fmt.Sprintf("%s · stopped after about %s", state.RunnerName(r.runner), tokens(r.wrote))
		if r.writeSpeed > 0 {
			s += fmt.Sprintf(" · %.1f tok/s", r.writeSpeed)
		}
		return sDim.Render(wrap(s, w))
	}
	read := "read " + tokens(r.read)
	if r.readSpeed > 0 {
		read += fmt.Sprintf(" at %.0f tok/s", r.readSpeed)
	}
	if r.cached > 0 {
		read += fmt.Sprintf(" (+%d reused)", r.cached)
	}
	wrote := "wrote " + tokens(r.wrote)
	if r.writeSpeed > 0 {
		wrote += fmt.Sprintf(" at %.1f tok/s", r.writeSpeed)
	}
	out := state.RunnerName(r.runner) + " · " + read + " · " + wrote

	mem := "chat so far " + tokens(r.used())
	if r.numCtx > 0 {
		mem += fmt.Sprintf(" of %s context (%d%%)", fmtCtx(r.numCtx), r.used()*100/r.numCtx)
	}
	if r.memory > 0 {
		about := "about "
		if r.upperBound {
			about = "up to "
		}
		mem += " · " + about + fmtBytes(r.memory) + " of memory"
	}
	return sDim.Render(wrap(out, w)) + "\n" + sDim.Render(wrap(mem, w))
}

func tokens(n int) string {
	if n == 1 {
		return "1 token"
	}
	return fmt.Sprintf("%d tokens", n)
}

// loadedSize is "1.1 GiB", marked when it is only an estimate.
func loadedSize(l state.Loaded) string {
	if l.Estimated {
		return "~" + fmtBytes(l.Size)
	}
	return fmtBytes(l.Size)
}
