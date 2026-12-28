package ui

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"charm.land/bubbles/v2/textinput"
	"charm.land/bubbles/v2/viewport"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/store"
)

const (
	comparePrompt = "Explain in a few sentences how a refrigerator keeps food cold."
	shortReply    = 256
	longReply     = 4096
	// minMeasured is the shortest reply whose speed is worth remembering.
	minMeasured = 20
)

// contender is one model in one runner.
type contender struct{ ref, runner string }

func (c contender) String() string { return c.ref + " in " + state.RunnerName(c.runner) }

type comparePhase int

const (
	phaseWaiting comparePhase = iota
	phaseLoading
	phaseReading
	phaseWriting
	phaseDone
	phaseFailed
	phaseStopped
)

type compareResult struct {
	contender
	phase    comparePhase
	since    time.Time // when the phase began
	load     time.Duration
	memory   uint64
	estimate bool // memory is estimated
	text     string
	thought  int // tokens of thinking
	live     int // tokens so far
	final    ollama.ChatChunk
	err      error
}

// comparison is the Compare tab: the same question to several contenders,
// one after the other.
type comparison struct {
	ref     string // the model it was opened for
	list    []contender
	listKey string // what list was built from
	picks   map[contender]bool
	cursor  int
	prompt  string
	long    bool // let replies end by themselves
	editing bool
	input   textinput.Model

	results []*compareResult // nil while choosing
	ctx     int
	running bool
	quit    bool // leave Tokpit once everything is put back
	cancel  context.CancelFunc
	ch      chan tea.Msg
	vp      viewport.Model
}

// Messages from a running comparison, for results[i].
type (
	comparePhaseMsg struct {
		c     *comparison
		i     int
		phase comparePhase
		load  time.Duration
		mem   ollama.Running
		err   error
	}
	compareChunkMsg struct {
		c *comparison
		i int
		k ollama.ChatChunk
	}
	compareDoneMsg struct {
		c   *comparison
		err error // the models that were in memory could not be put back
	}
)

// compareFor is the comparison shown for ref. Moving to a model that is not
// part of the last one starts a new choice; the question stays.
func (a *App) compareFor(ref string) *comparison {
	c := a.compare
	part := c != nil && (c.running || c.ref == ref || slices.ContainsFunc(c.results, func(r *compareResult) bool { return r.ref == ref }))
	if !part {
		n := &comparison{ref: ref, prompt: comparePrompt, picks: map[contender]bool{}, vp: viewport.New()}
		if c != nil {
			n.prompt, n.long = c.prompt, c.long
		}
		c, a.compare = n, n
	}
	if !c.running {
		a.listContenders(c)
	}
	return c
}

// listContenders fills the list: the model itself first, then the others.
func (a *App) listContenders(c *comparison) {
	key := fmt.Sprint(a.ol != nil, a.runner(state.LlamaCpp) != nil)
	for _, m := range a.st.Installed {
		key += " " + m.Name
	}
	if key == c.listKey {
		return
	}
	first := c.listKey == ""
	c.listKey, c.list = key, nil
	files := map[string]bool{}
	if a.runner(state.LlamaCpp) != nil {
		for _, m := range a.llamaCppModels() {
			files[m.Name] = true
		}
	}
	refs := []string{c.ref}
	for _, m := range a.st.Installed {
		if m.Name != c.ref {
			refs = append(refs, m.Name)
		}
	}
	for _, ref := range refs {
		if a.ol != nil {
			c.list = append(c.list, contender{ref, state.Ollama})
		}
		if files[ref] {
			c.list = append(c.list, contender{ref, state.LlamaCpp})
		}
	}
	if first {
		for _, k := range c.list {
			c.picks[k] = k.ref == c.ref
		}
	}
	c.cursor = max(0, min(c.cursor, len(c.list)-1))
}

func (c *comparison) picked() (out []contender) {
	for _, k := range c.list {
		if c.picks[k] {
			out = append(out, k)
		}
	}
	return out
}

func (c *comparison) maxTokens() int {
	if c.long {
		return longReply
	}
	return shortReply
}

// numCtx is the context everyone gets, so the figures can be compared.
func (c *comparison) numCtx() int {
	need := estimateTokens(c.prompt)*2 + c.maxTokens() + 512
	return max(4096, (need+4095)/4096*4096)
}

// comparing says whether a comparison has the machine, and tells the user.
func (a *App) comparing() bool {
	if a.compare == nil || !a.compare.running {
		return false
	}
	a.setStatus("A comparison is running and needs the machine for itself. Stop it with esc in the Compare tab.", true)
	return true
}

func (a *App) startCompare() tea.Cmd {
	c := a.compare
	if c == nil || c.running {
		return nil
	}
	jobs := c.picked()
	switch {
	case len(jobs) == 0:
		a.setStatus("Pick at least one with space.", true)
		return nil
	case a.agent.sess != nil || a.agent.busy:
		a.setStatus("The agent is open and would distort the result. Close it first (ctrl+x in its tab).", true)
		return nil
	}
	for _, s := range a.chats {
		if s.streaming {
			a.setStatus(s.model+" is writing a chat reply and would distort the result. Wait for it or stop it.", true)
			return nil
		}
	}
	for _, j := range jobs {
		if j.runner == state.Ollama && !a.requireOllama() {
			return nil
		}
	}

	var fits []contender
	var lines []string
	for _, j := range jobs {
		mi := a.st.Info[j.ref]
		if mi != nil && mi.HasArch {
			need := mi.Estimate(min(c.numCtx(), trainCtx(mi)), fit.KVF16).Total
			if have := a.st.ResourcesFor(j.ref).Now; need > have {
				lines = append(lines, fmt.Sprintf("%s needs about %s, %s is available.", j, fmtBytes(need), fmtBytes(have)))
				continue
			}
		}
		fits = append(fits, j)
	}
	if len(lines) == 0 {
		return a.runCompare(jobs)
	}
	var keys []dialogKey
	if len(fits) > 0 {
		keys = append(keys, dialogKey{key: "s", label: "leave out what does not fit", run: func() tea.Cmd { return a.runCompare(fits) }})
	}
	keys = append(keys, dialogKey{key: "f", label: "run all anyway", run: func() tea.Cmd { return a.runCompare(jobs) }},
		dialogKey{key: "n", label: "cancel"})
	lines = append(lines, "", sDim.Render("Going ahead anyway may push the system into swap and slow everything down."))
	a.dialog = &dialog{title: "Not enough memory right now", lines: lines, keys: keys}
	return nil
}

func trainCtx(mi *state.ModelInfo) int {
	if mi != nil && mi.HasArch && mi.Arch.TrainCtx > 0 {
		return mi.Arch.TrainCtx
	}
	return 1 << 30
}

func (a *App) runCompare(jobs []contender) tea.Cmd {
	c := a.compare
	ctx, cancel := context.WithCancel(context.Background())
	c.results, c.ctx, c.running, c.cancel, c.ch = nil, c.numCtx(), true, cancel, make(chan tea.Msg, 64)
	c.vp.GotoTop()

	r := compareRun{c: c, ch: c.ch, now: a.st.Now, poll: a.pollRunning(), runners: map[string]runnerAPI{},
		req: ollama.ChatRequest{Messages: []ollama.Message{{Role: "user", Content: c.prompt}}, MaxTokens: c.maxTokens()}}
	for _, id := range runnerOrder {
		if api := a.runner(id); api != nil {
			r.runners[id] = api
		}
	}
	refs := map[string]bool{}
	for _, j := range jobs {
		refs[j.ref] = true
		c.results = append(c.results, &compareResult{contender: j})
		r.jobs = append(r.jobs, compareJob{j, min(c.ctx, trainCtx(a.st.Info[j.ref]))})
	}
	for _, l := range a.st.Running {
		if refs[l.Name] {
			r.before = append(r.before, l)
		}
	}
	a.setStatus("Comparing: each one is loaded, asked and unloaded in turn", false)
	go r.run(ctx)
	return waitFor(c.ch)
}

type compareJob struct {
	contender
	ctx int
}

// compareRun does the work outside the interface.
type compareRun struct {
	c       *comparison
	ch      chan tea.Msg
	now     func() time.Time
	poll    func(context.Context) runningSet
	runners map[string]runnerAPI
	jobs    []compareJob
	req     ollama.ChatRequest
	before  []state.Loaded // compared models that were in memory
}

func (r compareRun) run(ctx context.Context) {
	for i, j := range r.jobs {
		if err := r.one(ctx, i, j); err != nil {
			phase := phaseFailed
			if ctx.Err() != nil {
				phase = phaseStopped
			}
			r.ch <- comparePhaseMsg{c: r.c, i: i, phase: phase, err: err}
		}
		if ctx.Err() != nil {
			break
		}
	}
	back, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	var errs []error
	for _, l := range r.before {
		if api := r.runners[l.Runner]; api != nil {
			errs = append(errs, api.Load(back, l.Name, l.ContextLength))
		}
	}
	r.ch <- compareDoneMsg{r.c, errors.Join(errs...)}
}

// one measures a contender from a fresh start: with the model loaded anew,
// nothing of the prompt is left over from an earlier request.
func (r compareRun) one(ctx context.Context, i int, j compareJob) error {
	api := r.runners[j.runner]
	if api == nil {
		return fmt.Errorf("%s cannot be used", state.RunnerName(j.runner))
	}
	r.ch <- comparePhaseMsg{c: r.c, i: i, phase: phaseLoading}
	if err := r.free(ctx, j.ref); err != nil {
		return err
	}
	// Whatever happens, it does not stay to take memory from the next one.
	defer func() {
		c, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		defer cancel()
		_ = r.free(c, j.ref)
	}()
	began := time.Now()
	if err := api.Load(ctx, j.ref, j.ctx); err != nil {
		return err
	}
	ready := comparePhaseMsg{c: r.c, i: i, phase: phaseReading, load: time.Since(began)}
	set := r.poll(ctx)
	for _, l := range map[string][]ollama.Running{state.Ollama: set.ollama, state.LlamaCpp: set.llama}[j.runner] {
		if l.Name == j.ref {
			ready.mem = l
		}
	}
	r.ch <- ready
	req := r.req
	req.Model, req.NumCtx = j.ref, j.ctx
	// The first request after loading also sets up the GPU, which would be
	// counted as slow reading.
	warm := req
	warm.Messages, warm.MaxTokens = []ollama.Message{{Role: "user", Content: "Hi"}}, 1
	if err := api.Chat(ctx, warm, func(ollama.ChatChunk) {}); err != nil {
		return err
	}
	finished := false
	err := api.Chat(ctx, req, func(k ollama.ChatChunk) {
		finished = finished || k.Done
		r.ch <- compareChunkMsg{r.c, i, k}
	})
	if err == nil && !finished {
		err = errors.New("the reply broke off")
	}
	return err
}

// free unloads every copy of ref.
func (r compareRun) free(ctx context.Context, ref string) error {
	set := r.poll(ctx)
	for id, list := range map[string][]ollama.Running{state.Ollama: set.ollama, state.LlamaCpp: set.llama} {
		for _, l := range list {
			if api := r.runners[id]; l.Name == ref && api != nil {
				if err := api.Unload(ctx, ref); err != nil {
					return fmt.Errorf("unloading it: %w", err)
				}
			}
		}
	}
	return ctx.Err()
}

func (a *App) updateCompare(msg tea.Msg) tea.Cmd {
	switch msg := msg.(type) {
	case comparePhaseMsg:
		r := msg.c.results[msg.i]
		r.phase, r.since, r.err = msg.phase, a.st.Now(), msg.err
		if msg.phase == phaseReading {
			r.load, r.memory = msg.load, msg.mem.Size
			if mi := a.st.Info[r.ref]; r.memory == 0 && mi != nil && mi.HasArch {
				r.memory, r.estimate = mi.Estimate(min(msg.c.ctx, trainCtx(mi)), fit.KVF16).Total, true
			}
		}
		return waitFor(msg.c.ch)

	case compareChunkMsg:
		r := msg.c.results[msg.i]
		if t := msg.k.Message; t.Content != "" || t.Thinking != "" {
			if r.phase == phaseReading {
				r.phase, r.since = phaseWriting, a.st.Now()
			}
			r.live++
			r.text += t.Content
			if t.Thinking != "" {
				r.thought++
			}
		}
		if msg.k.Done {
			r.phase, r.final = phaseDone, msg.k
			a.rememberSpeed(msg.c, r)
		}
		return waitFor(msg.c.ch)

	case compareDoneMsg:
		msg.c.running = false
		msg.c.cancel()
		stopped := false
		for _, r := range msg.c.results {
			if r.phase == phaseWaiting {
				r.phase = phaseStopped
			}
			stopped = stopped || r.phase == phaseStopped
		}
		if msg.c.quit {
			a.quitting = true
			return tea.Quit
		}
		switch {
		case msg.err != nil:
			a.setStatus("Could not load again what was in memory before: "+msg.err.Error(), true)
		case stopped:
			a.setStatus("Comparison stopped", false)
		default:
			a.setStatus("Comparison finished", false)
		}
		return a.refresh()
	}
	return nil
}

func (a *App) rememberSpeed(c *comparison, r *compareResult) {
	if r.final.EvalCount < minMeasured || r.final.TokensPerSecond() == 0 {
		return
	}
	v := store.Speed{Write: r.final.TokensPerSecond(), Read: r.final.PromptTokensPerSecond(), Memory: r.memory, Ctx: c.ctx, At: a.st.Now()}
	if err := a.env.Store.SetSpeed(r.ref, r.runner, v); err != nil {
		a.setStatus("Could not save the speed: "+err.Error(), true)
	}
}

func (c *comparison) stop() {
	if c.running {
		c.cancel()
	}
}

// ─── Keys ──────────────────────────────────────────────────────────────────

func compareIs(f func(c *comparison) bool) func(a *App) bool {
	return func(a *App) bool { return a.compare != nil && f(a.compare) }
}

var compareKeys = []binding{
	{keys: []string{"esc"}, label: "stop", help: "stop, and load again what was in memory before",
		when: compareIs(func(c *comparison) bool { return c.running }),
		run: do(func(a *App) tea.Cmd {
			a.compare.stop()
			a.setStatus("Stopping the comparison…", false)
			return nil
		})},
	{keys: []string{"enter"}, label: "run", help: "ask everyone picked, one after the other",
		when: compareIs(func(c *comparison) bool { return !c.running }),
		run:  do(func(a *App) tea.Cmd { return a.startCompare() })},
	{keys: []string{"space"}, label: "pick", when: compareIs((*comparison).choosing),
		run: do(func(a *App) tea.Cmd {
			if c := a.compare; c.cursor < len(c.list) {
				c.picks[c.list[c.cursor]] = !c.picks[c.list[c.cursor]]
			}
			return nil
		})},
	{keys: []string{"p"}, label: "question", help: "write the question to ask", when: compareIs((*comparison).choosing),
		run: do(func(a *App) tea.Cmd {
			c := a.compare
			c.input = textinput.New()
			c.input.Prompt = ""
			c.input.SetValue(c.prompt)
			c.input.CursorEnd()
			c.editing = true
			return c.input.Focus()
		})},
	{keys: []string{"l"}, label: "length", help: fmt.Sprintf("cut replies at %d tokens, or let them finish", shortReply),
		when: compareIs((*comparison).choosing),
		run:  do(func(a *App) tea.Cmd { a.compare.long = !a.compare.long; return nil })},
	{keys: []string{"e"}, label: "change", help: "back to the choice of models and the question",
		when: compareIs(func(c *comparison) bool { return !c.running && c.results != nil }),
		run:  do(func(a *App) tea.Cmd { a.compare.results = nil; return nil })},
	{keys: []string{"up", "down", "k", "j", "pgup", "pgdown"}, disp: "↑↓", label: "move", help: "move in the list, or scroll the replies",
		run: func(a *App, msg tea.KeyPressMsg) tea.Cmd { a.compareMove(msg.String()); return nil }},
	backToPanel,
}

func (c *comparison) choosing() bool { return !c.running && c.results == nil }

func (a *App) compareMove(k string) {
	c := a.compare
	if c == nil {
		return
	}
	d := map[string]int{"up": -1, "k": -1, "down": 1, "j": 1, "pgup": -10, "pgdown": 10}[k]
	if c.choosing() {
		c.cursor = max(0, min(c.cursor+d, len(c.list)-1))
	} else if d < 0 {
		c.vp.ScrollUp(-d)
	} else {
		c.vp.ScrollDown(d)
	}
}

func (a *App) comparePromptKey(msg tea.KeyPressMsg) tea.Cmd {
	c := a.compare
	switch msg.String() {
	case "esc":
		c.editing = false
		return nil
	case "enter":
		if s := strings.TrimSpace(c.input.Value()); s != "" {
			c.prompt = s
		}
		c.editing = false
		return nil
	}
	var cmd tea.Cmd
	c.input, cmd = c.input.Update(msg)
	return cmd
}

// ─── View ──────────────────────────────────────────────────────────────────

func (a *App) compareTab(ref string, w, h int) string {
	if !a.st.IsInstalled(ref) {
		return ""
	}
	c := a.compareFor(ref)
	if c.choosing() {
		return a.compareChoice(c, w, h)
	}
	return a.compareResults(c, w, h)
}

func (a *App) compareChoice(c *comparison, w, h int) string {
	var b strings.Builder
	b.WriteString(sTitle.Render("Compare") + sDim.Render(truncate("  ·  same question, one after the other", max(0, w-7))) + "\n\n")
	if c.editing {
		c.input.SetWidth(max(10, w-14))
		b.WriteString(label("Question") + c.input.View() + "\n")
	} else {
		lines := strings.Split(wrap(c.prompt, max(10, w-12)), "\n")
		for i, l := range lines[:min(3, len(lines))] {
			head := label("")
			if i == 0 {
				head = label("Question")
			}
			if i == 2 && len(lines) > 3 {
				l = truncate(strings.TrimRight(l, " ")+" …", w-12)
			}
			b.WriteString(head + strings.TrimRight(l, " ") + "\n")
		}
	}
	length := fmt.Sprintf("cut at %d tokens", shortReply)
	if c.long {
		length = "whole answer, can take minutes"
	}
	b.WriteString(label("Replies") + length + "\n")
	b.WriteString(label("Context") + fmtCtx(c.numCtx()) + sDim.Render(" for everyone") + "\n\n")

	used := strings.Count(b.String(), "\n")
	start, end := window(len(c.list), c.cursor, max(1, h-used-2))
	for i := start; i < end; i++ {
		k := c.list[i]
		mark := "  "
		if i == c.cursor && a.focus == focusMain {
			mark = sTitle.Render("▌ ")
		}
		box := sDim.Render("[ ] ")
		if c.picks[k] {
			box = sGood.Render("[x] ")
		}
		right := sDim.Render("not measured")
		if v, ok := a.env.Store.Speed(k.ref, k.runner); ok {
			right = fmt.Sprintf("%.1f tok/s ", v.Write) + sDim.Render(when(v.At, a.st.Now()))
		}
		b.WriteString(twoCols(mark+box+pad(k.ref, 18)+" "+sDim.Render(state.RunnerName(k.runner)), right, w) + "\n")
	}
	hint := "enter run · space pick · p question · l length"
	if a.focus != focusMain {
		hint = "enter to choose"
	}
	if c.editing {
		hint = "enter use this question · esc cancel"
	}
	b.WriteString("\n" + sDim.Render(truncate(hint, w)))
	return b.String()
}

// speed is the writing speed, also while the reply is being written.
func (r *compareResult) speed(now time.Time) float64 {
	if r.phase == phaseDone {
		return r.final.TokensPerSecond()
	}
	if d := now.Sub(r.since).Seconds(); r.phase == phaseWriting && d > 0.5 {
		return float64(r.live) / d
	}
	return 0
}

func (a *App) compareResults(c *comparison, w, h int) string {
	now := a.st.Now()
	fastest := 0.0
	for _, r := range c.results {
		fastest = max(fastest, r.speed(now))
	}
	wide := w >= 84
	var b strings.Builder
	b.WriteString(sBold.Render(truncate(c.prompt, w)) + "\n\n")
	if wide {
		b.WriteString(sDim.Render(pad("", 30)+pad("writes", 28)+pad("reads", 12)+pad("loads in", 10)+"memory") + "\n")
	}
	for _, r := range c.results {
		name := truncate(r.ref, 17)
		speed := r.speed(now)
		state_ := a.comparePhaseText(r, now)
		read, load, mem := "", "", ""
		if v := r.final.PromptTokensPerSecond(); v > 0 {
			read = fmt.Sprintf("%.0f tok/s", v)
		}
		if r.load > 0 {
			load = fmt.Sprintf("%.1fs", r.load.Seconds())
		}
		if r.memory > 0 {
			mem = fmtBytes(r.memory)
			if r.estimate {
				mem = "~" + mem
			}
		}
		meter := state_
		if speed > 0 {
			n := 14
			if !wide {
				n = 10
			}
			st := sEarlier
			if speed == fastest && !c.running && len(c.results) > 1 {
				st = sGood
			}
			meter = bar(n, []float64{speed / fastest}, []lipgloss.Style{st}) + " " + sBold.Render(fmt.Sprintf("%.1f", speed)) + " tok/s"
		}
		if wide {
			b.WriteString(truncate(pad(sBold.Render(name)+" "+sDim.Render(state.RunnerName(r.runner)), 30)+pad(meter, 28)+pad(read, 12)+pad(load, 10)+mem, w) + "\n")
			continue
		}
		b.WriteString(truncate(sBold.Render(name)+" "+sDim.Render(state.RunnerName(r.runner)), w) + "\n")
		if mem != "" && speed > 0 {
			meter += sDim.Render(" · " + mem)
		}
		b.WriteString(truncate("  "+meter, w) + "\n")
	}
	if s := c.conclusion(); s != "" {
		b.WriteString("\n" + wrap(s, w) + "\n")
	}
	b.WriteString("\n")

	hint := "enter run again · e change · ↑↓ scroll"
	if c.running {
		hint = "esc stops · what was in memory is loaded again at the end"
	}
	if a.focus != focusMain {
		hint = "enter to go in"
	}
	c.vp.SetWidth(w)
	c.vp.SetHeight(max(1, h-strings.Count(b.String(), "\n")-1))
	c.vp.SetContent(c.replies(w))
	return b.String() + c.vp.View() + "\n" + sDim.Render(truncate(hint, w))
}

func (a *App) comparePhaseText(r *compareResult, now time.Time) string {
	took := now.Sub(r.since).Round(time.Second).String()
	switch r.phase {
	case phaseWaiting:
		return sDim.Render("waiting")
	case phaseLoading:
		return a.spinner.View() + sDim.Render(" loading "+took)
	case phaseReading:
		return a.spinner.View() + sDim.Render(" reading "+took)
	case phaseWriting:
		return a.spinner.View() + sDim.Render(" writing")
	case phaseFailed:
		return sBad.Render("failed")
	case phaseStopped:
		return sDim.Render("stopped")
	}
	return sDim.Render("no speed given")
}

// conclusion names the winner, unless the difference may be chance.
func (c *comparison) conclusion() string {
	var done []*compareResult
	for _, r := range c.results {
		if r.phase == phaseDone && r.final.EvalCount >= minMeasured && r.final.TokensPerSecond() > 0 {
			done = append(done, r)
		}
	}
	if c.running || len(done) < 2 {
		return ""
	}
	slices.SortStableFunc(done, func(x, y *compareResult) int {
		return int(1000 * (y.final.TokensPerSecond() - x.final.TokensPerSecond()))
	})
	ratio := done[0].final.TokensPerSecond() / done[1].final.TokensPerSecond()
	if ratio < 1.1 {
		return "The two fastest are about the same: under 10% apart in one run says little."
	}
	return sGood.Render("Fastest: "+done[0].String()) + fmt.Sprintf(", %.1f× the next one", ratio)
}

// replies shows the answers side by side where they fit, else in turn.
func (c *comparison) replies(w int) string {
	n := len(c.results)
	cols := 1
	if n > 1 && (w-(n-1)*3)/n >= 34 {
		cols = n
	}
	cw := (w - (cols-1)*3) / cols
	blocks := make([]string, n)
	for i, r := range c.results {
		text := strings.TrimSpace(clean(r.text))
		st := lipgloss.NewStyle()
		switch {
		case r.err != nil && r.phase == phaseFailed:
			text, st = r.err.Error(), sBad
		case text == "" && r.thought > 0 && r.phase == phaseDone:
			text, st = fmt.Sprintf("Still thinking after %s, so there is no answer yet. For the whole answer press e, then l.", tokens(r.final.EvalCount)), sDim
		case text == "" && r.thought > 0:
			text, st = fmt.Sprintf("thinking… %s", tokens(r.thought)), sDim
		case r.phase == phaseDone && r.final.DoneReason == "length":
			text += " …"
		}
		b := sHeading.Render(truncate(r.ref, cw)) + "\n" + sDim.Render(state.RunnerName(r.runner))
		if r.phase == phaseDone {
			b += sDim.Render(" · " + tokens(r.final.EvalCount))
			if r.thought > 0 && r.text != "" {
				b += sDim.Render(fmt.Sprintf(", ~%d thinking", r.thought))
			}
		}
		lines := strings.Split(b, "\n")
		lines[1] = truncate(lines[1], cw)
		blocks[i] = strings.Join(lines, "\n") + "\n" + st.Width(cw).Render(text)
	}
	if cols == 1 {
		return strings.Join(blocks, "\n\n")
	}
	parts := []string{blocks[0]}
	for _, b := range blocks[1:] {
		parts = append(parts, "   ", b)
	}
	return lipgloss.JoinHorizontal(lipgloss.Top, parts...)
}
