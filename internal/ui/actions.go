package ui

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/registry"
	"github.com/braankoo/Tokpit/internal/state"
)

// ─── Dialog ────────────────────────────────────────────────────────────────

type dialogKey struct {
	key   string
	label string
	run   func() tea.Cmd // nil just closes
}

// dialog is a modal question drawn over the screen. Esc always closes it.
type dialog struct {
	title string
	lines []string
	keys  []dialogKey
}

func (d *dialog) view(maxW int) string {
	var b strings.Builder
	b.WriteString(sHeading.Render(d.title) + "\n\n")
	for _, l := range d.lines {
		b.WriteString(l + "\n")
	}
	b.WriteString("\n")
	var keys []string
	for _, k := range d.keys {
		keys = append(keys, sBold.Render("["+k.key+"]")+" "+k.label)
	}
	keys = append(keys, sDim.Render("[esc] close"))
	b.WriteString(strings.Join(keys, "   "))
	inner := max(20, maxW-6) // border and padding
	content := b.String()
	if lipgloss.Width(content) > inner {
		content = lipgloss.NewStyle().Width(inner).Render(content)
	}
	return sBox.Render(content)
}

func (a *App) dialogKey(key string) tea.Cmd {
	d := a.dialog
	if key == "esc" {
		a.dialog = nil
		return nil
	}
	for _, k := range d.keys {
		if k.key == key {
			a.dialog = nil
			if k.run != nil {
				return k.run()
			}
			return nil
		}
	}
	return nil
}

// ─── Memory check before loading ───────────────────────────────────────────

// withMemoryCheck runs proceed(ctx) if the model fits now; otherwise it asks,
// offering the largest context that fits.
func (a *App) withMemoryCheck(ref string, numCtx int, verb string, proceed func(int) tea.Cmd) tea.Cmd {
	mi := a.st.Info[ref]
	if mi == nil || !mi.HasArch {
		return proceed(numCtx)
	}
	if r, ok := a.st.LoadedIn(ref, a.st.RunnerFor(ref)); ok && r.ContextLength == numCtx {
		return proceed(numCtx) // already in memory exactly like this
	}
	res := a.st.ResourcesFor(ref)
	est := mi.Estimate(numCtx, fit.KVF16)
	if est.Total <= res.Now {
		return proceed(numCtx)
	}
	best := fit.MaxContext(mi.Arch, mi.Weights, fit.KVF16, res.Now)
	lines := []string{
		"With " + fmtCtx(numCtx) + " context, " + ref + " needs about " + sBold.Render(fmtBytes(est.Total)) + ".",
		"Available for models right now: " + sBold.Render(fmtBytes(res.Now)) + ".",
		"",
		sDim.Render("Going ahead anyway may push the system into swap and slow everything down."),
	}
	var keys []dialogKey
	if best >= 1024 {
		keys = append(keys, dialogKey{key: "y", label: verb + " with " + fmtCtx(best), run: func() tea.Cmd { return proceed(best) }})
	}
	if others, size := a.otherLoaded(ref); len(others) > 0 && est.Total <= res.Now+size {
		names := make([]string, len(others))
		for i, l := range others {
			names[i] = l.Name + " (" + loadedSize(l) + ")"
		}
		lines = append(lines, "", "It fits if "+strings.Join(names, ", ")+" is unloaded.")
		keys = append(keys, dialogKey{key: "u", label: "unload and " + verb, run: func() tea.Cmd {
			return a.unloadThen(others, func() tea.Cmd { return proceed(numCtx) })
		}})
	}
	keys = append(keys,
		dialogKey{key: "f", label: verb + " anyway", run: func() tea.Cmd { return proceed(numCtx) }},
		dialogKey{key: "n", label: "cancel"})
	a.dialog = &dialog{title: "Not enough memory right now", lines: lines, keys: keys}
	return nil
}

func (a *App) rememberCtx(ref string, c int) {
	a.ctxSel[ref] = c
	a.st.Config.SetModelCtx(ref, c)
	a.saveConfig()
}

func (a *App) saveConfig() {
	a.statusErr = false
	if a.env.Demo {
		return // the demo never writes settings
	}
	if err := a.st.Config.Save(); err != nil {
		a.setStatus("Could not save settings: "+err.Error(), true)
	}
}

// ─── Installed actions ─────────────────────────────────────────────────────

func (a *App) requireOllama() bool {
	if !a.st.OllamaUp() {
		a.setStatus("Ollama is not running. Panel 2 shows how to start it.", true)
		return false
	}
	return true
}

func (a *App) toggleLoad() tea.Cmd {
	ref := a.selectedRef()
	if a.agentHolds(ref) || a.comparing() {
		return nil
	}
	id := a.st.RunnerFor(ref)
	if l, ok := a.st.Loaded(ref); ok && l.Runner == id {
		a.setStatus("Unloading "+ref+" from "+state.RunnerName(id)+"…", false)
		return a.unloadModel(ref, id)
	}
	return a.loadModel(ref)
}

// loadModel brings ref into memory in its chosen runner.
func (a *App) loadModel(ref string) tea.Cmd {
	id := a.st.RunnerFor(ref)
	if !a.requireRunner(ref) {
		return nil
	}
	return a.withMemoryCheck(ref, a.selectedCtx(ref), "load", func(c int) tea.Cmd {
		a.rememberCtx(ref, c)
		a.setStatus("Loading "+ref+" in "+state.RunnerName(id)+" with "+fmtCtx(c)+" context…", false)
		r := a.runnerForUse(ref)
		return func() tea.Msg {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()
			if err := r.Load(ctx, ref, c); err != nil {
				return errStatus("load "+ref, err)
			}
			return actionDoneMsg{status: "Loaded " + ref + " in " + state.RunnerName(id) + " with " + fmtCtx(c) + " context"}
		}
	})
}

func (a *App) confirmDelete() tea.Cmd {
	ref := a.selectedRef()
	m, ok := a.st.InstalledModel(ref)
	if !ok || a.agentHolds(ref) || a.comparing() || !a.requireOllama() {
		return nil
	}
	a.dialog = &dialog{
		title: "Delete " + ref + "?",
		lines: []string{"Frees " + fmtBytes(m.Size) + " of disk space.", "", sDim.Render("You can download it again later.")},
		keys: []dialogKey{
			{key: "y", label: "delete", run: func() tea.Cmd {
				delete(a.chats, ref)
				return a.deleteModel(ref)
			}},
			{key: "n", label: "cancel"},
		},
	}
	return nil
}

// ─── Catalog actions ───────────────────────────────────────────────────────

// lookUp adds any registry model to the catalog and selects it.
func (a *App) lookUp(name string) tea.Cmd {
	r, err := registry.ParseRef(name)
	if err != nil {
		a.setStatus(err.Error(), true)
		return nil
	}
	ref := r.String()
	a.filter[pCatalog] = ""
	a.fitsOnly = false
	found := false
	for _, row := range a.st.Catalog {
		found = found || row.Ref == ref
	}
	if !found {
		a.st.Catalog = append([]state.CatalogRow{{Ref: ref, Tags: []string{"looked up"}}}, a.st.Catalog...)
	}
	for i, row := range a.catalogItems() {
		if row.Ref == ref {
			a.cursor[pCatalog] = i
		}
	}
	a.setStatus("Looking up "+ref+" in the Ollama registry…", false)
	return a.fetch(ref)
}

// ollamaModelDir is where Ollama keeps models, for the disk-space check.
func (a *App) ollamaModelDir() string {
	if b, ok := a.st.Report.Find("ollama"); ok && len(b.ModelDirs) > 0 {
		return b.ModelDirs[0]
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".ollama", "models")
}

func (a *App) confirmInstall(ref string) tea.Cmd {
	if ref == "" || !a.requireOllama() {
		return nil
	}
	if a.st.IsInstalled(ref) {
		a.setStatus(ref+" is already installed", false)
		return nil
	}
	if t := a.st.TaskFor(ref); t != nil && t.State == state.TaskRunning {
		a.setStatus(ref+" is already downloading (panel 5)", false)
		return nil
	}
	if a.st.ActiveTask() != nil {
		a.setStatus("Another download is running. A download queue comes in the next version.", true)
		return nil
	}
	mi := a.st.Info[ref]
	if mi == nil || mi.Loading {
		a.setStatus("Still reading metadata for "+ref+"…", false)
		return nil
	}

	lines := []string{label("Download") + sBold.Render(fmtBytes(mi.Weights))}
	enoughDisk := true
	if free, at, err := a.env.FreeDisk(a.ollamaModelDir()); err == nil {
		enoughDisk = free >= mi.Weights+gib
		st := sGood
		if !enoughDisk {
			st = sBad
		}
		lines = append(lines, label("Free disk")+st.Render(fmtBytes(free))+sDim.Render("  on "+at))
	}
	r := mi.Evaluate(a.st.ResourcesFor(ref))
	fitLine := verdictText(r.Verdict)
	switch r.Verdict {
	case fit.Fits:
		fitLine += sDim.Render(" with up to " + fmtCtx(r.MaxCtxNow) + " context now")
	case fit.FitsIfFreed:
		fitLine += sDim.Render(" with up to " + fmtCtx(r.MaxCtxFreed) + " context")
	}
	lines = append(lines, label("Here")+fitLine)
	if mi.License != "" {
		lines = append(lines, label("License")+truncate(mi.License, 60))
	}
	lines = append(lines, "", sDim.Render("It downloads in the background (panel 5)."))

	keys := []dialogKey{
		{key: "y", label: "download", run: func() tea.Cmd { return a.startDownload(ref, mi.Weights) }},
		{key: "n", label: "cancel"},
	}
	switch {
	case !enoughDisk:
		lines = append(lines, "", sBad.Render("Not enough free disk space (needs the model size plus 1 GiB)."))
		keys = []dialogKey{{key: "n", label: "close"}}
	case r.Verdict == fit.TooBig:
		lines = append(lines, "", sBad.Render("This model does not fit in this machine's memory. It would not run."))
	}
	a.dialog = &dialog{title: "Install " + ref + "?", lines: lines, keys: keys}
	return nil
}

// ─── Background downloads ──────────────────────────────────────────────────

type taskProgressMsg struct {
	id int
	p  ollama.PullProgress
}

type taskDoneMsg struct {
	id   int
	err  error
	note string // status line on success
}

func (a *App) startDownload(ref string, expected uint64) tea.Cmd {
	a.nextTaskID++
	id := a.nextTaskID
	t := state.NewTask(id, ref, expected, a.st.Now())
	a.st.Tasks = append([]*state.Task{t}, a.st.Tasks...)
	a.cursor[pTasks] = 0

	ctx, cancel := context.WithCancel(context.Background())
	ch := make(chan tea.Msg, 16)
	a.taskCancel[id], a.taskCh[id] = cancel, ch
	a.setStatus("Downloading "+ref+" in the background", false)

	ol := a.ol
	go func() {
		send := func(m tea.Msg) {
			select {
			case ch <- m:
			case <-ctx.Done():
			}
		}
		var last time.Time
		var lastStatus string
		err := ol.Pull(ctx, ref, func(p ollama.PullProgress) {
			// Ollama reports very often; a few updates a second are enough.
			if p.Status == lastStatus && time.Since(last) < 200*time.Millisecond {
				return
			}
			last, lastStatus = time.Now(), p.Status
			send(taskProgressMsg{id, p})
		})
		send(taskDoneMsg{id: id, err: err})
	}()
	return waitFor(ch)
}

func (a *App) findTask(id int) *state.Task {
	for _, t := range a.st.Tasks {
		if t.ID == id {
			return t
		}
	}
	return nil
}

func (a *App) updateTask(msg tea.Msg) tea.Cmd {
	switch msg := msg.(type) {
	case taskProgressMsg:
		t := a.findTask(msg.id)
		if t == nil || t.State != state.TaskRunning {
			return nil
		}
		t.Progress(msg.p.Status, msg.p.Digest, msg.p.Completed, msg.p.Total, a.st.Now())
		return waitFor(a.taskCh[msg.id])

	case taskDoneMsg:
		t := a.findTask(msg.id)
		a.endTask(msg.id)
		if t == nil || t.State != state.TaskRunning {
			return nil
		}
		now := a.st.Now()
		switch {
		case errors.Is(msg.err, context.Canceled):
			t.Finish(state.TaskCancelled, "", now)
			return nil
		case msg.err != nil:
			t.Finish(state.TaskFailed, msg.err.Error(), now)
			a.setStatus("Download of "+t.Ref+" failed: "+msg.err.Error(), true)
			return nil
		}
		t.Finish(state.TaskDone, "", now)
		if t.Kind == state.TaskRuntime {
			cmd := a.rescan()
			a.setStatus(msg.note, false)
			return cmd
		}
		a.setStatus("Installed "+t.Ref+" · c to chat with it", false)
		return a.loadLocal()
	}
	return nil
}

func (a *App) endTask(id int) {
	if cancel := a.taskCancel[id]; cancel != nil {
		cancel()
	}
	delete(a.taskCancel, id)
	delete(a.taskCh, id)
}

// cancelTask stops a download. The worker may exit without reporting back
// after cancellation, so the task is closed here.
func (a *App) cancelTask(t *state.Task) {
	if t == nil || t.State != state.TaskRunning {
		return
	}
	a.endTask(t.ID)
	t.Finish(state.TaskCancelled, "", a.st.Now())
	if t.Kind == state.TaskRuntime {
		a.setStatus("Cancelled the "+t.Ref+" install; nothing was changed.", false)
		return
	}
	a.setStatus("Cancelled "+t.Ref+". Installing it again resumes the download.", false)
}

func (a *App) clearFinishedTasks() {
	kept := a.st.Tasks[:0]
	for _, t := range a.st.Tasks {
		if t.State == state.TaskRunning {
			kept = append(kept, t)
		}
	}
	a.st.Tasks = kept
	a.clampCursors()
}
