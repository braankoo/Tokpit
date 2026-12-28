package ui

import (
	"fmt"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/state"
)

// renderMain draws the main panel: tabs in the title, content for the
// selected item of the current left panel.
func (a *App) renderMain(w, h int) []string {
	focused := a.focus == focusMain
	tabs := a.tabsFor(a.panel)
	title := tabsTitle(tabs, a.currentTabIdx(), focused, w)
	inner, innerH := w-4, h-2

	var body string
	switch a.panel {
	case pMachine:
		body = a.machineOverview(inner)
	case pRuntimes:
		body = a.runtimeStatus(inner)
	case pTasks:
		body = a.taskProgress(inner)
	default:
		ref := a.selectedRef()
		switch {
		case ref == "":
			body = a.noSelection()
		case a.currentTab() == "Context":
			body = a.contextTab(ref, inner, innerH)
		case a.currentTab() == "Chat":
			body = a.chatTab(ref, inner, innerH)
		case a.currentTab() == "Compare":
			body = a.compareTab(ref, inner, innerH)
		case a.currentTab() == "Agent":
			if a.agentVisible() {
				body = a.agentSessionView(inner, innerH)
			} else {
				body = a.agentTab(ref, inner)
			}
		default:
			body = a.modelOverview(ref, inner)
		}
	}

	lines := strings.Split(strings.TrimRight(body, "\n"), "\n")
	footer := ""
	if a.focus == focusMain && a.currentTab() != "Chat" && a.activeAgent() == nil {
		footer = sDim.Render("esc back")
	}
	return renderBox(title, lines, w, h, focused, footer)
}

func (a *App) noSelection() string {
	if a.panel == pInstalled {
		return a.emptyInstalled()
	}
	return sDim.Render("Nothing selected.")
}

// wrap wraps text to w cells.
func wrap(s string, w int) string {
	return lipgloss.NewStyle().Width(max(10, w)).Render(s)
}

func label(s string) string { return sDim.Render(pad(s, 12)) }

// ─── Machine ───────────────────────────────────────────────────────────────

func (a *App) machineOverview(w int) string {
	if !a.st.SysReady {
		return a.spinner.View() + " Reading hardware…"
	}
	var b strings.Builder
	s := a.st.Sys
	m := s.Memory
	bud := a.st.Budget()

	b.WriteString(sHeading.Render("MACHINE") + "\n")
	fmt.Fprintf(&b, "%s%s/%s\n", label("System"), s.OS, s.Arch)
	cpu := s.CPU.Model
	if cpu == "" {
		cpu = "unknown CPU"
	}
	cores := fmt.Sprintf("%d cores, %d threads", s.CPU.Cores, s.CPU.Threads)
	if s.CPU.PerfCores > 0 {
		cores = fmt.Sprintf("%d cores (%d performance), %d threads", s.CPU.Cores, s.CPU.PerfCores, s.CPU.Threads)
	}
	fmt.Fprintf(&b, "%s%s\n%s%s\n", label("CPU"), cpu, label(""), cores)
	if len(s.GPUs) == 0 {
		b.WriteString(label("GPU") + "none usable → models run on the CPU\n")
	}
	for i, g := range s.GPUs {
		l := label("")
		if i == 0 {
			l = label("GPU")
		}
		var detail string
		switch {
		case g.Unified:
			src := "default share"
			if g.LimitIsSet {
				src = "iogpu.wired_limit_mb"
			}
			detail = fmt.Sprintf("unified memory, GPU may use %s (%s)", fmtBytes(g.Limit), src)
		case g.Integrated:
			detail = sDim.Render("integrated, shares RAM → CPU inference")
		case g.VRAMTotal > 0:
			detail = fmt.Sprintf("%s VRAM, %s free", fmtBytes(g.VRAMTotal), fmtBytes(sub(g.VRAMTotal, g.VRAMUsed)))
		default:
			detail = sDim.Render("VRAM unknown")
		}
		fmt.Fprintf(&b, "%s%s\n%s%s\n", l, g.Name, label(""), detail)
	}

	b.WriteString("\n" + sHeading.Render("MEMORY") + "\n")
	if m.Total == 0 {
		b.WriteString(sBad.Render("could not read memory") + "\n")
	} else {
		loaded := a.st.LoadedBytes()
		other := sub(sub(m.Total, m.Available), loaded)
		reclaim := sub(m.Available, m.Free)
		t := float64(m.Total)
		bw := min(50, max(10, w-24))
		fmt.Fprintf(&b, "%s%s %s\n", label("RAM"),
			bar(bw, []float64{float64(other) / t, float64(loaded) / t, float64(reclaim) / t},
				[]lipgloss.Style{sBad, sWarn, sDim}), fmtBytes(m.Total))
		fmt.Fprintf(&b, "%s%s apps  %s models  %s cache  %s free\n", label(""),
			sBad.Render("█")+" "+fmtBytes(other), sWarn.Render("█")+" "+fmtBytes(loaded),
			sDim.Render("█")+" "+fmtBytes(reclaim), fmtBytes(m.Free))
		fmt.Fprintf(&b, "%s%s\n", label("Available"), fmtBytes(m.Available))
		reserve := fmtBytes(bud.Reserve)
		if a.st.Config.ReserveBytes == 0 {
			reserve += sDim.Render("  (auto: 10% of RAM, at least 2 GiB)")
		}
		fmt.Fprintf(&b, "%s− %s\n", label("Reserve"), reserve)
		fmt.Fprintf(&b, "%s%s %s\n", label("For models"), sBold.Render(fmtBytes(bud.Now)), sDim.Render("now"))
		fmt.Fprintf(&b, "%s%s %s\n", label(""), fmtBytes(bud.Freed), sDim.Render("after closing apps and unloading models"))
		if bud.VRAM > 0 {
			fmt.Fprintf(&b, "%s%s of it is free GPU memory\n", label(""), fmtBytes(bud.VRAM))
		}
		if bud.GPULimited {
			fmt.Fprintf(&b, "%s%s\n", label(""), sDim.Render("capped by the GPU's share of unified memory"))
		}
		if m.CgroupLimit > 0 {
			fmt.Fprintf(&b, "%s%s %s\n", label("Container"), fmtBytes(m.CgroupLimit), sWarn.Render("limit applies (cgroup)"))
		}
		if m.PressureFree >= 0 {
			fmt.Fprintf(&b, "%s%d%% free %s\n", label("Pressure"), m.PressureFree, sDim.Render("(macOS)"))
		}
		if m.SwapTotal > 0 {
			fmt.Fprintf(&b, "%s%s, %s used %s\n", label("Swap"), fmtBytes(m.SwapTotal), fmtBytes(m.SwapUsed),
				sDim.Render("(never counted)"))
		}
		for _, r := range a.st.Running {
			fmt.Fprintf(&b, "%s%s %s %s%s\n", label("Loaded"), r.Name, loadedSize(r), sDim.Render("in "+state.RunnerName(r.Runner)+placed(r)), a.expiresIn(r.ExpiresAt))
		}
	}

	var warnings []string
	if a.st.ReportReady {
		warnings = append(warnings, a.st.Report.Warnings...)
		for _, be := range a.st.Report.Backends {
			warnings = append(warnings, be.Warnings...)
		}
	}
	warnings = append(warnings, s.Errors...)
	if len(warnings) > 0 {
		b.WriteString("\n" + sWarn.Bold(true).Render("WARNINGS") + "\n")
		for _, warn := range warnings {
			lines := strings.Split(wrap(warn, w-2), "\n")
			b.WriteString(sWarn.Render("! ") + strings.Join(lines, "\n  ") + "\n")
		}
	}
	return b.String()
}

// placed adds where the memory is, which only Ollama reports.
func placed(l state.Loaded) string {
	if l.Runner != state.Ollama {
		return ""
	}
	return " " + placement(l.Size, l.SizeVRAM)
}

func placement(size, vram uint64) string {
	switch {
	case vram >= size && size > 0:
		return "(GPU)"
	case vram > 0:
		return fmt.Sprintf("(%d%% GPU)", vram*100/size)
	}
	return "(RAM)"
}

func (a *App) expiresIn(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	d := t.Sub(a.st.Now()).Round(time.Second)
	switch {
	case d <= 0:
		return ""
	case d > 24*time.Hour:
		return sDim.Render(" · stays loaded")
	}
	return sDim.Render(" · unloads in " + d.String())
}

// ─── Runtimes ──────────────────────────────────────────────────────────────

func (a *App) runtimeStatus(w int) string {
	be, ok := a.selectedBackend()
	if !ok {
		return a.spinner.View() + " Looking for Ollama, llama.cpp, LM Studio, vLLM…"
	}
	var b strings.Builder
	st := sDim
	switch be.State {
	case backend.Running:
		st = sGood
	case backend.Installed:
		st = sWarn
	}
	b.WriteString(sTitle.Render(be.Name) + "  " + st.Render(be.State.String()) + "\n\n")
	row := func(k, v string) {
		if v != "" {
			fmt.Fprintf(&b, "%s%s\n", label(k), v)
		}
	}
	row("Address", be.Endpoint)
	if be.Version != "" {
		row("Version", fmtVersion(be.Version, true))
	}
	if be.Models >= 0 {
		row("Models", fmt.Sprint(be.Models))
	}
	row("Managed by", be.Service)
	row("Binary", be.Binary)
	for i, d := range be.ModelDirs {
		k := ""
		if i == 0 {
			k = "Model files"
		}
		row(k, d)
	}
	for _, l := range a.st.Running {
		if l.Runner == be.ID {
			row("Loaded", l.Name+" · "+loadedSize(l)+" at "+fmtCtx(l.ContextLength)+" context")
		}
	}
	b.WriteString("\n")
	switch {
	case be.State == backend.NotInstalled:
		b.WriteString(sBold.Render("i") + " install · shows what it will run and asks first\n")
	case be.ID == "llamacpp":
		b.WriteString(a.llamaCppStatus(be, w))
	case canToggleRuntime(a) && be.State == backend.Running:
		b.WriteString(sBold.Render("s") + " stop\n")
	case canToggleRuntime(a):
		b.WriteString(sBold.Render("s") + " start\n")
	case be.Hint != "":
		b.WriteString("Start it:\n  " + sBold.Render(be.Hint) + "\n")
	}
	if be.ID == "ollama" && be.State == backend.Running {
		b.WriteString("\n" + sDim.Render(wrap("Install, run, load and delete models from panels 3 and 4.", w)) + "\n")
	} else if be.State != backend.NotInstalled && be.ID != "ollama" && be.ID != "llamacpp" {
		b.WriteString("\n" + sDim.Render(wrap("Chatting through "+be.Name+" inside Tokpit arrives in a later version.", w)) + "\n")
	}
	for _, warn := range be.Warnings {
		b.WriteString("\n" + sWarn.Render("! ") + wrap(warn, w-2) + "\n")
	}
	if a.st.Report.HFCache != "" && a.cursor[pRuntimes] == len(a.runtimeItems())-1 {
		fmt.Fprintf(&b, "\n%s%d model repos in %s\n", label("HF cache"), a.st.Report.HFCacheModels, a.st.Report.HFCache)
	}
	return b.String()
}

// ─── Model overview ────────────────────────────────────────────────────────

func (a *App) modelOverview(ref string, w int) string {
	mi := a.st.Info[ref]
	var b strings.Builder
	title := sTitle.Render(ref)
	if a.st.IsInstalled(ref) {
		title += sGood.Render("  ● installed")
	}
	if r, ok := a.st.Loaded(ref); ok {
		title += sGood.Render("  · in " + state.RunnerName(r.Runner) + ", " + loadedSize(r))
		if r.ContextLength > 0 {
			title += sGood.Render(" at " + fmtCtx(r.ContextLength))
		}
	}
	b.WriteString(title + "\n")
	switch {
	case mi == nil || mi.Loading:
		b.WriteString("\n" + a.spinner.View() + " reading metadata…")
		return b.String()
	case !mi.HasArch:
		b.WriteString("\n" + sBad.Render("No architecture data"))
		if mi.Err != nil {
			b.WriteString(": " + mi.Err.Error())
		}
		return b.String()
	}
	ar := mi.Arch

	var facts []string
	for _, f := range []string{ar.Architecture, mi.Params, mi.Quant} {
		if strings.TrimSpace(f) != "" {
			facts = append(facts, f)
		}
	}
	b.WriteString(sDim.Render(strings.Join(facts, " · ")) + "\n\n")

	res := a.st.ResourcesFor(ref)
	r := mi.Evaluate(res)
	b.WriteString(verdictText(r.Verdict))
	switch r.Verdict {
	case fit.Fits:
		b.WriteString(" with up to " + sBold.Render(fmtCtx(r.MaxCtxNow)) + " context now")
	case fit.FitsIfFreed:
		b.WriteString(" up to " + fmtCtx(r.MaxCtxFreed) + " context once memory is freed")
	case fit.TooBig:
		b.WriteString(" — needs more memory than this machine has")
	}
	if r.Placement != fit.CPU && r.Verdict != fit.TooBig {
		b.WriteString(sDim.Render(" · runs on " + r.Placement.String()))
	}
	b.WriteString("\n\n")

	if a.panel == pInstalled {
		fmt.Fprintf(&b, "%s%s %s\n", label("Runs with"), state.RunnerName(a.st.RunnerFor(ref)), sDim.Render("(r changes it)"))
	}
	if mi.Local {
		tools := sDim.Render("no: chat only, cannot drive a coding agent")
		if mi.Tools {
			tools = "yes " + sDim.Render("(a opens the coding agent)")
		}
		b.WriteString(label("Tools") + tools + "\n")
	}
	if v := a.runnerSpeeds(ref); v != "" {
		fmt.Fprintf(&b, "%s%s %s\n", label("Measured"), v, sDim.Render("(m compares)"))
	}
	fmt.Fprintf(&b, "%s%s\n", label("Weights"), fmtBytes(mi.Weights))
	fmt.Fprintf(&b, "%s%s %s\n", label("Trained ctx"), fmtCtx(ar.TrainCtx), sDim.Render(fmt.Sprintf("(%d tokens)", ar.TrainCtx)))
	fmt.Fprintf(&b, "%s%d\n", label("Layers"), ar.Layers)
	if ar.KVKnown() {
		fmt.Fprintf(&b, "%s%s per token (f16)\n", label("KV cache"), fmtBytes(ar.KVBytes(1, fit.KVF16)))
	} else {
		b.WriteString(label("KV cache") + sWarn.Render("cannot be sized from the metadata") + "\n")
	}
	if ar.IsMoE() {
		fmt.Fprintf(&b, "%s%d experts, %d active %s\n", label("MoE"), ar.Experts, ar.ExpertsUsed,
			sDim.Render("(memory counts all, speed the active ones)"))
	}
	if ar.HasSlidingWindow() {
		fmt.Fprintf(&b, "%s%s\n", label("Attention"), sWarn.Render(fmt.Sprintf("sliding window %d: totals are an upper bound", ar.SlidingWindow)))
	}
	if mi.License != "" {
		fmt.Fprintf(&b, "%s%s\n", label("License"), truncate(mi.License, w-12))
	}
	if mi.RecParams != "" {
		fmt.Fprintf(&b, "%s%s\n", label("Defaults"), wrapIndent(mi.RecParams, w-12, 12))
	}
	if t := a.st.TaskFor(ref); t != nil && t.State == state.TaskRunning {
		fmt.Fprintf(&b, "\n%s %.0f%%\n", sTitle.Render("↓ downloading"), t.Fraction()*100)
	}

	b.WriteString("\n")
	switch {
	case a.panel == pInstalled:
		b.WriteString(sDim.Render("c chat · space load/unload · r runner · t context · d delete") + "\n")
	case a.st.IsInstalled(ref):
		b.WriteString(sDim.Render("c chat · t context") + "\n")
	case a.panel == pCatalog:
		b.WriteString(sDim.Render("i install · t context") + "\n")
	}
	return b.String()
}

// wrapIndent wraps s to w and indents continuation lines by n spaces.
func wrapIndent(s string, w, n int) string {
	lines := strings.Split(wrap(s, w), "\n")
	return strings.Join(lines, "\n"+strings.Repeat(" ", n))
}

// ─── Tasks ─────────────────────────────────────────────────────────────────

func (a *App) taskProgress(w int) string {
	t := a.selectedTask()
	if t == nil {
		return sDim.Render("No downloads yet.\n\nInstall a model from the Catalog (4) with i;\nit downloads here while you keep working.")
	}
	var b strings.Builder
	title := "Download " + t.Ref
	if t.Kind == state.TaskRuntime {
		title = "Install " + t.Ref
	}
	b.WriteString(sTitle.Render(title) + "\n\n")
	done, total := t.Totals()
	bw := min(60, max(10, w-8))
	b.WriteString(bar(bw, []float64{t.Fraction()}, []lipgloss.Style{sTitle}) + fmt.Sprintf(" %3.0f%%\n", t.Fraction()*100))
	fmt.Fprintf(&b, "%s of %s\n\n", fmtBytes(done), fmtBytes(total))

	switch t.State {
	case state.TaskRunning:
		fmt.Fprintf(&b, "%s%s\n", label("Status"), t.Status)
		if t.Speed > 0 {
			fmt.Fprintf(&b, "%s%s/s\n", label("Speed"), fmtBytes(uint64(t.Speed)))
		}
		if eta := t.ETA(); eta > 0 {
			fmt.Fprintf(&b, "%s%s\n", label("Left"), eta.Round(time.Second))
		}
		fmt.Fprintf(&b, "%s%s\n", label("Running for"), a.st.Now().Sub(t.Started).Round(time.Second))
		if t.Kind == state.TaskRuntime {
			b.WriteString("\n" + sDim.Render("x cancel · nothing changes until the download is complete and checked") + "\n")
		} else {
			b.WriteString("\n" + sDim.Render("x cancel · Ollama keeps partial downloads and resumes them") + "\n")
		}
	case state.TaskDone:
		fmt.Fprintf(&b, "%s%s in %s\n", label("Result"), sGood.Render("installed"), t.Finished.Sub(t.Started).Round(time.Second))
	case state.TaskCancelled:
		note := "cancelled · installing again resumes it"
		if t.Kind == state.TaskRuntime {
			note = "cancelled · nothing was changed"
		}
		fmt.Fprintf(&b, "%s%s\n", label("Result"), sDim.Render(note))
	case state.TaskFailed:
		fmt.Fprintf(&b, "%s%s\n", label("Result"), sBad.Render("failed"))
		b.WriteString(wrap(t.Err, w) + "\n")
	}
	return b.String()
}

// llamaCppStatus explains starting llama.cpp, or how to use it once running.
func (a *App) llamaCppStatus(be backend.Backend, w int) string {
	var b strings.Builder
	if be.State != backend.Running {
		n := len(a.llamaCppModels())
		b.WriteString(sBold.Render("s") + " start\n\n")
		b.WriteString(sDim.Render(wrap(fmt.Sprintf("Starts llama-server on 127.0.0.1 with the %d models Ollama has downloaded, "+
			"so nothing is downloaded twice. Models load when first used, with the context Tokpit picks for each. "+
			"Models set to llama.cpp (r in panel 3) start it by themselves. It keeps running after Tokpit exits; s stops it.", n), w)) + "\n")
		return b.String()
	}
	if be.Service == "tokpit" {
		b.WriteString(sBold.Render("s") + " stop · " + sBold.Render("o") + " open its chat in the browser\n\n")
	} else {
		b.WriteString(sBold.Render("o") + " open its chat in the browser\n" + sDim.Render("Started outside Tokpit.") + "\n\n")
	}
	fmt.Fprintf(&b, "%s%s/v1\n", label("OpenAI API"), be.Endpoint)
	if srv, ok := a.env.LlamaCppServer(); ok && be.Service == "tokpit" {
		fmt.Fprintf(&b, "%s%s\n", label("Log"), srv.Log)
		fmt.Fprintf(&b, "%s%s\n", label("Running for"), a.st.Now().Sub(srv.Started).Round(time.Second))
	}
	b.WriteString("\n" + sDim.Render(wrap("Model names are the same as in Ollama. In panel 3, r picks llama.cpp for a model.", w)) + "\n")
	return b.String()
}

// ─── Context tab ───────────────────────────────────────────────────────────

func (a *App) selectedCtx(ref string) int {
	if c, ok := a.ctxSel[ref]; ok {
		return c
	}
	return a.st.DefaultCtx(ref)
}

func (a *App) stepContext(key string) {
	ref := a.selectedRef()
	mi := a.st.Info[ref]
	if mi == nil || !mi.HasArch {
		return
	}
	steps := fit.ContextSteps(mi.Arch.TrainCtx)
	c := a.selectedCtx(ref)
	switch key {
	case "up", "k":
		for i := len(steps) - 1; i >= 0; i-- {
			if steps[i] < c {
				c = steps[i]
				break
			}
		}
	case "down", "j":
		for _, s := range steps {
			if s > c {
				c = s
				break
			}
		}
	case "left", "h":
		c = max(1024, c-1024)
	case "right", "l":
		c = min(mi.Arch.TrainCtx, c+1024)
	}
	a.ctxSel[ref] = c
}

// useContext runs the model with the selected context, or offers to install.
func (a *App) useContext() tea.Cmd {
	ref := a.selectedRef()
	if !a.st.IsInstalled(ref) {
		return a.confirmInstall(ref)
	}
	return a.startChat(ref, a.selectedCtx(ref))
}

func (a *App) contextTab(ref string, w, h int) string {
	mi := a.st.Info[ref]
	if mi == nil || mi.Loading {
		return a.spinner.View() + " reading metadata…"
	}
	if !mi.HasArch {
		return sBad.Render("No architecture data for " + ref)
	}
	ar := mi.Arch
	res := a.st.ResourcesFor(ref)
	sel := a.selectedCtx(ref)
	var b strings.Builder

	b.WriteString(sTitle.Render(ref) + sDim.Render(fmt.Sprintf("  ·  %s weights · %s per token", fmtBytes(mi.Weights), fmtBytes(ar.KVBytes(1, fit.KVF16)))) + "\n\n")
	b.WriteString(sDim.Render("  "+padLeft("CONTEXT", 9)+padLeft("KV f16", 11)+padLeft("TOTAL f16", 12)+
		padLeft("q8_0", 10)+padLeft("q4_0", 10)) + "\n")

	steps := fit.ContextSteps(ar.TrainCtx)
	cur := 0
	for i, s := range steps {
		if s <= sel {
			cur = i
		}
	}
	start, end := window(len(steps), cur, max(3, h-12))
	for i := start; i < end; i++ {
		c := steps[i]
		marker, ctxText := "  ", padLeft(fmtCtx(c), 9)
		if c == sel {
			marker, ctxText = sTitle.Render("▌ "), sSelected.Render(ctxText)
		}
		line := marker + ctxText + padLeft(fmtBytes(ar.KVBytes(c, fit.KVF16)), 11)
		for i, kv := range fit.KVTypes {
			t := mi.Estimate(c, kv).Total
			width := 10
			if i == 0 {
				width = 12
			}
			line += padLeft(fitStyle(t, res.Now, res.Freed).Render(fmtBytes(t)), width)
		}
		b.WriteString(line + "\n")
	}
	b.WriteString(sDim.Render(wrap(fmt.Sprintf("green fits now (%s) · yellow after freeing (%s) · red never",
		fmtBytes(res.Now), fmtBytes(res.Freed)), w)) + "\n\n")

	est := mi.Estimate(sel, fit.KVF16)
	verdict := sGood.Render("✔ fits now")
	switch {
	case est.Total > res.Freed:
		verdict = sBad.Render("✘ does not fit")
	case est.Total > res.Now:
		verdict = sWarn.Render("◐ free memory first")
	}
	fmt.Fprintf(&b, "Selected %s → about %s  %s\n", sBold.Render(fmtCtx(sel)), fmtBytes(est.Total), verdict)
	if r := mi.Evaluate(res); r.MaxCtxNow > 0 {
		fmt.Fprintf(&b, "%s\n", sDim.Render(fmt.Sprintf("Largest now: %s (f16 KV), %s with q8_0",
			fmtCtx(r.MaxCtxNow), fmtCtx(fit.MaxContext(ar, mi.Weights, fit.KVQ8, res.Now)))))
	}
	action := "enter run with it"
	if !a.st.IsInstalled(ref) {
		action = "enter install"
	}
	b.WriteString(sDim.Render("↑↓ pick · ←→ ±1k · "+action) + "\n\n")
	note := "Ollama uses one KV cache type for the whole server (OLLAMA_KV_CACHE_TYPE, default f16); q8_0 and q4_0 show what switching would save."
	if a.st.CPUOnly() {
		note += " No GPU: long prompts are slow to process."
	}
	b.WriteString(sDim.Render(wrap(note, w)))
	return b.String()
}
