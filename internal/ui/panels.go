package ui

import (
	"fmt"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/state"
)

// window returns the slice bounds that keep cursor visible in h lines.
func window(n, cursor, h int) (int, int) {
	if h <= 0 {
		return 0, 0
	}
	if n <= h {
		return 0, n
	}
	start := min(max(0, cursor-h/2), n-h)
	return start, start + h
}

// listHeight is the number of item lines a panel of box height h shows;
// one line goes to the filter input while filtering.
func (a *App) listHeight(id panelID, h int) int {
	n := h - 2
	if a.filtering && a.panel == id {
		n--
	}
	return max(0, n)
}

func (a *App) renderPanel(id panelID, w, h int) []string {
	focused := a.panel == id && a.focus == focusLeft
	current := a.panel == id
	num := 0
	for i, p := range panelOrder {
		if p == id {
			num = i + 1
		}
	}
	title := fmt.Sprintf("%d %s", num, a.panelTitle(id))
	if current {
		title = sBold.Render(title)
	}
	if a.filter[id] != "" && !(a.filtering && current) {
		title += sWarn.Render(" /" + a.filter[id])
	}
	inner := w - 4

	var lines []string
	footer := ""
	switch id {
	case pMachine:
		lines = a.machineLines(inner)
	case pRuntimes:
		lines, footer = a.listLines(id, inner, h, a.runtimeLine)
	case pInstalled:
		lines, footer = a.listLines(id, inner, h, a.installedLine)
		if len(a.st.Installed) == 0 {
			lines = []string{a.emptyInstalled()}
		}
	case pCatalog:
		lines, footer = a.listLines(id, inner, h, a.catalogLine)
	case pTasks:
		lines, footer = a.listLines(id, inner, h, a.taskLine)
		if len(a.st.Tasks) == 0 {
			lines = []string{sDim.Render("no downloads")}
		}
	}
	if a.filtering && current {
		a.filterInput.SetWidth(max(4, inner-2))
		lines = append(lines[:min(len(lines), a.listHeight(id, h))], a.filterInput.View())
	}
	if h == 1 && id != pMachine {
		title += sDim.Render(fmt.Sprintf(" (%d)", a.itemCount(id)))
	}
	return renderBox(title, lines, w, h, focused, footer)
}

// listLines renders the visible window of a list panel. line renders item i.
func (a *App) listLines(id panelID, inner, h int, line func(i, w int, selected bool) string) ([]string, string) {
	n := a.itemCount(id)
	cur := a.cursor[id]
	rows := a.listRows(id)
	start, end := window(len(rows), rowOf(rows, cur), a.listHeight(id, h))
	lines := make([]string, 0, end-start)
	for _, row := range rows[start:end] {
		if row.item < 0 {
			lines = append(lines, sHeading.Render(row.header))
			continue
		}
		i := row.item
		selected := i == cur && a.panel == id
		l := line(i, inner-2, selected)
		marker := "  "
		if selected {
			marker = sTitle.Render("▌ ")
			if a.focus != focusLeft {
				marker = sDim.Render("▌ ")
			}
		}
		lines = append(lines, marker+l)
	}
	footer := ""
	if n > 0 {
		footer = sDim.Render(fmt.Sprintf("%d of %d", min(cur+1, n), n))
	}
	return lines, footer
}

// rowOf is the row showing item i.
func rowOf(rows []listRow, i int) int {
	for r, row := range rows {
		if row.item == i {
			return r
		}
	}
	return 0
}

// ─── 1 Machine ─────────────────────────────────────────────────────────────

func (a *App) machineLines(w int) []string {
	if !a.st.SysReady {
		return []string{a.spinner.View() + " reading hardware…"}
	}
	s := a.st.Sys
	m := s.Memory
	b := a.st.Budget()
	var lines []string

	if m.Total > 0 {
		t := float64(m.Total)
		loaded := a.st.LoadedBytes()
		used := sub(sub(m.Total, m.Available), loaded)
		barW := max(6, w-17)
		lines = append(lines, "RAM "+bar(barW, []float64{float64(used) / t, float64(loaded) / t},
			[]lipgloss.Style{sBad, sWarn})+" "+padLeft(fmtSize(m.Total), 5)+sDim.Render(" total"))
	}
	budget := sBold.Render(fmtBytes(b.Now))
	if b.Now < 2*gib {
		budget = sBad.Bold(true).Render(fmtBytes(b.Now))
	}
	lines = append(lines, "For models "+budget+sDim.Render(" now · "+fmtBytes(b.Freed)+" freed"))

	gpu := "no GPU → CPU only"
	for _, g := range s.GPUs {
		switch {
		case g.Unified:
			gpu = "Apple GPU · " + fmtSize(g.Limit) + " usable"
		case g.Discrete():
			gpu = g.Vendor + " " + fmtSize(sub(g.VRAMTotal, g.VRAMUsed)) + " VRAM free"
		case g.Integrated:
			gpu = "iGPU → CPU only"
		}
	}
	lines = append(lines, sDim.Render(fmt.Sprintf("%d cores · %s", s.CPU.Cores, gpu)))
	return lines
}

// ─── 2 Runtimes ────────────────────────────────────────────────────────────

func (a *App) runtimeLine(i, w int, selected bool) string {
	if !a.st.ReportReady {
		return a.spinner.View() + " scanning…"
	}
	b := a.runtimeItems()[i]
	mark, st := "○", sDim
	switch b.State {
	case backend.Running:
		mark, st = "●", sGood
	case backend.Installed:
		mark, st = "◐", sWarn
	}
	right := ""
	switch {
	case b.State == backend.Running && b.Version != "":
		right = fmtVersion(b.Version, false)
	case b.State == backend.Running:
		right = "running"
	case b.State == backend.Installed:
		right = "stopped"
	default:
		right = "not installed"
	}
	if len(b.Warnings) > 0 {
		right = sWarn.Render("! ") + right
	}
	name := b.Name
	if selected {
		name = sSelected.Render(name)
	}
	return twoCols(st.Render(mark)+" "+name, sDim.Render(right), w)
}

// twoCols places right at the right edge of a w-wide line.
func twoCols(left, right string, w int) string {
	rw := ansi.StringWidth(right)
	return fitWidth(left, max(0, w-rw-1)) + " " + right
}

// ─── 3 Installed ───────────────────────────────────────────────────────────

func (a *App) emptyInstalled() string {
	switch {
	case !a.st.ReportReady:
		return a.spinner.View() + " looking for Ollama…"
	case a.ol == nil:
		return sDim.Render("Ollama not running · see 2")
	}
	return sDim.Render("none yet · install from 4")
}

func (a *App) installedLine(i, w int, selected bool) string {
	name := a.installedItems()[i]
	m, _ := a.st.InstalledModel(name)
	if r, ok := a.st.Loaded(name); ok {
		// Running: memory held, context it runs with, time until unload.
		if selected {
			name = sSelected.Render(name)
		}
		size := fmtSize(r.Size)
		if r.Estimated {
			size = "~" + size
		}
		right := padLeft(size, 5) + " " + padLeft(sDim.Render(fmtCtx(r.ContextLength)), 4) +
			" " + padLeft(sDim.Render(a.unloadsIn(r.ExpiresAt)), 3)
		return twoCols(sGood.Render("●")+" "+name, right, w)
	}
	mark := " "
	mi := a.st.Info[name]
	verdict, ctx := sDim.Render(a.spinner.View()), ""
	if mi != nil && !mi.Loading {
		r := mi.Evaluate(a.st.ResourcesFor(name))
		verdict, ctx = verdictMark(r.Verdict), fmtCtx(r.MaxCtxNow)
	}
	if selected {
		name = sSelected.Render(name)
	}
	// Same columns as a running row: size, context, 3-cell status.
	right := padLeft(fmtSize(m.Size), 5) + " " + padLeft(sDim.Render(ctx), 4) + " " + padLeft(verdict, 3)
	return twoCols(mark+" "+name, right, w)
}

// unloadsIn is a 3-cell countdown until Ollama unloads a model.
func (a *App) unloadsIn(t time.Time) string {
	d := t.Sub(a.st.Now())
	switch {
	case t.IsZero():
		return ""
	case d > 24*time.Hour:
		return "∞"
	case d >= time.Hour:
		return fmt.Sprintf("%dh", int(d.Hours()))
	case d >= time.Minute:
		return fmt.Sprintf("%dm", int(d.Minutes()))
	case d > 0:
		return "<1m"
	}
	return ""
}

// ─── 4 Catalog ─────────────────────────────────────────────────────────────

func (a *App) catalogLine(i, w int, selected bool) string {
	row := a.catalogItems()[i]
	name := row.Ref
	if a.st.IsInstalled(row.Ref) {
		name += sGood.Render(" ●")
	}
	if row.New {
		name += sWarn.Render(" new")
	}
	if selected {
		name = sSelected.Render(name)
	}
	mi := a.st.Info[row.Ref]
	switch {
	case mi == nil || mi.Loading:
		return twoCols(sDim.Render(a.spinner.View())+" "+name, "", w)
	case !mi.HasArch && mi.Weights == 0:
		return twoCols(sBad.Render("!")+" "+name, sBad.Render("error"), w)
	}
	r := mi.Evaluate(a.st.ResourcesFor(row.Ref))
	ctx := fmtCtx(r.MaxCtxNow)
	if r.Verdict == fit.FitsIfFreed {
		ctx = sWarn.Render(fmtCtx(r.MaxCtxFreed))
	}
	right := padLeft(fmtSize(mi.Weights), 5) + " " + padLeft(sDim.Render(ctx), 4)
	return twoCols(verdictMark(r.Verdict)+" "+name, right, w)
}

// ─── 5 Tasks ───────────────────────────────────────────────────────────────

func (a *App) taskLine(i, w int, selected bool) string {
	t := a.st.Tasks[i]
	name := t.Ref
	if selected {
		name = sSelected.Render(name)
	}
	var mark, right string
	switch t.State {
	case state.TaskRunning:
		mark = sTitle.Render("↓")
		right = fmt.Sprintf("%3.0f%%", t.Fraction()*100)
		if t.Speed > 0 {
			right += sDim.Render(" " + fmtSize(uint64(t.Speed)) + "/s")
		}
	case state.TaskDone:
		mark, right = sGood.Render("✔"), sDim.Render("installed")
	case state.TaskCancelled:
		mark, right = sDim.Render("–"), sDim.Render("cancelled")
	default:
		mark, right = sBad.Render("✘"), sBad.Render("failed")
	}
	return twoCols(mark+" "+name, right, w)
}

// ─── Mouse ─────────────────────────────────────────────────────────────────

func (a *App) handleClick(m tea.Mouse) tea.Cmd {
	if a.help || a.dialog != nil || a.history != nil {
		return nil
	}
	l := a.computeLayout()
	if l.main.w > 0 && l.main.contains(m.X, m.Y) {
		if m.Y == l.main.y {
			if i := tabAt(a.tabsFor(a.panel), m.X-l.main.x, l.main.w); i >= 0 {
				a.tabIdx[a.panel] = i
			}
		}
		return a.focusMain()
	}
	for _, id := range panelOrder {
		r := l.panels[id]
		if r.h == 0 || !r.contains(m.X, m.Y) {
			continue
		}
		a.focusPanel(id)
		if row := m.Y - r.y - 1; row >= 0 && id != pMachine {
			rows := a.listRows(id)
			start, end := window(len(rows), rowOf(rows, a.cursor[id]), a.listHeight(id, r.h))
			if k := start + row; k < end && rows[k].item >= 0 {
				a.cursor[id] = rows[k].item
			}
		}
		return nil
	}
	return nil
}

func (a *App) handleWheel(m tea.Mouse) tea.Cmd {
	l := a.computeLayout()
	up := m.Button == tea.MouseWheelUp
	if l.main.w > 0 && l.main.contains(m.X, m.Y) {
		if c := a.compare; c != nil && a.panel == pInstalled && a.currentTab() == "Compare" && !c.choosing() {
			if up {
				c.vp.ScrollUp(3)
			} else {
				c.vp.ScrollDown(3)
			}
			return nil
		}
		if a.agentVisible() {
			if up {
				a.agent.sess.vp.ScrollUp(3)
			} else {
				a.agent.sess.vp.ScrollDown(3)
			}
			return nil
		}
		if s := a.visibleChat(); s != nil {
			if up {
				s.vp.ScrollUp(3)
			} else {
				s.vp.ScrollDown(3)
			}
		}
		return nil
	}
	for _, id := range panelOrder {
		if r := l.panels[id]; r.h > 0 && r.contains(m.X, m.Y) {
			a.panel = id
			if up {
				a.moveCursor("up")
			} else {
				a.moveCursor("down")
			}
		}
	}
	return nil
}

func sub(a, b uint64) uint64 {
	if b >= a {
		return 0
	}
	return a - b
}

func ansiStrip(s string) string { return ansi.Strip(s) }
