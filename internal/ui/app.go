package ui

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"

	"charm.land/bubbles/v2/spinner"
	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/catalog"
	"github.com/braankoo/Tokpit/internal/config"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
)

type panelID int

const (
	pMachine panelID = iota
	pRuntimes
	pInstalled
	pCatalog
	pTasks
	panelCount
)

type focusArea int

const (
	focusLeft focusArea = iota
	focusMain
)

// App is the root model.
type App struct {
	env Env
	st  *state.State
	ol  ollamaAPI // nil when Ollama is not running
	sem chan struct{}
	// llamaMu serialises changes to llama.cpp's model list.
	llamaMu sync.Mutex

	width, height int
	panel         panelID // current left panel
	focus         focusArea
	mode          screenMode
	cursor        [panelCount]int
	tabIdx        [panelCount]int
	filter        [panelCount]string
	filtering     bool
	filterInput   textinput.Model
	fitsOnly      bool

	ctxSel map[string]int          // selected context per model
	chats  map[string]*chatSession // per model

	agent   agentState
	compare *comparison
	history *historyView // open when not nil

	catalogBusy bool // the online list is being read

	nextTaskID int
	taskCancel map[int]context.CancelFunc
	taskCh     map[int]chan tea.Msg

	dialog    *dialog
	help      bool
	status    string
	statusErr bool
	spinner   spinner.Model
	quitting  bool
}

// New creates the interface.
func New(env Env, cfg *config.Config) *App {
	ti := textinput.New()
	ti.Prompt = "/"
	ti.Placeholder = "filter"

	a := &App{
		env:         env,
		st:          state.New(cfg, env.Now),
		sem:         make(chan struct{}, 6),
		filterInput: ti,
		ctxSel:      map[string]int{},
		chats:       map[string]*chatSession{},
		taskCancel:  map[int]context.CancelFunc{},
		taskCh:      map[int]chan tea.Msg{},
		spinner:     spinner.New(spinner.WithSpinner(spinner.MiniDot)),
	}
	known := map[string]bool{}
	for _, e := range catalog.Entries() {
		known[e.Ref] = true
	}
	for _, e := range env.SavedCatalog() {
		if !known[e.Ref] {
			known[e.Ref] = true
			a.st.Catalog = append(a.st.Catalog, state.CatalogRow{Ref: e.Ref, Tags: e.Tags, New: e.New, Online: true})
		}
	}
	for _, e := range catalog.Entries() {
		a.st.Catalog = append(a.st.Catalog, state.CatalogRow{Ref: e.Ref, Tags: e.Tags})
	}
	return a
}

// Init starts the scans and metadata fetches.
func (a *App) Init() tea.Cmd {
	cmds := []tea.Cmd{a.collectSys(), a.detect(), a.tick(), a.spinner.Tick}
	for _, r := range a.st.Catalog {
		cmds = append(cmds, a.fetch(r.Ref))
	}
	if a.env.Demo {
		cmds = append(cmds, a.demoStart())
	}
	return tea.Batch(cmds...)
}

func (a *App) rescan() tea.Cmd {
	a.setStatus("Rescanning…", false)
	a.st.ReportReady = false
	return tea.Batch(a.collectSys(), a.detect())
}

func (a *App) setStatus(text string, isErr bool) { a.status, a.statusErr = text, isErr }

// Update handles messages.
func (a *App) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		a.width, a.height = msg.Width, msg.Height
		return a, nil

	case spinner.TickMsg:
		var cmd tea.Cmd
		a.spinner, cmd = a.spinner.Update(msg)
		return a, cmd

	case sysInfoMsg:
		a.st.Sys, a.st.SysReady = msg.info, true
		return a, nil

	case reportMsg:
		a.agent.pi = msg.pi
		return a, a.applyReport(msg.report)

	case tickMsg:
		return a, tea.Batch(a.readMem(), a.tick())

	case memMsg:
		if msg.memErr == nil && msg.mem.Total > 0 {
			a.st.Sys.Memory = msg.mem
		}
		if a.ol != nil {
			a.st.OllamaDown = msg.running.olErr != nil
		}
		a.applyRunning(msg.running)
		return a, nil

	case localMsg:
		if msg.err != nil {
			a.setStatus("Ollama: "+msg.err.Error(), true)
			return a, nil
		}
		ref := a.installedAt()
		a.st.Installed = slices.DeleteFunc(msg.models, func(m ollama.Model) bool { return m.Name == agentAlias })
		msg.models = a.st.Installed
		a.setRunning(msg.running)
		a.reselectInstalled(ref)
		var cmds []tea.Cmd
		for _, m := range msg.models {
			if mi, ok := a.st.Info[m.Name]; !ok || !mi.Local {
				cmds = append(cmds, a.loadLocalInfo(m))
			}
		}
		return a, tea.Batch(cmds...)

	case infoMsg:
		// Metadata from the installed copy wins over the registry's.
		if old, ok := a.st.Info[msg.ref]; ok && old.Local && !msg.info.Local {
			return a, nil
		}
		a.st.Info[msg.ref] = msg.info
		a.dropUnusable(msg.info)
		return a, nil

	case statusMsg:
		a.setStatus(msg.text, msg.err)
		if msg.err {
			return a, a.refresh() // a failed move may have unloaded the model
		}
		return a, nil

	case catalogMsg:
		return a, a.updateCatalog(msg)

	case demoKickoffMsg:
		return a, a.demoKickoff()

	case runtimeAssetMsg:
		a.showRuntimePlan(msg.plan, msg.asset, msg.err)
		return a, nil

	case runtimeTermDoneMsg:
		return a, a.runtimeTermDone(msg)

	case runtimeStartedMsg:
		return a, a.runtimeStarted(msg)

	case rescanSoonMsg:
		status, isErr := a.status, a.statusErr
		cmd := a.rescan()
		a.setStatus(status, isErr) // keep the start/stop message
		return a, cmd

	case actionDoneMsg:
		a.setStatus(msg.status, false)
		return a, a.refresh()

	case agentEventMsg, agentEndedMsg:
		return a, a.updateAgentSession(msg)

	case agentReadyMsg, agentDoneMsg, agentCleanMsg:
		return a, a.updateAgent(msg)

	case proceedMsg:
		return a, tea.Batch(msg.run(), a.refresh())

	case taskProgressMsg, taskDoneMsg:
		return a, a.updateTask(msg)

	case comparePhaseMsg, compareChunkMsg, compareDoneMsg:
		return a, a.updateCompare(msg)

	case chatChunkMsg, chatDoneMsg:
		return a, a.updateChat(msg)

	case tea.KeyPressMsg:
		return a, a.handleKey(msg)

	case tea.MouseClickMsg:
		return a, a.handleClick(msg.Mouse())

	case tea.MouseWheelMsg:
		return a, a.handleWheel(msg.Mouse())
	}

	// Cursor blink and the like go to the focused input.
	if a.history != nil {
		var cmd tea.Cmd
		a.history.input, cmd = a.history.input.Update(msg)
		return a, cmd
	}
	if a.filtering {
		var cmd tea.Cmd
		a.filterInput, cmd = a.filterInput.Update(msg)
		return a, cmd
	}
	if c := a.compare; c != nil && c.editing {
		var cmd tea.Cmd
		c.input, cmd = c.input.Update(msg)
		return a, cmd
	}
	if s := a.activeChat(); s != nil {
		var cmd tea.Cmd
		s.ta, cmd = s.ta.Update(msg)
		return a, cmd
	}
	if s := a.activeAgent(); s != nil && len(s.asks) == 0 {
		var cmd tea.Cmd
		s.ta, cmd = s.ta.Update(msg)
		return a, cmd
	}
	return a, nil
}

func (a *App) applyReport(r backend.Report) tea.Cmd {
	a.st.Report, a.st.ReportReady = r, true
	a.st.OllamaURL, a.st.OllamaDown = "", false
	a.ol = nil
	if b, ok := r.Find("ollama"); ok && b.State == backend.Running {
		a.st.OllamaURL = b.Endpoint
		a.ol = a.env.Ollama(b.Endpoint)
		a.clampCursors()
		return a.loadLocal()
	}
	a.st.Installed, a.st.Running = nil, nil
	a.clampCursors()
	return nil
}

func (a *App) handleKey(msg tea.KeyPressMsg) tea.Cmd {
	key := msg.String()
	if key == "ctrl+c" {
		if s := a.activeChat(); s != nil && s.streaming {
			a.stopChat(s)
			return a.chatEnded(s)
		}
		if s := a.activeAgent(); s != nil && s.working {
			return s.abort()
		}
		return a.quit()
	}
	switch {
	case a.help:
		if key == "esc" || key == "?" || key == "q" || key == "enter" {
			a.help = false
		}
		return nil
	case a.dialog != nil:
		return a.dialogKey(key)
	case a.history != nil:
		return a.historyKey(msg)
	case a.filtering:
		return a.filterKey(msg)
	case a.compare != nil && a.compare.editing:
		return a.comparePromptKey(msg)
	case a.agent.editing:
		return a.agentDirKey(msg)
	case a.focus == focusMain && a.currentTab() == "Chat":
		return a.chatKey(msg)
	case a.activeAgent() != nil:
		return a.agentKey(msg)
	}
	return a.dispatch(msg)
}

// ─── Focus, panels, tabs ───────────────────────────────────────────────────

func (a *App) focusPanel(p panelID) {
	a.panel, a.focus = p, focusLeft
}

func (a *App) cyclePanel(d int) {
	i := 0
	for j, p := range panelOrder {
		if p == a.panel {
			i = j
		}
	}
	n := len(panelOrder)
	a.focusPanel(panelOrder[((i+d)%n+n)%n])
}

func (a *App) focusMain() tea.Cmd {
	a.focus = focusMain
	return a.onTabShown()
}

func (a *App) tabsFor(p panelID) []string {
	switch p {
	case pRuntimes:
		return []string{"Status"}
	case pInstalled:
		tabs := []string{"Overview", "Context", "Compare", "Chat"}
		if a.canAgent(a.installedAt()) {
			tabs = append(tabs, "Agent")
		}
		return tabs
	case pCatalog:
		return []string{"Overview", "Context"}
	case pTasks:
		return []string{"Progress"}
	}
	return []string{"Overview"}
}

func (a *App) currentTab() string {
	return a.tabsFor(a.panel)[a.currentTabIdx()]
}

// currentTabIdx falls back to the first tab when the selected item lacks
// the open one, such as Agent.
func (a *App) currentTabIdx() int {
	if i := a.tabIdx[a.panel]; i < len(a.tabsFor(a.panel)) {
		return i
	}
	return 0
}

func (a *App) cycleTab(d int) tea.Cmd {
	n := len(a.tabsFor(a.panel))
	a.tabIdx[a.panel] = ((a.currentTabIdx()+d)%n + n) % n
	return a.onTabShown()
}

// openTab shows a tab of the current panel and focuses the main panel.
func (a *App) openTab(name string) tea.Cmd {
	for i, t := range a.tabsFor(a.panel) {
		if t == name {
			a.tabIdx[a.panel] = i
		}
	}
	a.focus = focusMain
	return a.onTabShown()
}

// onTabShown prepares a tab that needs state, such as a chat session.
func (a *App) onTabShown() tea.Cmd {
	if a.currentTab() == "Chat" && a.focus == focusMain {
		if s := a.chatFor(a.selectedRef()); s != nil {
			return s.ta.Focus()
		}
	}
	if s := a.activeAgent(); s != nil {
		return s.ta.Focus()
	}
	return nil
}

func (a *App) panelTitle(p panelID) string {
	return [...]string{"Machine", "Runtimes", "Models", "Catalog", "Tasks"}[p]
}

// ─── Lists ─────────────────────────────────────────────────────────────────

func (a *App) runtimeItems() []backend.Backend {
	if !a.st.ReportReady {
		return nil
	}
	return a.st.Report.Visible()
}

func matchFilter(s, f string) bool {
	return f == "" || strings.Contains(strings.ToLower(s), strings.ToLower(f))
}

var runnerOrder = []string{state.Ollama, state.LlamaCpp}

// installedItems lists installed models, running ones first.
func (a *App) installedItems() []string {
	items, _ := a.installedSplit()
	return items
}

// installedSplit returns installed models, those in Ollama first, then
// those in llama.cpp, then the rest, and how many each runner holds.
func (a *App) installedSplit() ([]string, map[string]int) {
	running := map[string][]string{}
	var avail []string
	for _, m := range a.st.Installed {
		if !matchFilter(m.Name, a.filter[pInstalled]) {
			continue
		}
		if l, ok := a.st.Loaded(m.Name); ok {
			running[l.Runner] = append(running[l.Runner], m.Name)
		} else {
			avail = append(avail, m.Name)
		}
	}
	var items []string
	counts := map[string]int{}
	for _, id := range runnerOrder {
		items = append(items, running[id]...)
		counts[id] = len(running[id])
	}
	return append(items, avail...), counts
}

// installedAt is the model under the Installed cursor, focused or not.
func (a *App) installedAt() string {
	if items := a.installedItems(); a.cursor[pInstalled] < len(items) {
		return items[a.cursor[pInstalled]]
	}
	return ""
}

// reselectInstalled moves the cursor back onto ref after the list
// reordered (a model started or stopped running).
func (a *App) reselectInstalled(ref string) {
	for i, name := range a.installedItems() {
		if name == ref {
			a.cursor[pInstalled] = i
		}
	}
	a.clampCursors()
}

// listRow is one line of a list panel: an item, or a section header.
type listRow struct {
	item   int // index into the panel's items; -1 for a header
	header string
}

// listRows lays out a panel's items; Installed gets Running and
// Available sections.
func (a *App) listRows(id panelID) []listRow {
	n := a.itemCount(id)
	rows := make([]listRow, 0, n+2)
	if id != pInstalled || n == 0 {
		for i := range n {
			rows = append(rows, listRow{item: i})
		}
		return rows
	}
	_, counts := a.installedSplit()
	i := 0
	section := func(header string, count int) {
		if count == 0 {
			return
		}
		rows = append(rows, listRow{item: -1, header: fmt.Sprintf("%s (%d)", header, count)})
		for range count {
			rows = append(rows, listRow{item: i})
			i++
		}
	}
	for _, id := range runnerOrder {
		section("Running in "+state.RunnerName(id), counts[id])
	}
	section("Available", n-i)
	return rows
}

func (a *App) catalogItems() []state.CatalogRow {
	r := a.st.Resources()
	var out []state.CatalogRow
	for _, row := range a.st.Catalog {
		if !matchFilter(row.Ref+" "+strings.Join(row.Tags, " "), a.filter[pCatalog]) {
			continue
		}
		if a.fitsOnly && a.st.Info[row.Ref].Evaluate(r).Verdict != fit.Fits {
			continue
		}
		out = append(out, row)
	}
	return out
}

func (a *App) itemCount(p panelID) int {
	switch p {
	case pRuntimes:
		return len(a.runtimeItems())
	case pInstalled:
		return len(a.installedItems())
	case pCatalog:
		return len(a.catalogItems())
	case pTasks:
		return len(a.st.Tasks)
	}
	return 1
}

func (a *App) clampCursors() {
	for p := range panelCount {
		a.cursor[p] = max(0, min(a.cursor[p], a.itemCount(p)-1))
	}
}

func (a *App) moveCursor(key string) {
	p := a.panel
	n := a.itemCount(p)
	page := max(1, a.computeLayout().panels[p].h-3)
	c := &a.cursor[p]
	switch key {
	case "up", "k":
		*c--
	case "down", "j":
		*c++
	case "pgup":
		*c -= page
	case "pgdown":
		*c += page
	case "home", "g":
		*c = 0
	case "end", "G":
		*c = n - 1
	}
	*c = max(0, min(*c, n-1))
}

// selectedRef is the model selected in Installed or Catalog.
func (a *App) selectedRef() string {
	switch a.panel {
	case pInstalled:
		if items := a.installedItems(); a.cursor[pInstalled] < len(items) {
			return items[a.cursor[pInstalled]]
		}
	case pCatalog:
		if items := a.catalogItems(); a.cursor[pCatalog] < len(items) {
			return items[a.cursor[pCatalog]].Ref
		}
	case pTasks:
		if t := a.selectedTask(); t != nil {
			return t.Ref
		}
	}
	return ""
}

func (a *App) selectedBackend() (backend.Backend, bool) {
	items := a.runtimeItems()
	if a.cursor[pRuntimes] < len(items) {
		return items[a.cursor[pRuntimes]], true
	}
	return backend.Backend{}, false
}

func (a *App) selectedTask() *state.Task {
	if a.cursor[pTasks] < len(a.st.Tasks) {
		return a.st.Tasks[a.cursor[pTasks]]
	}
	return nil
}

// ─── Filter ────────────────────────────────────────────────────────────────

func (a *App) startFilter() tea.Cmd {
	if a.panel != pInstalled && a.panel != pCatalog {
		return nil
	}
	a.filtering = true
	a.filterInput.SetValue(a.filter[a.panel])
	a.filterInput.CursorEnd()
	return a.filterInput.Focus()
}

func (a *App) filterKey(msg tea.KeyPressMsg) tea.Cmd {
	switch msg.String() {
	case "esc":
		a.filtering = false
		a.filter[a.panel] = ""
		a.filterInput.Blur()
		a.clampCursors()
		return nil
	case "enter":
		a.filtering = false
		a.filterInput.Blur()
		if a.panel == pCatalog && len(a.catalogItems()) == 0 {
			return a.lookUp(a.filter[pCatalog])
		}
		return nil
	}
	var cmd tea.Cmd
	a.filterInput, cmd = a.filterInput.Update(msg)
	a.filter[a.panel] = a.filterInput.Value()
	a.cursor[a.panel] = 0
	return cmd
}

// ─── View ──────────────────────────────────────────────────────────────────

// View renders the screen.
func (a *App) View() tea.View {
	if a.quitting || a.width == 0 || a.height == 0 {
		return tea.NewView("")
	}
	lines := a.render()
	v := tea.NewView(strings.Join(lines, "\n"))
	v.AltScreen = true
	v.MouseMode = tea.MouseModeCellMotion
	v.WindowTitle = "tokpit"
	return v
}

// render draws the whole screen as lines; tests compare its output.
func (a *App) render() []string {
	l := a.computeLayout()
	H := l.left.h

	var left []string
	if l.left.w > 0 {
		for _, id := range panelOrder {
			r := l.panels[id]
			if r.h == 0 {
				continue
			}
			left = append(left, a.renderPanel(id, r.w, r.h)...)
		}
	}
	var main []string
	if l.main.w > 0 {
		main = a.renderMain(l.main.w, H)
	}

	screen := make([]string, H)
	for i := range screen {
		var s string
		if i < len(left) {
			s = left[i]
		}
		if i < len(main) {
			s += main[i]
		}
		screen[i] = s
	}
	screen = append(screen, a.renderStatusBar())

	switch {
	case a.help:
		screen = overlayCenter(screen, a.helpView(a.width-2, a.height-1), a.width)
	case a.history != nil && a.dialog == nil:
		screen = overlayCenter(screen, a.historyView(a.width-2, a.height-1), a.width)
	case a.dialog != nil:
		screen = overlayCenter(screen, a.dialog.view(a.width-2), a.width)
	}
	return screen
}

func (a *App) renderStatusBar() string {
	left := a.statusKeys()
	if a.status != "" {
		st := sGood
		if a.statusErr {
			st = sBad
		}
		left = st.Render(a.status) + "  " + left
	}

	var right []string
	if a.env.Demo {
		right = append(right, sWarn.Render("DEMO"))
	}
	if a.st.SysReady {
		right = append(right, "budget "+sBold.Render(fmtBytes(a.st.Budget().Now)))
	}
	switch {
	case !a.st.ReportReady:
		right = append(right, a.spinner.View()+" scanning")
	case a.st.OllamaUp():
		right = append(right, sGood.Render("● Ollama"))
	case a.ol != nil:
		right = append(right, sBad.Render("● Ollama stopped"))
	default:
		right = append(right, sDim.Render("○ Ollama"))
	}
	r := strings.Join(right, sDim.Render(" · ")) + " "
	room := a.width - ansi.StringWidth(r) - 1
	left = truncate(" "+left, room)
	return pad(left, room+1) + r
}
