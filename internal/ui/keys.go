package ui

import (
	"strings"

	tea "charm.land/bubbletea/v2"
)

// binding is one key action. The status bar, the ? help and dispatch all
// read the same bindings, so they cannot disagree.
type binding struct {
	keys  []string
	label string // short, for the status bar
	disp  string // how the keys are shown; default: all keys joined
	help  string // longer, for ? (defaults to label)
	// hidden bindings are listed in ? but not in the status bar.
	hidden bool
	// nav bindings act on the list and are ignored while the main panel
	// has focus.
	nav  bool
	when func(a *App) bool // nil: always available
	run  func(a *App, msg tea.KeyPressMsg) tea.Cmd
}

func (b binding) matches(key string) bool {
	for _, k := range b.keys {
		if k == key {
			return true
		}
	}
	return false
}

func (b binding) enabled(a *App) bool { return b.when == nil || b.when(a) }

var keyNames = map[string]string{
	"up": "↑", "down": "↓", "left": "←", "right": "→", "enter": "enter",
	"space": "space", "esc": "esc", "pgup": "pgup", "pgdown": "pgdn",
}

func (b binding) keyText() string {
	if b.disp != "" {
		return b.disp
	}
	parts := make([]string, 0, len(b.keys))
	for _, k := range b.keys {
		if n, ok := keyNames[k]; ok {
			k = n
		}
		parts = append(parts, k)
	}
	return strings.Join(parts, "/")
}

func (b binding) helpText() string {
	if b.help != "" {
		return b.help
	}
	return b.label
}

// do wraps an action that needs no key details.
func do(f func(a *App) tea.Cmd) func(*App, tea.KeyPressMsg) tea.Cmd {
	return func(a *App, _ tea.KeyPressMsg) tea.Cmd { return f(a) }
}

// ─── Global ────────────────────────────────────────────────────────────────

var globalKeys = []binding{
	{keys: []string{"?"}, label: "keys", help: "show all keys for this place",
		run: do(func(a *App) tea.Cmd { a.help = true; return nil })},
	{keys: []string{"1", "2", "3", "4", "5"}, disp: "1–5", label: "panel", help: "jump to panel 1–5", hidden: true,
		run: func(a *App, msg tea.KeyPressMsg) tea.Cmd {
			i := int(msg.String()[0] - '1')
			a.focusPanel(panelOrder[i])
			return nil
		}},
	{keys: []string{"tab"}, label: "next panel", hidden: true,
		run: do(func(a *App) tea.Cmd { a.cyclePanel(1); return nil })},
	{keys: []string{"shift+tab"}, label: "previous panel", hidden: true,
		run: do(func(a *App) tea.Cmd { a.cyclePanel(-1); return nil })},
	{keys: []string{"[", "]"}, label: "tabs", help: "previous / next tab of the main panel", hidden: true,
		run: func(a *App, msg tea.KeyPressMsg) tea.Cmd {
			if msg.String() == "[" {
				return a.cycleTab(-1)
			}
			return a.cycleTab(1)
		}},
	{keys: []string{"+", "_"}, label: "screen mode", help: "screen mode: normal → half → full", hidden: true,
		run: func(a *App, msg tea.KeyPressMsg) tea.Cmd {
			d := 1
			if msg.String() == "_" {
				d = 2
			}
			a.mode = (a.mode + screenMode(d)) % 3
			a.setStatus("Screen mode: "+a.mode.String(), false)
			return nil
		}},
	{keys: []string{"H"}, label: "history", help: "saved chats and agent work: search, continue, export", hidden: true,
		run: do(func(a *App) tea.Cmd { return a.openHistory() })},
	{keys: []string{"R"}, label: "rescan", help: "rescan hardware and runtimes", hidden: true,
		run: do(func(a *App) tea.Cmd { return a.rescan() })},
	{keys: []string{"q"}, label: "quit",
		run: do(func(a *App) tea.Cmd { return a.quit() })},
}

// ─── Left panels ───────────────────────────────────────────────────────────

var listNav = binding{
	keys:  []string{"up", "down", "k", "j", "pgup", "pgdown", "home", "end", "g", "G"},
	disp:  "↑↓ jk pgup/dn g G",
	label: "move", help: "move in the list", hidden: true, nav: true,
	run: func(a *App, msg tea.KeyPressMsg) tea.Cmd { a.moveCursor(msg.String()); return nil },
}

var sidePanelNav = binding{
	keys: []string{"left", "right", "h", "l"}, disp: "←→ hl", label: "panels", help: "previous / next panel", hidden: true, nav: true,
	run: func(a *App, msg tea.KeyPressMsg) tea.Cmd {
		if k := msg.String(); k == "left" || k == "h" {
			a.cyclePanel(-1)
		} else {
			a.cyclePanel(1)
		}
		return nil
	},
}

var enterMain = binding{keys: []string{"enter"}, label: "open", help: "move focus to the main panel", nav: true,
	run: do(func(a *App) tea.Cmd { return a.focusMain() })}

var filterKey = binding{keys: []string{"/"}, label: "filter", nav: true,
	run: do(func(a *App) tea.Cmd { return a.startFilter() })}

// chatKeyFor opens the chat with the model ref(a) returns.
func chatKeyFor(help string, ref func(a *App) string) binding {
	return binding{keys: []string{"c"}, label: "chat", help: help,
		when: func(a *App) bool { r := ref(a); return r != "" && a.st.IsInstalled(r) && a.ol != nil },
		run:  do(func(a *App) tea.Cmd { return a.openChat(ref(a)) })}
}

var contextKey = binding{keys: []string{"t"}, label: "context", help: "choose the context size and see memory at each",
	when: func(a *App) bool { return a.selectedRef() != "" },
	run:  do(func(a *App) tea.Cmd { return a.openTab("Context") })}

var panelKeys = map[panelID][]binding{
	pMachine: {
		chatKeyFor("chat with the model loaded in memory", (*App).loadedRef),
		enterMain, sidePanelNav,
	},
	pRuntimes: {
		{keys: []string{"i"}, label: "install", help: "install the runtime (shows what it runs first)",
			when: canInstallRuntime, run: do(func(a *App) tea.Cmd { return a.installRuntime() })},
		{keys: []string{"s"}, label: "start/stop", help: "start or stop the runtime",
			when: canToggleRuntime, run: do(func(a *App) tea.Cmd { return a.toggleRuntime() })},
		{keys: []string{"o"}, label: "web chat", help: "open llama.cpp's own chat page in the browser",
			when: canOpenWebUI, run: do(func(a *App) tea.Cmd { return a.openWebUI() })},
		enterMain, listNav, sidePanelNav,
	},
	pInstalled: {
		chatKeyFor("chat with the model (a loaded model keeps its context)", (*App).selectedRef),
		{keys: []string{"space"}, label: "load/unload", help: "load into memory with the chosen context, or unload",
			when: hasInstalledSelection, run: do(func(a *App) tea.Cmd { return a.toggleLoad() })},
		{keys: []string{"r"}, label: "runner", help: "run the model with Ollama or llama.cpp",
			when: hasInstalledSelection, run: do(func(a *App) tea.Cmd { return a.chooseRunner() })},
		{keys: []string{"a"}, label: "agent", help: "coding agent (Pi) with this model, if it can use tools",
			when: func(a *App) bool { return a.panel == pInstalled && a.canAgent(a.selectedRef()) },
			run:  do(func(a *App) tea.Cmd { return a.openTab("Agent") })},
		{keys: []string{"m"}, label: "compare", help: "measure models and runners on the same question",
			when: hasInstalledSelection, run: do(func(a *App) tea.Cmd { return a.openTab("Compare") })},
		contextKey,
		{keys: []string{"d"}, label: "delete", when: hasInstalledSelection,
			run: do(func(a *App) tea.Cmd { return a.confirmDelete() })},
		filterKey, enterMain, listNav, sidePanelNav,
	},
	pCatalog: {
		{keys: []string{"i"}, label: "install", help: "download the model (shows size, disk and fit first)",
			when: hasCatalogSelection, run: do(func(a *App) tea.Cmd { return a.confirmInstall(a.selectedRef()) })},
		chatKeyFor("chat with the model, if installed", (*App).selectedRef),
		contextKey,
		{keys: []string{"r"}, label: "refresh", help: "look for new and popular models on ollama.com (installs nothing)",
			run: do(func(a *App) tea.Cmd { return a.refreshCatalog() })},
		{keys: []string{"f"}, label: "fits only", help: "show only models that fit now", nav: true,
			run: do(func(a *App) tea.Cmd { a.fitsOnly = !a.fitsOnly; a.cursor[pCatalog] = 0; return nil })},
		{keys: []string{"/"}, label: "filter", help: "filter; enter looks up any Ollama model by name", nav: true,
			run: do(func(a *App) tea.Cmd { return a.startFilter() })},
		enterMain, listNav, sidePanelNav,
	},
	pTasks: {
		chatKeyFor("chat with the downloaded model", (*App).selectedRef),
		{keys: []string{"x"}, label: "cancel", help: "cancel the selected download",
			when: func(a *App) bool { t := a.selectedTask(); return t != nil && a.taskCancel[t.ID] != nil },
			run:  do(func(a *App) tea.Cmd { a.cancelTask(a.selectedTask()); return nil })},
		{keys: []string{"D"}, label: "clear done", help: "remove finished tasks", nav: true,
			run: do(func(a *App) tea.Cmd { a.clearFinishedTasks(); return nil })},
		enterMain, listNav, sidePanelNav,
	},
}

// ─── Main panel tabs ───────────────────────────────────────────────────────

var backToPanel = binding{keys: []string{"esc"}, label: "back", help: "focus the left panel",
	run: do(func(a *App) tea.Cmd { a.focus = focusLeft; return nil })}

var tabKeys = map[string][]binding{
	"Context": {
		{keys: []string{"up", "down", "k", "j"}, disp: "↑↓", label: "context", help: "pick a context size",
			run: func(a *App, msg tea.KeyPressMsg) tea.Cmd { a.stepContext(msg.String()); return nil }},
		{keys: []string{"left", "right", "h", "l"}, disp: "←→", label: "±1k", help: "fine-tune by 1024 tokens",
			run: func(a *App, msg tea.KeyPressMsg) tea.Cmd { a.stepContext(msg.String()); return nil }},
		{keys: []string{"enter"}, label: "use", help: "run with this context (installs first if needed)",
			run: do(func(a *App) tea.Cmd { return a.useContext() })},
		backToPanel,
	},
	"Agent": {
		{keys: []string{"enter"}, label: "start", help: "start the coding agent in the folder shown",
			run: do(func(a *App) tea.Cmd { return a.startAgent(false) })},
		{keys: []string{"o"}, label: "whole window", help: "start it in Pi's own interface, which takes the whole window",
			when: func(a *App) bool { return a.agent.sess == nil && a.agent.pi != "" },
			run:  do(func(a *App) tea.Cmd { return a.startAgent(true) })},
		{keys: []string{"f"}, label: "folder", help: "choose the folder the agent works in",
			run: do(func(a *App) tea.Cmd { return a.editAgentDir() })},
		{keys: []string{"i"}, label: "install Pi", when: func(a *App) bool { return a.agent.pi == "" },
			run: do(func(a *App) tea.Cmd { return a.installAgent() })},
		backToPanel,
	},
	"Compare":  compareKeys,
	"Overview": {backToPanel},
	"Status":   {backToPanel},
	"Progress": {backToPanel},
}

// chatHelp documents the chat input, which handles its own keys.
var chatHelp = []binding{
	{keys: []string{"enter"}, label: "send"},
	{keys: []string{"ctrl+r"}, label: "history", help: "saved chats and agent work: search, continue, export"},
	{keys: []string{"ctrl+j"}, label: "newline"},
	{keys: []string{"pgup", "pgdown"}, label: "scroll"},
	{keys: []string{"esc"}, label: "stop / back", help: "stop the reply, or leave the input"},
	{keys: []string{"/clear"}, label: "new chat", hidden: true},
}

// agentHelp documents the agent's input, which handles its own keys.
var agentHelp = []binding{
	{keys: []string{"enter"}, label: "send", help: "send; while the agent works, it reads the message after the current step"},
	{keys: []string{"esc"}, label: "stop / back", help: "stop the agent's work, or leave the input"},
	{keys: []string{"ctrl+x"}, label: "close agent"},
	{keys: []string{"ctrl+r"}, label: "history", help: "saved chats and agent work: search, continue, export"},
	{keys: []string{"ctrl+j"}, label: "newline", hidden: true},
	{keys: []string{"pgup", "pgdown"}, label: "scroll"},
}

var askHelp = []binding{
	{keys: []string{"y"}, label: "yes"},
	{keys: []string{"n"}, label: "no"},
	{keys: []string{"a"}, label: "always", help: "yes, and do not ask again for this kind in this session"},
	{keys: []string{"esc"}, label: "stop"},
}

var filterHelp = []binding{
	{keys: []string{"enter"}, label: "keep", help: "keep the filter (Catalog: look up the name if nothing matches)"},
	{keys: []string{"esc"}, label: "clear"},
}

// contextKeys are the bindings of where the focus is, without globals.
func (a *App) contextKeys() []binding {
	if a.focus == focusMain {
		if a.currentTab() == "Chat" {
			return chatHelp
		}
		if s := a.activeAgent(); s != nil {
			if len(s.asks) > 0 {
				return askHelp
			}
			return agentHelp
		}
		keys := append([]binding(nil), tabKeys[a.currentTab()]...)
		// Item actions of the panel work from the main panel too.
		for _, b := range panelKeys[a.panel] {
			if !b.nav && !b.matches("enter") {
				keys = append(keys, b)
			}
		}
		return keys
	}
	if a.filtering {
		return filterHelp
	}
	return panelKeys[a.panel]
}

// dispatch runs the binding for key, if any.
func (a *App) dispatch(msg tea.KeyPressMsg) tea.Cmd {
	key := msg.String()
	for _, b := range a.contextKeys() {
		if b.run != nil && b.matches(key) && b.enabled(a) {
			return b.run(a, msg)
		}
	}
	for _, b := range globalKeys {
		if b.matches(key) && b.enabled(a) {
			return b.run(a, msg)
		}
	}
	return nil
}

// statusKeys renders the status-bar hints for the current place.
func (a *App) statusKeys() string {
	var parts []string
	for _, b := range a.contextKeys() {
		if !b.hidden && b.enabled(a) {
			parts = append(parts, sBold.Render(b.keyText())+" "+sDim.Render(b.label))
		}
	}
	parts = append(parts, sBold.Render("?")+" "+sDim.Render("keys"))
	return strings.Join(parts, sDim.Render(" · "))
}

// helpView lists every key for the current place and the global ones,
// fitted into maxW×maxH cells.
func (a *App) helpView(maxW, maxH int) string {
	inner := max(20, maxW-6) // border and padding
	var lines []string
	section := func(title string, bs []binding) {
		lines = append(lines, sHeading.Render(title))
		for _, k := range bs {
			line := pad(sBold.Render(k.keyText()), 20) + k.helpText()
			if !k.enabled(a) {
				line = sDim.Render(ansiStrip(line) + " (not here)")
			}
			lines = append(lines, truncate("  "+line, inner))
		}
		lines = append(lines, "")
	}
	where := a.panelTitle(a.panel)
	if a.focus == focusMain {
		where += " › " + a.currentTab()
	}
	section(where, a.contextKeys())
	section("Everywhere", globalKeys)
	lines = append(lines, truncate(sDim.Render("Mouse: click to focus, click a tab to open it, wheel to scroll."), inner))
	if room := maxH - 5; len(lines) > room { // border, padding, close line
		lines = append(lines[:max(1, room-1)], sDim.Render("… enlarge the window to see all"))
	}
	lines = append(lines, sDim.Render("[esc] close"))
	return sBox.Render(strings.Join(lines, "\n"))
}

func hasInstalledSelection(a *App) bool {
	return a.panel == pInstalled && a.selectedRef() != "" && a.ol != nil
}

func hasCatalogSelection(a *App) bool {
	return a.panel == pCatalog && a.selectedRef() != ""
}
