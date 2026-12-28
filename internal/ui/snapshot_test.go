package ui

import (
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/config"
	"github.com/braankoo/Tokpit/internal/install"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/store"
)

// Run with -update to rewrite the golden files after an intended change:
//
//	go test ./internal/ui -run Snapshot -update
var update = flag.Bool("update", false, "rewrite golden files")

var fixedNow = time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)

// demoApp builds the demo synchronously, without timers or goroutines.
func demoApp(t *testing.T, w, h int) *App {
	t.Helper()
	env := DemoEnv("test", func() time.Time { return fixedNow })
	env.Tick = 0
	a := New(env, &config.Config{})
	ctx := context.Background()
	a.Update(tea.WindowSizeMsg{Width: w, Height: h})
	a.Update(sysInfoMsg{env.CollectSys(ctx)})
	run(a, a.applyReport(env.Detect(ctx)))
	for _, row := range a.st.Catalog {
		a.Update(infoMsg{row.Ref, env.FetchRemote(ctx, row.Ref)})
	}
	return a
}

// run executes cmd and feeds its messages back, recursively. Commands that
// would wait (timers, streams) must not be passed here.
func run(a *App, cmd tea.Cmd) {
	if cmd == nil {
		return
	}
	msg := cmd()
	if batch, ok := msg.(tea.BatchMsg); ok {
		for _, c := range batch {
			run(a, c)
		}
		return
	}
	if msg != nil {
		_, next := a.Update(msg)
		run(a, next)
	}
}

func press(a *App, keys ...string) {
	for _, k := range keys {
		a.Update(keyMsg(k))
	}
}

func keyMsg(k string) tea.KeyPressMsg {
	switch k {
	case "enter":
		return tea.KeyPressMsg{Code: tea.KeyEnter}
	case "esc":
		return tea.KeyPressMsg{Code: tea.KeyEscape}
	case "tab":
		return tea.KeyPressMsg{Code: tea.KeyTab}
	}
	return tea.KeyPressMsg{Code: []rune(k)[0], Text: k}
}

func ctrlMsg(k string) tea.KeyPressMsg {
	return tea.KeyPressMsg{Code: []rune(k)[0], Mod: tea.ModCtrl}
}

func screen(a *App) string {
	lines := a.render()
	for i, l := range lines {
		lines[i] = strings.TrimRight(ansi.Strip(l), " ")
	}
	return strings.Join(lines, "\n") + "\n"
}

var sizes = [][2]int{{80, 24}, {120, 40}, {200, 60}}

var scenarios = []struct {
	name  string
	setup func(a *App)
}{
	{"start", func(a *App) {}},
	{"installed", func(a *App) { press(a, "3") }},
	{"context", func(a *App) { press(a, "3", "t") }},
	{"chat", func(a *App) {
		press(a, "3", "c")
		s := a.activeChat()
		for i, q := range []string{"What fits on this machine?", "And with a larger context?", "Thanks, sum it up."} {
			s.msgs = append(s.msgs, ollama.Message{Role: "user", Content: q}, ollama.Message{Role: "assistant", Content: demoReply})
			if s.stats == nil {
				s.stats = map[int]*replyStats{}
			}
			c := ollama.ChatChunk{PromptEvalCount: 40 + i*900, EvalCount: 700, PromptEvalDuration: 4e8, EvalDuration: 20e9}
			s.runner = "ollama"
			s.stats[len(s.msgs)-1] = a.statsOf(s, c)
		}
		s.refresh()
	}},
	{"agent", func(a *App) { press(a, "3", "a") }},
	{"agent-ask", func(a *App) {
		a.agent.pi = "/bin/pi"
		press(a, "3", "a")
		a.agent.ref = "qwen3:8b"
		a.agent.sess = newAgentSession("qwen3:8b", state.Ollama, agent.Session{Dir: "/home/demo/project", Ctx: 32768}, newFakeAgent(), nil)
		a.agent.sess.begin("Make Greet use the name", fixedNow)
		read := agent.Tool{ID: "1", Name: "read", Input: map[string]any{"path": "greet.go"}}
		edit := agent.Tool{ID: "2", Name: "edit", Input: map[string]any{"path": "greet.go"}, Diff: "-5 return \"Hello\"\n+5 return \"Hello, \" + name"}
		feed(a, agent.Event{Kind: agent.Thinking, Delta: "I should read it first."}, agent.Event{Kind: agent.ToolStart, Tool: read},
			agent.Event{Kind: agent.MessageEnd, Usage: agent.Usage{Input: 1240, Output: 60}}, agent.Event{Kind: agent.ToolEnd, Tool: read},
			agent.Event{Kind: agent.ToolStart, Tool: edit}, agent.Event{Kind: agent.MessageEnd, Usage: agent.Usage{Input: 420, Cached: 1300, Output: 90}},
			agent.Event{Kind: agent.ToolEnd, Tool: edit},
			agent.Event{Kind: agent.Approve, ID: "3", Tool: agent.Tool{ID: "3", Name: "bash", Input: map[string]any{"command": "go test ./..."}}})
	}},
	{"compare", func(a *App) { press(a, "3", "m") }},
	{"compare-done", func(a *App) {
		press(a, "3", "m")
		c := a.compareFor("qwen3:8b")
		for i, r := range []string{state.Ollama, state.LlamaCpp} {
			c.results = append(c.results, &compareResult{contender: contender{"qwen3:8b", r}, phase: phaseDone, load: 2100 * time.Millisecond,
				memory: 6 * gib, estimate: i == 1, text: demoReply, thought: 40, final: ollama.ChatChunk{DoneReason: "length",
					EvalCount: 256, EvalDuration: int64(i+3) * 2e9, PromptEvalCount: 24, PromptEvalDuration: 2e8}})
		}
	}},
	{"history", func(a *App) {
		for i, q := range []string{"What fits on this machine?", "Make Greet use the name", "Summarise this text: a long story about a refrigerator that would not stay cold"} {
			c := store.Conversation{ID: fmt.Sprint("c", i), Kind: store.Chat, Model: "qwen3:8b", Updated: fixedNow.Add(-time.Duration(i*i*20) * time.Hour),
				Messages: []store.Message{{Role: "user", Content: q}, {Role: "assistant", Content: "…"}}}
			if i == 1 {
				c.Kind, c.Dir = store.Agent, "/home/demo/project"
			}
			a.env.Store.Save(c)
		}
		press(a, "H")
	}},
	{"catalog", func(a *App) { press(a, "4", "j", "j", "j") }},
	{"help", func(a *App) { press(a, "4", "?") }},
	{"install-dialog", func(a *App) { press(a, "4", "G", "i") }},
	{"runtime-dialog", func(a *App) { press(a, "2", "j"); run(a, a.installRuntime()) }},
}

func TestSnapshot(t *testing.T) {
	for _, sc := range scenarios {
		for _, sz := range sizes {
			name := fmt.Sprintf("%s_%dx%d", sc.name, sz[0], sz[1])
			t.Run(name, func(t *testing.T) {
				a := demoApp(t, sz[0], sz[1])
				sc.setup(a)
				got := screen(a)
				checkGeometry(t, got, sz[0], sz[1])

				path := filepath.Join("testdata", name+".golden")
				if *update {
					if err := os.MkdirAll("testdata", 0o755); err != nil {
						t.Fatal(err)
					}
					if err := os.WriteFile(path, []byte(got), 0o644); err != nil {
						t.Fatal(err)
					}
					return
				}
				want, err := os.ReadFile(path)
				if err != nil {
					t.Fatalf("%v (run with -update to create)", err)
				}
				if got != string(want) {
					t.Errorf("screen differs from %s (run with -update if intended)\n--- got ---\n%s", path, got)
				}
			})
		}
	}
}

// checkGeometry catches layout bugs independent of golden files: the screen
// has exactly h lines and none is wider than w.
func checkGeometry(t *testing.T, s string, w, h int) {
	t.Helper()
	lines := strings.Split(strings.TrimSuffix(s, "\n"), "\n")
	if len(lines) != h {
		t.Errorf("screen has %d lines, want %d", len(lines), h)
	}
	for i, l := range lines {
		if n := ansi.StringWidth(l); n > w {
			t.Errorf("line %d is %d wide, max %d: %q", i+1, n, w, l)
		}
	}
}

// Every box line in the normal layout must be exactly as wide as the screen.
func TestBoxesAreClosed(t *testing.T) {
	for _, sz := range sizes {
		a := demoApp(t, sz[0], sz[1])
		press(a, "3", "t")
		lines := a.render()
		for i, l := range lines[:len(lines)-1] {
			if n := ansi.StringWidth(l); n != sz[0] {
				t.Errorf("%dx%d line %d width %d: %q", sz[0], sz[1], i+1, n, ansi.Strip(l))
			}
		}
	}
}

func TestFocusAndTabs(t *testing.T) {
	a := demoApp(t, 120, 40)
	press(a, "3")
	if a.panel != pInstalled || a.focus != focusLeft {
		t.Fatalf("panel %v focus %v", a.panel, a.focus)
	}
	press(a, "enter")
	if a.focus != focusMain {
		t.Fatal("enter should focus the main panel")
	}
	press(a, "]")
	if a.currentTab() != "Context" {
		t.Fatalf("tab = %s, want Context", a.currentTab())
	}
	press(a, "esc")
	if a.focus != focusLeft {
		t.Fatal("esc should return to the left panel")
	}
	press(a, "tab")
	if a.panel != pCatalog {
		t.Fatalf("tab should move to Catalog, got %v", a.panel)
	}
	press(a, "+", "+")
	if a.effectiveMode() != modeFull {
		t.Fatalf("mode = %v, want full", a.effectiveMode())
	}
}

func TestFilterAndLookUp(t *testing.T) {
	a := demoApp(t, 120, 40)
	press(a, "4", "/", "c", "o", "d", "e", "r")
	for _, r := range a.catalogItems() {
		if !strings.Contains(r.Ref+strings.Join(r.Tags, " "), "coder") && !strings.Contains(strings.Join(r.Tags, " "), "cod") {
			t.Errorf("filter kept %s", r.Ref)
		}
	}
	press(a, "esc")
	if len(a.catalogItems()) != len(a.st.Catalog) {
		t.Error("esc should clear the filter")
	}
}

func TestContextStepping(t *testing.T) {
	a := demoApp(t, 120, 40)
	press(a, "3", "t") // qwen3:8b, Context tab
	ref := a.selectedRef()
	start := a.selectedCtx(ref)
	press(a, "j")
	if got := a.selectedCtx(ref); got <= start {
		t.Errorf("down should raise context: %d → %d", start, got)
	}
	press(a, "h")
	if got := a.selectedCtx(ref); got%1024 != 0 {
		t.Errorf("fine-tune should keep 1k steps: %d", got)
	}
}

// c opens the chat from every panel that shows a model; a loaded model
// keeps the context it is loaded with.
func TestChatKey(t *testing.T) {
	check := func(name string, wantCtx int, keys ...string) {
		t.Helper()
		a := demoApp(t, 120, 40)
		press(a, keys...)
		if a.dialog != nil {
			t.Fatalf("%s: unexpected dialog %q", name, a.dialog.title)
		}
		if a.panel != pInstalled || a.currentTab() != "Chat" || a.focus != focusMain {
			t.Fatalf("%s: panel %v tab %s focus %v, want Installed › Chat focused", name, a.panel, a.currentTab(), a.focus)
		}
		s := a.activeChat()
		if s == nil || s.model != "qwen3:8b" {
			t.Fatalf("%s: chat with %v, want qwen3:8b", name, func() string {
				if s == nil {
					return "nothing"
				}
				return s.model
			}())
		}
		if wantCtx > 0 && s.numCtx != wantCtx {
			t.Errorf("%s: context %d, want %d", name, s.numCtx, wantCtx)
		}
	}
	check("machine panel, loaded model", 8192, "1", "c")
	check("installed panel", 8192, "3", "c")
	check("catalog, installed model", 8192, "4", "/", "q", "w", "e", "n", "3", ":", "8", "b", "enter", "c")

	a := demoApp(t, 120, 40)
	press(a, "4", "c") // smollm2 is not installed in the demo
	if a.currentTab() == "Chat" {
		t.Error("c must not open a chat for a model that is not installed")
	}
}

func TestRuntimeInstall(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	press(a, "2") // Ollama is running: nothing to install
	if canInstallRuntime(a) {
		t.Error("i must not be offered for an installed runtime")
	}

	press(a, "j") // llama.cpp, not installed in the demo
	if !canInstallRuntime(a) {
		t.Fatal("i should be offered for llama.cpp")
	}
	run(a, a.installRuntime()) // looks up the release, then asks
	if a.dialog == nil || !strings.Contains(screen(a), "b13729") {
		t.Fatalf("install dialog should show the release:\n%s", screen(a))
	}
	press(a, "y")
	if a.dialog != nil || len(a.st.Tasks) == 0 || a.st.Tasks[0].Kind != state.TaskRuntime || a.st.Tasks[0].Ref != "llama.cpp" {
		t.Fatalf("y should start a runtime task, tasks: %+v", a.st.Tasks)
	}
	if a.st.ActiveTask() != nil {
		t.Error("a runtime install must not block model downloads")
	}
	a.cancelTask(a.st.Tasks[0])

	press(a, "j", "j") // vLLM: the demo machine has NVIDIA and uv
	run(a, a.installRuntime())
	if a.dialog == nil || !strings.Contains(screen(a), "uv tool install vllm") {
		t.Fatalf("vLLM dialog should show the uv command:\n%s", screen(a))
	}
}

func TestRuntimeStartStop(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	press(a, "2", "j") // llama.cpp, not installed in the demo
	if canToggleRuntime(a) {
		t.Fatal("s must not be offered for a runtime that is not installed")
	}
	// Pretend it was installed, then start it.
	env := a.env
	env.InstallLlamaCpp(context.Background(), install.Asset{Size: 1}, func(int64, int64) {})
	run(a, a.applyReport(env.Detect(context.Background())))
	if !canToggleRuntime(a) {
		t.Fatal("s should start an installed llama.cpp")
	}
	if n := len(a.llamaCppModels()); n != 3 {
		t.Fatalf("llama.cpp should get Ollama's 3 models, got %d", n)
	}
	msg := a.toggleRuntime()()
	a.Update(msg)
	run(a, a.applyReport(env.Detect(context.Background())))
	b, _ := a.selectedBackend()
	if b.State != backend.Running || b.Service != "tokpit" || !canOpenWebUI(a) {
		t.Fatalf("llama.cpp should run under Tokpit: %+v", b)
	}
	if !strings.Contains(screen(a), "OpenAI API") {
		t.Errorf("status tab should show the API address:\n%s", screen(a))
	}
	a.Update(a.toggleRuntime()())
	run(a, a.applyReport(env.Detect(context.Background())))
	if b, _ := a.selectedBackend(); b.State != backend.Installed {
		t.Errorf("s should stop it, state %v", b.State)
	}
}
