package ui

import (
	"errors"
	"slices"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/state"
)

func TestAgentTabNeedsTools(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	pick(a, "qwen3:8b")
	press(a, "a")
	if a.currentTab() != "Agent" {
		t.Fatalf("tab = %s, want Agent", a.currentTab())
	}
	press(a, "esc")
	pick(a, "gemma3:12b") // cannot call tools
	if slices.Contains(a.tabsFor(pInstalled), "Agent") || a.currentTab() != "Overview" {
		t.Errorf("a model without tools must not have the tab: %v, on %s", a.tabsFor(pInstalled), a.currentTab())
	}
	press(a, "a")
	if a.currentTab() == "Agent" {
		t.Error("a must do nothing for it")
	}
}

func TestAgentOffersInstall(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	pick(a, "qwen3:8b")
	press(a, "a", "enter")
	if a.dialog == nil || !strings.Contains(screen(a), "npm install -g @earendil-works/pi-coding-agent") {
		t.Fatalf("enter should offer to install Pi:\n%s", screen(a))
	}
}

// runAgent starts the agent on qwen3:8b and returns the session Pi got and
// the models Ollama had meanwhile.
func runAgent(t *testing.T, a *App, piErr error) (got agent.Session, during []string) {
	t.Helper()
	a.agent.pi = "/bin/pi"
	a.env.RunAgent = func(_ string, s agent.Session, done func(error) tea.Msg) tea.Cmd {
		got = s
		ms, _ := a.ol.List(t.Context())
		for _, m := range ms {
			during = append(during, m.Name)
		}
		return func() tea.Msg { return done(piErr) }
	}
	pick(a, "qwen3:8b")
	press(a, "a")
	run(a, a.startAgent(true))
	if a.dialog != nil {
		run(a, a.dialogKey("f"))
	}
	if a.agent.busy {
		t.Error("the session should be over")
	}
	return got, during
}

func TestAgentWithOllama(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	s, during := runAgent(t, a, errors.New("exit status 1"))
	if s.Model != agentAlias || s.Ctx < agentMinCtx || s.Dir != "/home/demo/project" || s.URL != "http://127.0.0.1:11434" {
		t.Errorf("session %+v", s)
	}
	if !slices.Contains(during, agentAlias) {
		t.Errorf("the alias should exist while Pi runs: %v", during)
	}
	ms, _ := a.ol.List(t.Context())
	for _, m := range ms {
		if m.Name == agentAlias {
			t.Error("the alias must be removed, also when Pi fails")
		}
	}
	if !a.statusErr {
		t.Error("Pi's failure should be shown")
	}
}

func TestAgentWithLlamaCpp(t *testing.T) {
	t.Parallel()
	a := llamaApp(t)
	a.st.Config.SetModelRunner("qwen3:8b", state.LlamaCpp)
	s, during := runAgent(t, a, nil)
	if s.Model != "qwen3:8b" || s.URL != "http://127.0.0.1:9931" {
		t.Errorf("session %+v", s)
	}
	if slices.Contains(during, agentAlias) {
		t.Error("llama.cpp needs no alias")
	}
	if l, ok := a.st.LoadedIn("qwen3:8b", state.LlamaCpp); !ok || l.ContextLength != s.Ctx {
		t.Errorf("the model should stay loaded with %d: %+v", s.Ctx, a.st.Running)
	}
}
