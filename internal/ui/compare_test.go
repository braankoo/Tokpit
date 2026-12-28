package ui

import (
	"strings"
	"testing"

	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
)

func drain(a *App, c *comparison) {
	for c.running {
		a.Update(<-c.ch)
	}
}

func TestCompareRunners(t *testing.T) {
	t.Parallel()
	a := llamaApp(t)
	pick(a, "qwen3:8b")
	press(a, "m")
	screen(a)
	c := a.compare
	if got := c.picked(); len(got) != 2 {
		t.Fatalf("both runners of the model should be picked: %v", got)
	}
	press(a, "enter")
	if a.dialog != nil {
		press(a, "f")
	}
	if !c.running {
		t.Fatal(a.status)
	}
	// The machine is taken: nothing else may load or chat meanwhile.
	if cmd := a.toggleLoad(); cmd != nil || !a.statusErr {
		t.Error("loading must be refused")
	}
	drain(a, c)
	for _, r := range c.results {
		if r.phase != phaseDone || r.memory == 0 || r.load == 0 || r.text == "" {
			t.Errorf("%s: %+v", r, r)
		}
		if v, ok := a.env.Store.Speed(r.ref, r.runner); !ok || v.Write == 0 {
			t.Errorf("%s was not remembered", r)
		}
	}
	out := screen(a)
	for _, want := range []string{"Fastest: qwen3:8b in Ollama, 1.4×", "tok/s"} {
		if !strings.Contains(out, want) {
			t.Errorf("lacks %q:\n%s", want, out)
		}
	}
	// It was in Ollama with 8k before, and is again.
	run(a, a.readMem())
	if len(a.st.Running) != 1 || a.st.Running[0].Runner != state.Ollama || a.st.Running[0].ContextLength != 8192 {
		t.Errorf("in memory: %+v", a.st.Running)
	}
	press(a, "esc")
	a.tabIdx[pInstalled] = 0
	if out := screen(a); !strings.Contains(out, "Measured") {
		t.Errorf("the overview should show the speeds:\n%s", out)
	}
}

func TestCompareStopAndQuit(t *testing.T) {
	t.Parallel()
	a := llamaApp(t)
	pick(a, "qwen3:8b")
	press(a, "m")
	screen(a)
	c := a.compare
	press(a, "enter")
	if a.dialog != nil {
		press(a, "f")
	}
	for c.results[0].phase != phaseWriting {
		a.Update(<-c.ch)
	}
	if a.quit(); a.quitting {
		t.Fatal("quitting should wait until the models are back")
	}
	drain(a, c)
	if !a.quitting || c.results[0].phase != phaseStopped || c.results[1].phase != phaseStopped {
		t.Errorf("quitting %v, %v %v", a.quitting, c.results[0].phase, c.results[1].phase)
	}
	if _, ok := a.env.Store.Speed("qwen3:8b", state.Ollama); ok {
		t.Error("a stopped run must not be remembered")
	}
	run(a, a.readMem())
	if _, ok := a.st.LoadedIn("qwen3:8b", state.Ollama); !ok {
		t.Error("the model should be back in memory")
	}
}

func TestCompareRefusals(t *testing.T) {
	t.Parallel()
	a, _, _ := agentApp(t, state.Ollama, 120, 40)
	a.compareFor("qwen3:8b")
	if a.startCompare(); a.compare.running || !strings.Contains(a.status, "agent is open") {
		t.Errorf("status %q", a.status)
	}
	b := demoApp(t, 120, 40)
	b.compareFor("qwen3:8b").picks = map[contender]bool{}
	if b.startCompare(); b.compare.running || !strings.Contains(b.status, "at least one") {
		t.Errorf("status %q", b.status)
	}
}

func TestConclusionAdmitsNoise(t *testing.T) {
	t.Parallel()
	res := func(ref string, n int) *compareResult {
		return &compareResult{contender: contender{ref, state.Ollama}, phase: phaseDone, final: ollama.ChatChunk{EvalCount: n, EvalDuration: 1e10}}
	}
	c := &comparison{results: []*compareResult{res("a", 100), res("b", 105)}}
	if s := c.conclusion(); !strings.Contains(s, "about the same") {
		t.Error(s)
	}
	c.results[1] = res("b", 200)
	if s := c.conclusion(); !strings.Contains(s, "b in Ollama") || !strings.Contains(s, "2.0×") {
		t.Error(s)
	}
}
