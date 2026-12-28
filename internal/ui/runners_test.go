package ui

import (
	"context"
	"strings"
	"testing"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/state"
)

// llamaApp is the demo with llama.cpp installed, qwen3:8b loaded in Ollama.
func llamaApp(t *testing.T) *App {
	t.Helper()
	a := demoApp(t, 120, 40)
	detect := a.env.Detect
	a.env.Detect = func(ctx context.Context) backend.Report {
		r := detect(ctx)
		for i, b := range r.Backends {
			if b.ID == state.LlamaCpp && b.State == backend.NotInstalled {
				r.Backends[i].State, r.Backends[i].Binary = backend.Installed, "/bin/llama-server"
			}
		}
		return r
	}
	run(a, a.applyReport(a.env.Detect(context.Background())))
	return a
}

func pick(a *App, ref string) {
	a.focusInstalled(ref)
	a.focus = focusLeft
}

func TestModelsInDifferentRunners(t *testing.T) {
	t.Parallel()
	a := llamaApp(t)
	pick(a, "llama3.1:8b")
	press(a, "r")
	if a.dialog == nil || !strings.Contains(screen(a), "starts when needed") {
		t.Fatalf("r should offer the runners:\n%s", screen(a))
	}
	run(a, a.dialogKey("l")) // choosing also starts it
	if got := a.st.RunnerFor("llama3.1:8b"); got != state.LlamaCpp {
		t.Fatalf("runner = %s", got)
	}
	if a.dialog != nil { // not enough memory for both at this context
		run(a, a.dialogKey("f"))
	}
	if _, ok := a.st.LoadedIn("llama3.1:8b", state.LlamaCpp); !ok {
		t.Fatalf("not loaded in llama.cpp: %+v", a.st.Running)
	}
	if _, ok := a.st.LoadedIn("qwen3:8b", state.Ollama); !ok {
		t.Fatal("the model in Ollama must stay loaded")
	}
	s := screen(a)
	if !strings.Contains(s, "Running in Ollama (1)") || !strings.Contains(s, "Running in llama.cpp (1)") {
		t.Errorf("the list should say where each model runs:\n%s", s)
	}
}

func TestMovingLeavesOneCopy(t *testing.T) {
	t.Parallel()
	a := llamaApp(t)
	pick(a, "qwen3:8b")
	run(a, a.setRunner("qwen3:8b", state.LlamaCpp))
	if a.dialog != nil {
		run(a, a.dialogKey("f"))
	}
	if len(a.st.Running) != 1 || a.st.Running[0].Runner != state.LlamaCpp {
		t.Fatalf("the model should have moved: %+v", a.st.Running)
	}
	run(a, a.toggleLoad())
	if len(a.st.Running) != 0 {
		t.Fatalf("space should unload it: %+v", a.st.Running)
	}
}

func TestReplyStats(t *testing.T) {
	t.Parallel()
	a := llamaApp(t)
	pick(a, "qwen3:8b")
	a.openChat("qwen3:8b") // its command is the cursor blink, which never ends
	s := a.activeChat()
	s.ta.SetValue("hello there")
	press(a, "enter")
	for s.streaming {
		a.Update(<-s.ch)
		if s.streaming && s.live.EvalCount == 5 && !strings.Contains(screen(a), "writing · 5 tokens") {
			t.Fatalf("no live count:\n%s", screen(a))
		}
	}
	st := s.stats[1]
	if st == nil || st.read == 0 || st.wrote == 0 || st.memory == 0 {
		t.Fatalf("stats %+v", st)
	}
	out := screen(a)
	for _, want := range []string{"Ollama · read ", "wrote ", "tok/s", "chat so far ", "of memory"} {
		if !strings.Contains(out, want) {
			t.Errorf("screen lacks %q:\n%s", want, out)
		}
	}
}
