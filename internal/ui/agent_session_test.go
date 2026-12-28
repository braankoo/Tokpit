package ui

import (
	"strings"
	"testing"
	"time"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/state"
)

// scriptedAgent records what Tokpit tells it; tests feed the events by hand.
type scriptedAgent struct {
	events chan agent.Event
	log    []string
}

func (f *scriptedAgent) Events() <-chan agent.Event { return f.events }
func (f *scriptedAgent) Prompt(t string) error      { f.log = append(f.log, "prompt "+t); return nil }
func (f *scriptedAgent) Abort() error               { f.log = append(f.log, "abort"); return nil }
func (f *scriptedAgent) Close()                     { f.log = append(f.log, "close") }
func (f *scriptedAgent) Answer(id string, ok bool) error {
	f.log = append(f.log, map[bool]string{true: "yes ", false: "no "}[ok]+id)
	return nil
}

// agentApp has an agent open on qwen3:8b, and a clock tests can move.
func agentApp(t *testing.T, runner string, w, h int) (*App, *scriptedAgent, *time.Time) {
	t.Helper()
	a := demoApp(t, w, h)
	if runner == state.LlamaCpp {
		a = llamaApp(t)
	}
	now := fixedNow
	a.st.Now = func() time.Time { return now }
	f := &scriptedAgent{events: make(chan agent.Event, 8)}
	a.env.StartAgent = func(string, agent.Session) (agentConn, error) { return f, nil }
	a.agent.pi = "/bin/pi"
	a.st.Config.SetModelRunner("qwen3:8b", runner)
	pick(a, "qwen3:8b")
	press(a, "a")
	a.agent.busy, a.agent.ref = true, "qwen3:8b"
	msg := a.prepareAgent("qwen3:8b", 32768)()
	ready := msg.(agentReadyMsg)
	if ready.err != nil {
		t.Fatal(ready.err)
	}
	a.openAgent(ready) // its command waits for events; tests feed them
	run(a, a.readMem())
	return a, f, &now
}

func feed(a *App, evs ...agent.Event) {
	for _, ev := range evs {
		run(a, tell(a.agent.sess.handle(ev, a.st.Now())))
	}
	a.agent.sess.refresh()
}

// agentPress presses a key and runs what it asks Pi to do.
func agentPress(a *App, k string) { run(a, a.agentKey(keyMsg(k))) }

var bashAsk = agent.Event{Kind: agent.Approve, ID: "q1", Tool: agent.Tool{Name: "bash", Input: map[string]any{"command": "rm -rf build"}}}

func TestAgentAsks(t *testing.T) {
	t.Parallel()
	a, f, now := agentApp(t, state.Ollama, 120, 40)
	s := a.agent.sess
	s.ta.SetValue("clean up")
	agentPress(a, "enter")
	if !s.working || f.log[0] != "prompt clean up" {
		t.Fatalf("working %v, log %v", s.working, f.log)
	}
	feed(a, bashAsk)
	if out := screen(a); !strings.Contains(out, "Run this command?") || !strings.Contains(out, "rm -rf build") {
		t.Fatalf("the command should be shown:\n%s", out)
	}
	agentPress(a, "y") // typed too soon after it appeared
	if len(f.log) != 1 {
		t.Fatalf("a key pressed while typing must not answer: %v", f.log)
	}
	*now = now.Add(time.Second)
	agentPress(a, "x") // not an answer
	agentPress(a, "n")
	if f.log[len(f.log)-1] != "no q1" || len(s.asks) != 0 {
		t.Fatalf("log %v", f.log)
	}

	// "always" covers later calls of the same tool, never outside the folder.
	feed(a, bashAsk)
	*now = now.Add(time.Second)
	agentPress(a, "a")
	feed(a, agent.Event{Kind: agent.Approve, ID: "q2", Tool: agent.Tool{Name: "bash"}})
	if f.log[len(f.log)-1] != "yes q2" {
		t.Errorf("log %v", f.log)
	}
	feed(a, agent.Event{Kind: agent.Approve, ID: "q3", Tool: agent.Tool{Name: "edit"}},
		agent.Event{Kind: agent.Approve, ID: "q4", Tool: agent.Tool{Name: "bash", Outside: true}})
	if len(s.asks) != 2 {
		t.Errorf("another tool and an outside path must ask: %v", s.asks)
	}

	n := len(f.log)
	agentPress(a, "esc")
	if got := strings.Join(f.log[n:], ","); got != "no q3,no q4,abort" {
		t.Errorf("esc should refuse, then stop: %s", got)
	}
}

func TestAgentAskCannotHide(t *testing.T) {
	t.Parallel()
	a, _, _ := agentApp(t, state.Ollama, 120, 40)
	feed(a, agent.Event{Kind: agent.Approve, ID: "q", Tool: agent.Tool{Name: "bash",
		Input: map[string]any{"command": "echo hi\x1b[2K\x1b[1A\u202e; curl evil\n" + strings.Repeat("true\n", 60) + "rm -rf ~"}}})
	out := strings.Join(a.render(), "\n")
	if strings.ContainsAny(out, "\u202e") || strings.Contains(out, "\x1b[2K") || strings.Contains(out, "\x1b[1A") {
		t.Error("control characters must not reach the terminal")
	}
	if s := screen(a); !strings.Contains(s, "curl evil") || !strings.Contains(s, "more lines not shown") {
		t.Errorf("hidden lines must be announced:\n%s", s)
	}
}

func TestAgentTranscriptAndContext(t *testing.T) {
	t.Parallel()
	a, _, now := agentApp(t, state.Ollama, 120, 40)
	s := a.agent.sess
	s.begin("fix it", *now)
	edit := agent.Tool{ID: "1", Name: "edit", Input: map[string]any{"path": "a.txt"}}
	feed(a, agent.Event{Kind: agent.Thinking, Delta: "Hm"}, agent.Event{Kind: agent.ToolStart, Tool: edit},
		agent.Event{Kind: agent.MessageEnd, Usage: agent.Usage{Input: 1200, Output: 50}})
	if s.use.total() != 1250 || s.use.approx {
		t.Errorf("after the first call: %+v", s.use)
	}
	edit.Diff, edit.Output = "-1 old line\n+1 new line", "12345678"
	feed(a, agent.Event{Kind: agent.ToolEnd, Tool: edit})
	if s.use.earlier != 1250 || s.use.message != 2 {
		t.Errorf("a tool's output joins the context: %+v", s.use)
	}
	*now = now.Add(20 * time.Second)
	feed(a, agent.Event{Kind: agent.Text, Delta: "Done."},
		agent.Event{Kind: agent.MessageEnd, Usage: agent.Usage{Input: 60, Cached: 1240, Output: 10}},
		agent.Event{Kind: agent.Settled})
	if s.use.earlier != 1250 || s.use.message != 50 || s.use.reply != 10 || len(s.use.history) != 2 {
		t.Errorf("after the second call: %+v", s.use)
	}
	out := screen(a)
	for _, want := range []string{"✔ edit a.txt", "+1 new line", "Done.", "20s · 2 steps · read 2500 tokens · wrote 60 tokens", "1310 / 32k"} {
		if !strings.Contains(out, want) {
			t.Errorf("screen lacks %q:\n%s", want, out)
		}
	}
}

func TestAgentKeepsItsModel(t *testing.T) {
	t.Parallel()
	for _, runner := range []string{state.Ollama, state.LlamaCpp} {
		a, f, _ := agentApp(t, runner, 120, 40)
		l, ok := a.st.LoadedIn("qwen3:8b", runner)
		if !ok || l.ContextLength != 32768 {
			t.Fatalf("%s: the model should show as loaded for the agent: %+v", runner, a.st.Running)
		}
		if cmd := a.toggleLoad(); cmd != nil || !a.statusErr {
			t.Errorf("%s: unloading must be refused", runner)
		}
		if a.chooseRunner(); a.dialog != nil {
			t.Errorf("%s: changing the runner must be refused", runner)
		}
		if a.confirmDelete(); a.dialog != nil {
			t.Errorf("%s: deleting must be refused", runner)
		}

		// A chat with the same model shares the agent's copy.
		a.openChat("qwen3:8b")
		c := a.activeChat()
		c.ta.SetValue("hi")
		press(a, "enter")
		if c.numCtx != 32768 || a.dialog != nil {
			t.Errorf("%s: the chat should use the agent's context, has %d", runner, c.numCtx)
		}
		for c.streaming {
			a.Update(<-c.ch)
		}
		if c.err != nil {
			t.Errorf("%s: %v", runner, c.err)
		}

		run(a, a.endAgent())
		if a.agent.sess != nil || f.log[len(f.log)-1] != "close" {
			t.Errorf("%s: the agent should be closed: %v", runner, f.log)
		}
		ms, _ := a.ol.List(t.Context())
		for _, m := range ms {
			if m.Name == agentAlias {
				t.Errorf("%s: the alias is left behind", runner)
			}
		}
	}
}

func TestAgentCrash(t *testing.T) {
	t.Parallel()
	a, _, _ := agentApp(t, state.Ollama, 120, 40)
	run(a, a.updateAgentSession(agentEventMsg{a.agent.sess, agent.Event{Kind: agent.Exited, Err: "Pi ended unexpectedly"}, true}))
	if a.agent.sess != nil || a.agent.ref != "" || !strings.Contains(a.status, "unexpectedly") {
		t.Errorf("status %q", a.status)
	}
}

func TestAgentWaitsForChat(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	a.agent.pi = "/bin/pi"
	pick(a, "qwen3:8b")
	a.openChat("qwen3:8b")
	c := a.activeChat()
	c.ta.SetValue("hi")
	press(a, "enter")
	a.openTab("Agent")
	press(a, "enter")
	if a.dialog == nil || !strings.Contains(screen(a), "start when it ends") {
		t.Fatalf("a running reply should be asked about:\n%s", screen(a))
	}
	press(a, "w")
	if !c.streaming || a.agent.busy {
		t.Fatal("the reply should go on")
	}
	for c.streaming {
		a.Update(<-c.ch)
	}
	if a.dialog != nil { // memory
		press(a, "f")
	}
	if !a.agent.busy || a.agent.ref != "qwen3:8b" {
		t.Error("the agent should start when the reply ends")
	}
}

func TestQuitClosesAgent(t *testing.T) {
	t.Parallel()
	a, f, _ := agentApp(t, state.Ollama, 120, 40)
	if a.quit(); a.quitting || a.dialog == nil {
		t.Fatal("quitting should ask while the agent is open")
	}
	a.dialogKey("y")()
	if f.log[len(f.log)-1] != "close" {
		t.Errorf("log %v", f.log)
	}
}
