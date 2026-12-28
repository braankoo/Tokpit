package ui

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/store"
)

func ask(t *testing.T, a *App, ref, text string) *chatSession {
	t.Helper()
	a.openChat(ref)
	s := a.activeChat()
	s.ta.SetValue(text)
	press(a, "enter")
	if a.dialog != nil {
		press(a, "f")
	}
	for s.streaming {
		a.Update(<-s.ch)
	}
	if s.err != nil {
		t.Fatal(s.err)
	}
	return s
}

func TestChatIsSavedAndContinued(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	s := ask(t, a, "qwen3:8b", "why is the sky blue")
	used, id := s.contextUse().total(), s.id
	s.ta.SetValue("/clear")
	press(a, "enter")
	if s.id != "" || len(s.msgs) != 0 {
		t.Fatal("/clear should start a new chat")
	}

	// As after a restart: another App with the same store.
	b := demoApp(t, 120, 40)
	b.env.Store = a.env.Store
	press(b, "H")
	for _, k := range "BLUE sky" {
		press(b, string(k))
	}
	if out := screen(b); !strings.Contains(out, "why is the sky blue") || !strings.Contains(out, "1 of 1") {
		t.Fatalf("not listed:\n%s", out)
	}
	press(b, "enter")
	c := b.activeChat()
	if c == nil || c.id != id || len(c.msgs) != 2 || c.contextUse().total() != used {
		t.Fatalf("not restored: %+v", c)
	}
	ask(t, b, "qwen3:8b", "and at night?")
	l, _, _ := b.env.Store.List()
	if len(l) != 1 || len(l[0].Messages) != 4 {
		t.Errorf("continuing must extend the same conversation: %d", len(l))
	}
}

func TestStoppedReplyIsSaved(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	a.openChat("llama3.1:8b")
	s := a.activeChat()
	s.ta.SetValue("hi")
	press(a, "enter")
	if a.dialog != nil {
		press(a, "f")
	}
	for s.msgs[1].Content == "" {
		a.Update(<-s.ch)
	}
	a.quit()
	l, _, _ := a.env.Store.List()
	if !a.quitting || len(l) != 1 || len(l[0].Messages) != 2 || !l[0].Messages[1].Reply.Partial {
		t.Errorf("quitting should keep the unfinished reply: %+v", l)
	}
}

func TestHistoryDeleteAndExport(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 100, 30)
	dir := t.TempDir()
	a.env.ExportDir = func() string { return dir }
	for i, q := range []string{"first \x1b[2Jquestion", "second question"} {
		a.env.Store.Save(store.Conversation{ID: store.NewID(fixedNow), Kind: store.Chat, Model: "gone:1b",
			Updated: fixedNow.Add(time.Duration(i) * time.Hour), Messages: []store.Message{{Role: "user", Content: q}}})
	}
	press(a, "H")
	if strings.Contains(strings.Join(a.render(), ""), "\x1b[2J") {
		t.Error("saved text must not control the terminal")
	}
	h := a.history
	ctrl := func(k string) { a.historyKey(ctrlMsg(k)) }
	ctrl("e")
	if files, _ := os.ReadDir(dir); len(files) != 1 || !strings.Contains(files[0].Name(), "second-question") {
		t.Errorf("exported %v (%s)", files, a.status)
	}
	ctrl("d")
	press(a, "x")
	if len(h.all) != 2 {
		t.Fatal("only y deletes")
	}
	ctrl("d")
	press(a, "y")
	if l, _, _ := a.env.Store.List(); len(l) != 1 || l[0].Title() == "second question" {
		t.Errorf("left: %+v", l)
	}
	// Its model is gone, so the selected one takes over.
	press(a, "enter")
	if s := a.activeChat(); s == nil || len(s.msgs) != 1 || !strings.Contains(a.status, "going on with") {
		t.Errorf("status %q", a.status)
	}
}

func TestAgentIsSavedAndResumed(t *testing.T) {
	t.Parallel()
	a, _, now := agentApp(t, state.Ollama, 120, 40)
	s := a.agent.sess
	send := func(ev agent.Event) { a.updateAgentSession(agentEventMsg{s, ev, true}) }
	send(agent.Event{Kind: agent.Opened, ID: "/pi/one.jsonl"})
	s.ta.SetValue("fix the typo")
	agentPress(a, "enter")
	tool := agent.Tool{ID: "1", Name: "edit", Input: map[string]any{"path": "a.txt"}}
	send(agent.Event{Kind: agent.ToolStart, Tool: tool})
	send(agent.Event{Kind: agent.ToolEnd, Tool: tool})
	send(agent.Event{Kind: agent.Text, Delta: "Fixed."})
	send(agent.Event{Kind: agent.Settled})
	run(a, a.endAgent())
	l, _, _ := a.env.Store.List()
	if len(l) != 1 || l[0].Session != "/pi/one.jsonl" || len(l[0].Messages) != 3 || l[0].Messages[1].Content != "edit a.txt" {
		t.Fatalf("saved %+v", l)
	}

	var got agent.Session
	f := &scriptedAgent{events: make(chan agent.Event, 8)}
	a.env.StartAgent = func(_ string, s agent.Session) (agentConn, error) { got = s; return f, nil }
	*now = now.Add(time.Hour)
	a.agent.resume = &l[0]
	a.agent.busy, a.agent.ref = true, "qwen3:8b"
	a.openAgent(a.prepareAgent("qwen3:8b", 32768)().(agentReadyMsg))
	s = a.agent.sess
	if got.Resume != "/pi/one.jsonl" || got.Dir != l[0].Dir || s.id != l[0].ID || a.agent.resume != nil {
		t.Fatalf("resumed with %+v", got)
	}
	s.ta.SetValue("more") // before Pi has sent the earlier part
	agentPress(a, "enter")
	if l, _, _ := a.env.Store.List(); len(l[0].Messages) != 3 {
		t.Fatal("the saved copy must not lose its beginning")
	}
	send(agent.Event{Kind: agent.Replay, Past: []agent.Event{
		{Kind: agent.User, Delta: "fix the typo"}, {Kind: agent.ToolStart, Tool: tool}, {Kind: agent.MessageEnd, Usage: agent.Usage{Input: 1200, Output: 40}},
		{Kind: agent.ToolEnd, Tool: tool}, {Kind: agent.Text, Delta: "Fixed."}, {Kind: agent.MessageEnd, Usage: agent.Usage{Input: 1300, Output: 10}}}})
	out := screen(a)
	if i, j := strings.Index(out, "Fixed."), strings.Index(out, "more"); i < 0 || j < i || s.use.total() < 1310 || s.calls != 0 {
		t.Errorf("use %+v calls %d\n%s", s.use, s.calls, out)
	}
	send(agent.Event{Kind: agent.Settled})
	if l, _, _ := a.env.Store.List(); len(l) != 1 || len(l[0].Messages) != 4 {
		t.Errorf("after going on: %+v", l)
	}
}
