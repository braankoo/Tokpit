package ui

import (
	"strings"
	"sync"
	"time"

	"github.com/braankoo/Tokpit/internal/agent"
)

// fakeAgent imitates Pi in the demo: for each message it reads a file,
// changes it and runs the tests, asking first as the real one does.
type fakeAgent struct {
	events  chan agent.Event
	answers chan bool
	stop    chan struct{} // ends the current run
	quit    chan struct{}
	once    sync.Once
	run     sync.WaitGroup
	mu      sync.Mutex
	used    int
}

func newFakeAgent() *fakeAgent {
	f := &fakeAgent{events: make(chan agent.Event, 64), answers: make(chan bool, 1), stop: make(chan struct{}, 1), quit: make(chan struct{})}
	f.events <- agent.Event{Kind: agent.Opened, ID: "demo"}
	return f
}

func (f *fakeAgent) Events() <-chan agent.Event { return f.events }

func (f *fakeAgent) Answer(_ string, ok bool) error {
	select {
	case f.answers <- ok:
	default:
	}
	return nil
}

func (f *fakeAgent) Abort() error {
	select {
	case f.stop <- struct{}{}:
	default:
	}
	return nil
}

func (f *fakeAgent) Close() { f.once.Do(func() { close(f.quit) }); f.run.Wait() }

func (f *fakeAgent) Prompt(string) error {
	f.run.Add(1)
	go func() {
		defer f.run.Done()
		f.mu.Lock() // one run after the other
		defer f.mu.Unlock()
		select {
		case <-f.stop:
		default:
		}
		f.script()
		f.emit(agent.Event{Kind: agent.Settled})
	}()
	return nil
}

func (f *fakeAgent) emit(ev agent.Event) bool {
	select {
	case f.events <- ev:
		return true
	case <-f.quit:
		return false
	}
}

func (f *fakeAgent) script() {
	pause := func(d time.Duration) bool {
		select {
		case <-time.After(d):
			return true
		case <-f.stop:
		case <-f.quit:
		}
		return false
	}
	say := func(k agent.Kind, text string) bool {
		for _, w := range strings.SplitAfter(text, " ") {
			if !f.emit(agent.Event{Kind: k, Delta: w}) || !pause(40*time.Millisecond) {
				return false
			}
		}
		return true
	}
	end := func(in, out int) {
		f.emit(agent.Event{Kind: agent.MessageEnd, Usage: agent.Usage{Input: in, Cached: f.used, Output: out}})
		f.used += in + out
	}
	tool := func(ask bool, t, result agent.Tool) bool {
		f.emit(agent.Event{Kind: agent.ToolStart, Tool: t})
		if ask {
			f.emit(agent.Event{Kind: agent.Approve, ID: t.ID, Tool: t})
			select {
			case ok := <-f.answers:
				if !ok {
					f.emit(agent.Event{Kind: agent.ToolEnd, Tool: agent.Tool{ID: t.ID, Name: t.Name, Output: "The user declined this.", Failed: true}})
					return pause(0)
				}
			case <-f.stop:
				return false
			case <-f.quit:
				return false
			}
		}
		if !pause(500 * time.Millisecond) {
			return false
		}
		result.ID, result.Name = t.ID, t.Name
		return f.emit(agent.Event{Kind: agent.ToolEnd, Tool: result})
	}
	in := func(kv ...string) map[string]any {
		m := map[string]any{}
		for i := 0; i < len(kv); i += 2 {
			m[kv[i]] = kv[i+1]
		}
		return m
	}

	if !say(agent.Thinking, "The user wants a change. I should read the file before I touch it.") {
		return
	}
	end(1240, 60)
	if !tool(false, agent.Tool{ID: "1", Name: "read", Input: in("path", "greet.go")}, agent.Tool{Output: "package greet"}) {
		return
	}
	end(420, 90)
	if !tool(true, agent.Tool{ID: "2", Name: "edit", Input: map[string]any{"path": "greet.go", "edits": []any{
		map[string]any{"oldText": "return \"Hello\"", "newText": "return \"Hello, \" + name"}}}},
		agent.Tool{Output: "Replaced 1 block.", Diff: " 4 func Greet(name string) string {\n-5 \treturn \"Hello\"\n+5 \treturn \"Hello, \" + name\n 6 }"}) {
		return
	}
	end(160, 40)
	if !tool(true, agent.Tool{ID: "3", Name: "bash", Input: in("command", "go test ./...")}, agent.Tool{Output: "ok  \tdemo/greet\t0.002s"}) {
		return
	}
	if say(agent.Text, "Greet now uses the name it is given, and the tests pass.") {
		end(80, 30)
	}
}
