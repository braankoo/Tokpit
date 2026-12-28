package agent

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"os/exec"
	"strings"
	"sync"
	"syscall"
	"time"
)

// Kind says what an Event is about.
type Kind int

const (
	Other      Kind = iota
	Text            // Delta is a piece of the reply
	Thinking        // Delta is a piece of the model's reasoning
	MessageEnd      // Usage is what the model call cost; Err is set if it failed
	ToolStart       // Tool is about to run (or to be asked about)
	ToolUpdate      // Tool.Output is what it printed so far
	ToolEnd         // Tool.Output is the result
	Approve         // Tool waits for an answer to ID
	Notice          // Delta is something the user should read
	Settled         // Pi finished and waits for the next message
	Failed          // a command was refused; Err says why
	Exited          // Pi ended; Err is set unless it was asked to
	Opened          // ID is the file Pi keeps the session in
	Replay          // Past is what happened earlier in a resumed session
	User            // only in Past: Delta is what the user wrote

	unanswerable // a dialog Tokpit has no counterpart for
)

// Tool is one tool call.
type Tool struct {
	ID, Name string
	Input    map[string]any
	Output   string
	Diff     string // what an edit changed
	Failed   bool
	Outside  bool // it touches something outside the working folder
}

// Usage counts the tokens of one model call.
type Usage struct{ Input, Cached, Output int }

// Event is one thing that happened in a session.
type Event struct {
	Kind  Kind
	ID    string
	Delta string
	Tool  Tool
	Usage Usage
	Err   string
	Past  []Event
}

// Conn is a running Pi without an interface of its own.
type Conn struct {
	cmd    *exec.Cmd
	mu     sync.Mutex // guards stdin and closed
	stdin  io.WriteCloser
	closed bool
	events chan Event
	done   chan struct{}
	quit   chan struct{} // closed when nobody reads events any more
	once   sync.Once
}

// Start runs Pi for s in the background.
func Start(bin, extDir string, s Session) (*Conn, error) {
	cmd, err := command(bin, extDir, s, "--mode", "rpc")
	if err != nil {
		return nil, err
	}
	c, err := start(cmd)
	if err != nil {
		return nil, err
	}
	// If Pi is already gone, its Exited event says why.
	_ = c.send(map[string]any{"type": "get_state"})
	if s.Resume != "" {
		_ = c.send(map[string]any{"type": "get_messages"})
	}
	return c, nil
}

func start(cmd *exec.Cmd) (*Conn, error) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // so Close can end what it started
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	stderr := &tail{max: 4 << 10}
	cmd.Stderr = stderr
	cmd.WaitDelay = 2 * time.Second
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	c := &Conn{cmd: cmd, stdin: stdin, events: make(chan Event, 256), done: make(chan struct{}), quit: make(chan struct{})}
	go c.read(stdout, stderr)
	return c, nil
}

// Events delivers what happens; it is closed after Exited.
func (c *Conn) Events() <-chan Event { return c.events }

func (c *Conn) read(stdout io.Reader, stderr *tail) {
	defer close(c.events)
	r := bufio.NewReaderSize(stdout, 64<<10)
	for {
		line, err := r.ReadBytes('\n') // records can be longer than any fixed buffer
		if ev, ok := parse(bytes.TrimSpace(line)); ok {
			if ev.Kind == unanswerable {
				_ = c.Answer(ev.ID, false)
				ev.Kind = Notice
			}
			c.emit(ev)
		}
		if err != nil {
			break
		}
	}
	err := c.cmd.Wait()
	close(c.done)
	c.mu.Lock()
	asked := c.closed
	c.closed = true
	c.mu.Unlock()
	ev := Event{Kind: Exited}
	if !asked {
		ev.Err = "Pi ended unexpectedly"
		if err != nil {
			ev.Err += " (" + err.Error() + ")"
		}
		if s := stderr.lastLines(3); s != "" {
			ev.Err += ": " + s
		}
	}
	c.emit(ev)
}

func (c *Conn) emit(ev Event) {
	select {
	case c.events <- ev:
	case <-c.quit:
	}
}

func (c *Conn) send(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return errors.New("Pi is not running")
	}
	_, err = c.stdin.Write(append(b, '\n'))
	return err
}

// Prompt sends a message. While Pi works, it reads the message after the
// current step.
func (c *Conn) Prompt(text string) error {
	return c.send(map[string]any{"type": "prompt", "message": text, "streamingBehavior": "steer"})
}

// Abort stops the current work, and drops messages waiting for it.
func (c *Conn) Abort() error {
	if err := c.send(map[string]any{"type": "clear_queue"}); err != nil {
		return err
	}
	return c.send(map[string]any{"type": "abort"})
}

// Answer allows or refuses the tool call an Approve event asked about.
func (c *Conn) Answer(id string, ok bool) error {
	if !ok {
		return c.send(map[string]any{"type": "extension_ui_response", "id": id, "cancelled": true})
	}
	return c.send(map[string]any{"type": "extension_ui_response", "id": id, "confirmed": true})
}

// Close ends Pi and returns once it is gone.
func (c *Conn) Close() {
	c.mu.Lock()
	if !c.closed {
		c.closed = true
		c.stdin.Close()
	}
	c.mu.Unlock()
	c.once.Do(func() { close(c.quit) })
	for _, sig := range []syscall.Signal{syscall.SIGTERM, syscall.SIGKILL} {
		select {
		case <-c.done:
			return
		case <-time.After(3 * time.Second):
			_ = syscall.Kill(-c.cmd.Process.Pid, sig)
		}
	}
	<-c.done
}

// ─── Records ───────────────────────────────────────────────────────────────

type content []block

type block struct {
	Type string `json:"type"`
	Text string `json:"text"`

	Thinking  string         `json:"thinking"`
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

// UnmarshalJSON accepts plain text too, which some messages carry.
func (c *content) UnmarshalJSON(b []byte) error {
	var text string
	if json.Unmarshal(b, &text) == nil {
		*c = content{{Type: "text", Text: text}}
		return nil
	}
	return json.Unmarshal(b, (*[]block)(c))
}

// message is one message of the conversation.
type message struct {
	Role string `json:"role"`
	toolResult
	StopReason   string `json:"stopReason"`
	ErrorMessage string `json:"errorMessage"`
	Usage        struct {
		Input      int `json:"input"`
		Output     int `json:"output"`
		CacheRead  int `json:"cacheRead"`
		CacheWrite int `json:"cacheWrite"`
	} `json:"usage"`
	ToolCallID string `json:"toolCallId"`
	ToolName   string `json:"toolName"`
	IsError    bool   `json:"isError"`
}

func (m message) end() Event {
	ev := Event{Kind: MessageEnd, Usage: Usage{Input: m.Usage.Input + m.Usage.CacheWrite, Cached: m.Usage.CacheRead, Output: m.Usage.Output}}
	if m.StopReason == "error" {
		ev.Err = m.ErrorMessage
		if ev.Err == "" {
			ev.Err = "the model call failed"
		}
	}
	return ev
}

// replay turns stored messages into the events that produced them.
func replay(ms []message) (past []Event) {
	for _, m := range ms {
		switch m.Role {
		case "user":
			past = append(past, Event{Kind: User, Delta: m.text()})
		case "assistant":
			for _, c := range m.Content {
				switch c.Type {
				case "text":
					past = append(past, Event{Kind: Text, Delta: c.Text})
				case "thinking":
					past = append(past, Event{Kind: Thinking, Delta: c.Thinking})
				case "toolCall":
					past = append(past, Event{Kind: ToolStart, Tool: Tool{ID: c.ID, Name: c.Name, Input: c.Arguments}})
				}
			}
			past = append(past, m.end())
		case "toolResult":
			past = append(past, Event{Kind: ToolEnd, Tool: Tool{ID: m.ToolCallID, Name: m.ToolName,
				Output: m.text(), Diff: m.Details.Diff, Failed: m.IsError}})
		}
	}
	return past
}

type toolResult struct {
	Content content `json:"content"`
	Details struct {
		Diff string `json:"diff"`
	} `json:"details"`
}

func (r toolResult) text() string {
	var parts []string
	for _, c := range r.Content {
		if c.Type == "text" {
			parts = append(parts, c.Text)
		}
	}
	return strings.Join(parts, "\n")
}

type record struct {
	Type   string `json:"type"`
	ID     string `json:"id"`
	Update struct {
		Type  string `json:"type"`
		Delta string `json:"delta"`
	} `json:"assistantMessageEvent"`
	Message json.RawMessage `json:"message"` // an object, or text in a dialog

	ToolCallID string          `json:"toolCallId"`
	ToolName   string          `json:"toolName"`
	Args       map[string]any  `json:"args"`
	Partial    toolResult      `json:"partialResult"`
	Result     json.RawMessage `json:"result"`
	IsError    bool            `json:"isError"`

	Method string `json:"method"`
	Title  string `json:"title"`

	Command string `json:"command"`
	Success *bool  `json:"success"`
	Error   string `json:"error"`
	Data    struct {
		SessionFile string    `json:"sessionFile"`
		Messages    []message `json:"messages"`
	} `json:"data"`
	Reason string `json:"reason"`

	Attempt      int    `json:"attempt"`
	ErrorMessage string `json:"errorMessage"`
}

// parse turns one line of Pi's output into an event; false for records Tokpit
// has no use for.
func parse(line []byte) (Event, bool) {
	var r record
	if len(line) == 0 || json.Unmarshal(line, &r) != nil {
		return Event{}, false
	}
	tool := Tool{ID: r.ToolCallID, Name: r.ToolName, Input: r.Args}
	switch r.Type {
	case "message_update":
		switch r.Update.Type {
		case "text_delta":
			return Event{Kind: Text, Delta: r.Update.Delta}, true
		case "thinking_delta":
			return Event{Kind: Thinking, Delta: r.Update.Delta}, true
		}

	case "message_end":
		var m message
		if json.Unmarshal(r.Message, &m) != nil || m.Role != "assistant" {
			return Event{}, false
		}
		return m.end(), true

	case "tool_execution_start":
		return Event{Kind: ToolStart, Tool: tool}, true
	case "tool_execution_update":
		tool.Output = r.Partial.text()
		return Event{Kind: ToolUpdate, Tool: tool}, true
	case "tool_execution_end":
		var res toolResult
		_ = json.Unmarshal(r.Result, &res)
		tool.Output, tool.Diff, tool.Failed = res.text(), res.Details.Diff, r.IsError
		return Event{Kind: ToolEnd, Tool: tool}, true

	case "extension_ui_request":
		var text string
		_ = json.Unmarshal(r.Message, &text)
		switch r.Method {
		case "select", "input", "editor":
			return Event{Kind: unanswerable, ID: r.ID,
				Delta: "A Pi extension asked something Tokpit cannot show, so it was cancelled: " + r.Title}, true
		case "confirm":
			ev := Event{Kind: Approve, ID: r.ID}
			var q struct {
				Tool    string         `json:"tool"`
				Input   map[string]any `json:"input"`
				Outside bool           `json:"outside"`
			}
			if r.Title == "tokpit-approve" && json.Unmarshal([]byte(text), &q) == nil {
				ev.Tool = Tool{Name: q.Tool, Input: q.Input, Outside: q.Outside}
				return ev, true
			}
			// A question from one of the user's own Pi extensions.
			ev.Tool = Tool{Name: "question", Input: map[string]any{"question": strings.TrimSpace(r.Title + "\n" + text)}, Outside: true}
			return ev, true
		case "notify":
			return Event{Kind: Notice, Delta: text}, text != ""
		}

	case "compaction_start":
		return Event{Kind: Notice, Delta: "The context is getting full: summarising the conversation so far."}, true
	case "auto_retry_start":
		return Event{Kind: Notice, Delta: "Trying again: " + r.ErrorMessage}, true
	case "extension_error":
		return Event{Kind: Notice, Delta: "A Pi extension failed: " + r.Error}, true
	case "agent_settled":
		return Event{Kind: Settled}, true
	case "response":
		if r.Success != nil && !*r.Success {
			return Event{Kind: Failed, Err: r.Error}, true
		}
		switch r.Command {
		case "get_state":
			return Event{Kind: Opened, ID: r.Data.SessionFile}, r.Data.SessionFile != ""
		case "get_messages":
			return Event{Kind: Replay, Past: replay(r.Data.Messages)}, true
		}
	}
	return Event{}, false
}

// tail keeps the end of what is written to it.
type tail struct {
	mu  sync.Mutex
	max int
	b   []byte
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.b = append(t.b, p...)
	if d := len(t.b) - t.max; d > 0 {
		t.b = append([]byte(nil), t.b[d:]...)
	}
	return len(p), nil
}

func (t *tail) lastLines(n int) string {
	t.mu.Lock()
	defer t.mu.Unlock()
	lines := strings.Split(strings.TrimSpace(string(t.b)), "\n")
	return strings.TrimSpace(strings.Join(lines[max(0, len(lines)-n):], " "))
}
