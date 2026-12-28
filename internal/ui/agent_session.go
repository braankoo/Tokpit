package ui

import (
	"context"
	"fmt"
	"strings"
	"time"

	"charm.land/bubbles/v2/key"
	"charm.land/bubbles/v2/textarea"
	"charm.land/bubbles/v2/viewport"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/state"
)

// agentConn is a running agent; agent.Conn and the demo's fake satisfy it.
type agentConn interface {
	Events() <-chan agent.Event
	Prompt(text string) error
	Abort() error
	Answer(id string, ok bool) error
	Close()
}

type itemKind int

const (
	itemUser itemKind = iota
	itemText
	itemThinking
	itemTool
	itemNote
	itemError
	itemSummary
)

// agentItem is one entry of the transcript.
type agentItem struct {
	kind itemKind
	text string
	n    int // thinking: tokens so far
	tool agent.Tool
	done bool
}

// agentSession is the agent running inside Tokpit. There is one at a time.
type agentSession struct {
	id        string // of the saved conversation, "" until there is one
	created   time.Time
	file      string // where Pi keeps the session
	restoring bool   // the earlier part has not arrived yet

	ref     string
	runner  string
	dir     string
	ctx     int
	conn    agentConn
	cleanup func(ctx context.Context) error

	items   []agentItem
	vp      viewport.Model
	ta      textarea.Model
	w, h    int
	working bool
	ending  bool

	asks    []agent.Event   // tool calls waiting for an answer
	askedAt time.Time       // when the first of them could last be mistyped
	always  map[string]bool // tools allowed for the whole session

	// The current run, from a message to when the agent is done.
	startedAt   time.Time
	calls       int
	read, wrote int
	liveTokens  int       // of the model call being written
	firstAt     time.Time // when its first token came
	writeTime   time.Duration
	use         contextUse
	counted     bool   // use holds a finished call; the next one adds to it
	crash       string // why Pi ended by itself
}

type agentEventMsg struct {
	s  *agentSession
	ev agent.Event
	ok bool
}

type agentEndedMsg struct {
	s   *agentSession
	err error
}

// askGuard is how long typing must pause before a key can answer a
// question, so a question that pops up mid-word is not answered by it.
const askGuard = 700 * time.Millisecond

func newAgentSession(ref, runner string, s agent.Session, conn agentConn, cleanup func(context.Context) error) *agentSession {
	ta := textarea.New()
	ta.Placeholder = "What should the agent do?  (/end closes it)"
	ta.ShowLineNumbers = false
	ta.CharLimit = 0
	ta.SetHeight(inputHeight)
	ta.KeyMap.InsertNewline = key.NewBinding(key.WithKeys("ctrl+j", "shift+enter"))
	return &agentSession{ref: ref, runner: runner, dir: s.Dir, ctx: s.Ctx, conn: conn, cleanup: cleanup,
		ta: ta, vp: viewport.New(), always: map[string]bool{}, use: contextUse{limit: s.Ctx, newLabel: "new"}}
}

// next waits for the agent's next event.
func (s *agentSession) next() tea.Cmd {
	ch := s.conn.Events()
	return func() tea.Msg {
		ev, ok := <-ch
		return agentEventMsg{s, ev, ok}
	}
}

// roll makes everything so far the earlier part of the context.
func (s *agentSession) roll() {
	if s.counted {
		s.use.earlier, s.use.message, s.use.reply, s.counted = s.use.total(), 0, 0, false
	}
}

func (s *agentSession) add(it agentItem) { s.items = append(s.items, it) }

// last returns the last entry if it is of the given kind.
func (s *agentSession) last(k itemKind) *agentItem {
	if n := len(s.items); n > 0 && s.items[n-1].kind == k {
		return &s.items[n-1]
	}
	return nil
}

// tool finds a tool call's entry.
func (s *agentSession) tool(id string) *agentItem {
	for i := len(s.items) - 1; i >= 0; i-- {
		if s.items[i].kind == itemTool && s.items[i].tool.ID == id {
			return &s.items[i]
		}
	}
	return nil
}

// write adds a piece of text to the current entry of its kind.
func (s *agentSession) write(k itemKind, delta string, now time.Time) {
	it := s.last(k)
	if it == nil || it.done {
		if strings.TrimSpace(delta) == "" {
			return
		}
		s.add(agentItem{kind: k})
		it = s.last(k)
	}
	s.roll()
	it.text += delta
	it.n++
	if s.liveTokens == 0 {
		s.firstAt = now
	}
	s.liveTokens++
	s.use.reply, s.use.approx = s.liveTokens, true
}

// handle applies one event; the returned function, if any, talks to Pi.
func (s *agentSession) handle(ev agent.Event, now time.Time) func() error {
	switch ev.Kind {
	case agent.Text:
		if t := s.last(itemThinking); t != nil {
			t.done = true
		}
		s.write(itemText, ev.Delta, now)

	case agent.Thinking:
		s.write(itemThinking, ev.Delta, now)

	case agent.MessageEnd:
		if n := len(s.items); n > 0 {
			s.items[n-1].done = s.items[n-1].kind != itemTool
		}
		if ev.Err != "" {
			s.add(agentItem{kind: itemError, text: ev.Err})
		}
		if s.liveTokens > 1 {
			s.writeTime += now.Sub(s.firstAt)
		}
		if prompt := ev.Usage.Input + ev.Usage.Cached; prompt > 0 {
			s.roll()
			before := min(s.use.earlier, prompt)
			s.use.earlier, s.use.message, s.use.reply = before, prompt-before, ev.Usage.Output
			s.use.history = append(s.use.history, s.use.total())
			s.use.approx, s.counted = false, true
			s.calls++
			s.read += prompt
			s.wrote += ev.Usage.Output
		}
		s.liveTokens = 0

	case agent.ToolStart:
		if t := s.last(itemThinking); t != nil {
			t.done = true
		}
		s.add(agentItem{kind: itemTool, tool: ev.Tool})

	case agent.ToolUpdate, agent.ToolEnd:
		it := s.tool(ev.Tool.ID)
		if it == nil {
			s.add(agentItem{kind: itemTool, tool: ev.Tool})
			it = &s.items[len(s.items)-1]
		}
		it.tool.Output = ev.Tool.Output
		if ev.Kind == agent.ToolEnd {
			it.tool.Diff, it.tool.Failed, it.done = ev.Tool.Diff, ev.Tool.Failed, true
			s.roll()
			s.use.message += estimateTokens(ev.Tool.Output)
			s.use.approx = true
		}

	case agent.Approve:
		if s.always[ev.Tool.Name] && !ev.Tool.Outside {
			return func() error { return s.conn.Answer(ev.ID, true) }
		}
		s.asks = append(s.asks, ev)
		if len(s.asks) == 1 {
			s.askedAt = now
		}

	case agent.Opened:
		s.file = ev.ID

	case agent.Replay:
		s.replayPast(ev.Past, now)
		s.restoring = false

	case agent.Notice:
		s.add(agentItem{kind: itemNote, text: ev.Delta})

	case agent.Failed:
		s.add(agentItem{kind: itemError, text: ev.Err})
		if s.calls == 0 && s.liveTokens == 0 {
			s.working = false
		}

	case agent.Settled:
		if s.working {
			s.add(agentItem{kind: itemSummary, text: s.summary(now)})
		}
		s.working, s.asks, s.liveTokens = false, nil, 0

	case agent.Exited:
		s.working, s.asks = false, nil
		s.crash = ev.Err
	}
	return nil
}

func (s *agentSession) summary(now time.Time) string {
	calls := "1 step"
	if s.calls != 1 {
		calls = fmt.Sprintf("%d steps", s.calls)
	}
	out := fmt.Sprintf("%s · %s · read %s · wrote %s", now.Sub(s.startedAt).Round(time.Second), calls, tokens(s.read), tokens(s.wrote))
	if sec := s.writeTime.Seconds(); sec > 0 {
		out += fmt.Sprintf(" at %.1f tok/s", float64(s.wrote)/sec)
	}
	return state.RunnerName(s.runner) + " · " + out
}

func (s *agentSession) begin(text string, now time.Time) {
	s.add(agentItem{kind: itemUser, text: text})
	s.roll()
	s.use.message += estimateTokens(text)
	s.use.approx = true
	if s.working {
		return // it joins the current run
	}
	s.working, s.startedAt = true, now
	s.calls, s.read, s.wrote, s.liveTokens, s.writeTime = 0, 0, 0, 0, 0
}

// ─── Keys ──────────────────────────────────────────────────────────────────

// activeAgent is the session on screen with its input focused.
func (a *App) activeAgent() *agentSession {
	if a.focus != focusMain || !a.agentVisible() {
		return nil
	}
	return a.agent.sess
}

func (a *App) agentVisible() bool {
	s := a.agent.sess
	return s != nil && a.panel == pInstalled && a.currentTab() == "Agent" && a.selectedRef() == s.ref
}

// tell runs a call to Pi in the background; a failure shows in the status.
func tell(f func() error) tea.Cmd {
	if f == nil {
		return nil
	}
	return func() tea.Msg {
		if err := f(); err != nil {
			return statusMsg{text: "agent: " + err.Error(), err: true}
		}
		return nil
	}
}

func (a *App) agentKey(msg tea.KeyPressMsg) tea.Cmd {
	s := a.agent.sess
	k := msg.String()
	switch k {
	case "pgup", "pgdown":
		var cmd tea.Cmd
		s.vp, cmd = s.vp.Update(msg)
		return cmd
	case "ctrl+x":
		return a.endAgent()
	case "ctrl+r":
		return a.openHistory()
	case "esc":
		if s.working {
			a.setStatus("Stopping the agent…", false)
			return s.abort()
		}
		s.ta.Blur()
		a.focus = focusLeft
		return nil
	}
	if len(s.asks) > 0 {
		now := a.st.Now()
		if now.Sub(s.askedAt) < askGuard {
			s.askedAt = now
			return nil
		}
		return a.answerAsk(k)
	}
	if k == "enter" {
		text := strings.TrimSpace(s.ta.Value())
		switch {
		case text == "" || s.ending:
			return nil
		case text == "/end":
			return a.endAgent()
		}
		s.ta.Reset()
		s.begin(text, a.st.Now())
		s.refresh()
		a.saveAgent(s)
		return tell(func() error { return s.conn.Prompt(text) })
	}
	var cmd tea.Cmd
	s.ta, cmd = s.ta.Update(msg)
	return cmd
}

// abort stops the current work. Questions are refused first: Pi waits for
// them, and would not stop before they are answered.
func (s *agentSession) abort() tea.Cmd {
	asks := s.asks
	s.asks = nil
	s.refresh()
	return tell(func() error {
		for _, q := range asks {
			if err := s.conn.Answer(q.ID, false); err != nil {
				return err
			}
		}
		return s.conn.Abort()
	})
}

func (a *App) answerAsk(k string) tea.Cmd {
	s := a.agent.sess
	ask := s.asks[0]
	ok := false
	switch k {
	case "y":
		ok = true
	case "a":
		if ask.Tool.Outside {
			return nil
		}
		ok = true
		s.always[ask.Tool.Name] = true
	case "n":
	default:
		return nil
	}
	answered := []agent.Event{ask}
	s.asks = s.asks[1:]
	if k == "a" { // others of the same kind may be waiting
		var rest []agent.Event
		for _, q := range s.asks {
			if q.Tool.Name == ask.Tool.Name && !q.Tool.Outside {
				answered = append(answered, q)
			} else {
				rest = append(rest, q)
			}
		}
		s.asks = rest
	}
	s.askedAt = time.Time{}
	s.refresh()
	return tell(func() error {
		for _, q := range answered {
			if err := s.conn.Answer(q.ID, ok); err != nil {
				return err
			}
		}
		return nil
	})
}

func (a *App) updateAgentSession(msg tea.Msg) tea.Cmd {
	switch msg := msg.(type) {
	case agentEventMsg:
		s := msg.s
		if s != a.agent.sess || !msg.ok {
			return nil
		}
		f := s.handle(msg.ev, a.st.Now())
		s.refresh()
		switch msg.ev.Kind {
		case agent.MessageEnd, agent.ToolEnd, agent.Settled:
			a.saveAgent(s)
		}
		if len(s.asks) > 0 && msg.ev.Kind == agent.Approve && !a.agentVisible() {
			a.setStatus("The agent asks for permission: Models › "+s.ref+" › Agent", true)
		}
		if msg.ev.Kind == agent.Exited && !s.ending {
			return a.endAgent() // removes what was set up for it
		}
		return tea.Batch(tell(f), s.next())

	case agentEndedMsg:
		if msg.s != a.agent.sess {
			return nil
		}
		a.agent.sess, a.agent.busy, a.agent.ref = nil, false, ""
		switch {
		case msg.err != nil:
			a.setStatus("Could not remove the temporary model "+agentAlias+": "+msg.err.Error(), true)
		case msg.s.crash != "":
			a.setStatus(msg.s.crash, true)
		default:
			a.setStatus("The agent is closed", false)
		}
		return a.refresh()
	}
	return nil
}

// close ends the session's process and removes what was set up for it.
func (s *agentSession) close() error {
	s.conn.Close()
	if s.cleanup == nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	return s.cleanup(ctx)
}

func (a *App) endAgent() tea.Cmd {
	s := a.agent.sess
	if s == nil || s.ending {
		return nil
	}
	s.ending, s.asks = true, nil
	a.saveAgent(s)
	a.setStatus("Closing the agent…", false)
	return func() tea.Msg { return agentEndedMsg{s, s.close()} }
}

// quit leaves Tokpit, after ending the agent if one is open.
func (a *App) quit() tea.Cmd {
	s := a.agent.sess
	if c := a.compare; c != nil && c.running && !c.quit {
		c.quit = true
		c.stop()
		a.setStatus("Stopping the comparison and putting the models back… (q again quits at once)", false)
		return nil
	}
	if s == nil {
		a.saveUnfinished()
		a.quitting = true
		return tea.Quit
	}
	what := "The agent is open on " + s.ref + "."
	if s.working {
		what = "The agent is still working on " + s.ref + "."
	}
	a.dialog = &dialog{title: "Quit Tokpit?", lines: []string{what, "Quitting closes it."}, keys: []dialogKey{
		{key: "y", label: "close it and quit", run: func() tea.Cmd {
			s.ending = true
			a.saveAgent(s)
			a.saveUnfinished()
			a.setStatus("Closing the agent…", false)
			return func() tea.Msg {
				_ = s.close()
				return tea.Quit()
			}
		}},
		{key: "n", label: "stay"},
	}}
	return nil
}

// agentHolds says whether the open agent needs ref where it is, and tells
// the user so.
func (a *App) agentHolds(ref string) bool {
	if a.agent.ref != ref || ref == "" {
		return false
	}
	a.setStatus("The agent is using "+ref+". Close it first (ctrl+x in its tab).", true)
	return true
}

// ─── View ──────────────────────────────────────────────────────────────────

func (s *agentSession) resize(w, h int) {
	// header, status, graph, input, and the question when there is one
	vh := max(1, h-inputHeight-2-graphHeight(h))
	if s.w == w && s.h == h {
		return
	}
	s.w, s.h = w, h
	s.ta.SetWidth(w)
	s.vp.SetWidth(w)
	s.vp.SetHeight(vh)
	s.refresh()
}

func (s *agentSession) refresh() {
	atBottom := s.vp.AtBottom()
	w := max(10, s.w-1)
	text := lipgloss.NewStyle().Width(w)
	var b strings.Builder
	if len(s.items) == 0 {
		b.WriteString(sDim.Render(wrap("The agent is ready in "+s.dir+". It reads files there freely and asks before it changes a file or runs a command.", w)))
	}
	for i, it := range s.items {
		switch it.kind {
		case itemUser:
			b.WriteString(sTitle.Render("you") + "\n" + text.Render(it.text) + "\n\n")
		case itemText:
			b.WriteString(text.Render(strings.TrimSpace(it.text)) + "\n\n")
		case itemThinking:
			if it.done || i < len(s.items)-1 {
				b.WriteString(sDim.Render(fmt.Sprintf("thought for about %s", tokens(it.n))) + "\n\n")
				continue
			}
			lines := strings.Split(wrap(strings.TrimSpace(it.text), w), "\n")
			b.WriteString(sDim.Italic(true).Render(strings.Join(lines[max(0, len(lines)-4):], "\n")) + "\n\n")
		case itemTool:
			b.WriteString(toolView(it, w) + "\n")
		case itemNote:
			b.WriteString(sWarn.Render(wrap(it.text, w)) + "\n\n")
		case itemError:
			b.WriteString(sBad.Render(wrap("Error: "+it.text, w)) + "\n\n")
		case itemSummary:
			b.WriteString(sDim.Render(wrap(it.text, w)) + "\n\n")
		}
	}
	s.vp.SetContent(strings.TrimRight(b.String(), "\n"))
	if atBottom {
		s.vp.GotoBottom()
	}
}

// toolTarget is what a tool call acts on, on one line.
func toolTarget(t agent.Tool) string {
	for _, k := range []string{"command", "path", "pattern", "question", "url", "query"} {
		if v, ok := t.Input[k].(string); ok && v != "" {
			return strings.Join(strings.Fields(clean(v)), " ")
		}
	}
	return ""
}

// clean removes control characters, which a file or command could use to
// redraw the terminal and so disguise what is being asked.
func clean(s string) string {
	s = strings.ReplaceAll(ansiStrip(s), "\t", "    ")
	return strings.Map(func(r rune) rune {
		switch {
		case r == '\n':
			return r
		case r < 0x20 || r >= 0x7f && r < 0xa0,
			r >= 0x202a && r <= 0x202e, r >= 0x2066 && r <= 0x2069: // direction overrides
			return -1
		}
		return r
	}, s)
}

var toolVerb = map[string]string{"bash": "run"}

func toolName(t agent.Tool) string {
	if v := toolVerb[t.Name]; v != "" {
		return v
	}
	return clean(t.Name)
}

func toolPlural(t agent.Tool) string {
	switch t.Name {
	case "bash":
		return "commands"
	case "edit":
		return "edits"
	case "write":
		return "file writes"
	}
	return toolName(t)
}

func toolView(it agentItem, w int) string {
	mark := sWarn.Render("▸")
	switch {
	case it.done && it.tool.Failed:
		mark = sBad.Render("✘")
	case it.done:
		mark = sGood.Render("✔")
	}
	var b strings.Builder
	b.WriteString(truncate(mark+" "+sBold.Render(toolName(it.tool))+" "+toolTarget(it.tool), w) + "\n")
	switch {
	case it.tool.Diff != "":
		b.WriteString(diffView(it.tool.Diff, w, 12))
	case it.tool.Name == "bash" || it.tool.Failed:
		out := strings.Split(strings.TrimSpace(clean(it.tool.Output)), "\n")
		const keep = 6
		if n := len(out) - keep; n > 0 {
			b.WriteString(sDim.Render(fmt.Sprintf("  … %d lines before", n)) + "\n")
			out = out[n:]
		}
		for _, l := range out {
			if l != "" {
				b.WriteString(sDim.Render(truncate("  "+l, w)) + "\n")
			}
		}
	}
	return b.String()
}

// diffView renders at most n lines of Pi's diff ("+12 text", "-12 text").
func diffView(diff string, w, n int) string {
	lines := strings.Split(strings.TrimRight(clean(diff), "\n"), "\n")
	var b strings.Builder
	for i, l := range lines {
		if i == n {
			b.WriteString(sDim.Render(fmt.Sprintf("  … %d more lines", len(lines)-n)) + "\n")
			break
		}
		st := sDim
		switch {
		case strings.HasPrefix(l, "+"):
			st = sGood
		case strings.HasPrefix(l, "-"):
			st = sBad
		}
		b.WriteString(st.Render(truncate("  "+l, w)) + "\n")
	}
	return b.String()
}

// askView shows the tool call waiting for an answer, in full where it fits.
func (s *agentSession) askView(w, maxLines int) string {
	ask := s.asks[0].Tool
	title := map[string]string{"bash": "Run this command?", "edit": "Change this file?", "write": "Write this file?",
		"question": "A Pi extension asks:"}[ask.Name]
	if title == "" {
		title = "Allow " + toolName(ask) + "?"
	}
	if ask.Outside && ask.Name != "question" {
		title += " It is outside the folder."
	}
	var body []string
	add := func(st lipgloss.Style, text string) {
		for _, l := range strings.Split(strings.TrimRight(clean(text), "\n"), "\n") {
			for _, part := range strings.Split(wrap(l, w-2), "\n") {
				body = append(body, st.Render("  "+strings.TrimRight(part, " ")))
			}
		}
	}
	str := func(v any) string { s, _ := v.(string); return s }
	switch ask.Name {
	case "bash":
		add(sBold, str(ask.Input["command"]))
	case "edit":
		add(sBold, str(ask.Input["path"]))
		edits, _ := ask.Input["edits"].([]any)
		for _, e := range edits {
			m, _ := e.(map[string]any)
			add(sBad, prefixLines("- ", str(m["oldText"])))
			add(sGood, prefixLines("+ ", str(m["newText"])))
		}
		if len(edits) == 0 {
			add(sDim, fmt.Sprint(ask.Input))
		}
	case "write":
		add(sBold, str(ask.Input["path"]))
		add(sGood, prefixLines("+ ", str(ask.Input["content"])))
	default:
		if t := toolTarget(ask); t != "" {
			add(sBold, t)
		} else {
			add(sDim, fmt.Sprint(ask.Input))
		}
	}
	if room := max(1, maxLines-2); len(body) > room {
		hidden := len(body) - room + 1
		body = append(body[:room-1], sWarn.Render(fmt.Sprintf("  … %d more lines not shown", hidden)))
	}
	keys := sBold.Render("[y]") + " yes  " + sBold.Render("[n]") + " no"
	if !ask.Outside {
		keys += "  " + sBold.Render("[a]") + " always allow " + toolPlural(ask) + " here"
	}
	return sWarn.Bold(true).Render(truncate("? "+title, w)) + "\n" + strings.Join(body, "\n") + "\n" + truncate(keys, w)
}

func prefixLines(p, s string) string {
	return p + strings.ReplaceAll(strings.TrimRight(s, "\n"), "\n", "\n"+p)
}

func (a *App) agentSessionView(w, h int) string {
	s := a.agent.sess
	s.resize(w, h)
	head := sBold.Render("agent") + sDim.Render(" · "+s.ref+" in "+state.RunnerName(s.runner)+" · ") + s.dir
	if a.focus != focusMain {
		head += sDim.Render(" · enter to type")
	}
	head = truncate(head, w)

	use := s.use
	if typed := strings.TrimSpace(s.ta.Value()); typed != "" && !s.working && typed != "/end" {
		if s.counted {
			use.earlier, use.message, use.reply = use.total(), 0, 0
		}
		use.message += estimateTokens(typed)
		use.approx = true
	}
	graph := use.view(w, graphHeight(h) > 1)
	if len(s.asks) > 0 {
		// The question takes the place of the input and part of the text.
		room := h - 2 - graphHeight(h)
		ask := s.askView(w, max(4, room*2/3))
		vp := strings.Split(s.vp.View(), "\n")
		keep := max(0, room-lipgloss.Height(ask)-1)
		for len(vp) > keep && strings.TrimSpace(ansiStrip(vp[len(vp)-1])) == "" {
			vp = vp[:len(vp)-1] // empty rows go before text does
		}
		vp = vp[max(0, len(vp)-keep):]
		return head + "\n" + strings.Join(append(vp, "", ask, "", graph), "\n")
	}
	return head + "\n" + s.vp.View() + "\n" + truncate(a.agentStatus(s), w) + "\n" + graph + "\n" + s.ta.View()
}

func (a *App) agentStatus(s *agentSession) string {
	switch {
	case s.ending:
		return a.spinner.View() + sDim.Render(" closing…")
	case !s.working:
		return ""
	}
	took := a.st.Now().Sub(s.startedAt).Round(time.Second)
	what := "reading"
	if n := len(s.items); s.liveTokens > 0 {
		what = "writing · " + tokens(s.liveTokens)
		if s.last(itemThinking) != nil {
			what = "thinking · " + tokens(s.liveTokens)
		}
		if d := a.st.Now().Sub(s.firstAt).Seconds(); d > 0.5 {
			what += fmt.Sprintf(" · %.1f tok/s", float64(s.liveTokens)/d)
		}
	} else if n > 0 && s.items[n-1].kind == itemTool && !s.items[n-1].done {
		what = "running a tool"
	}
	return a.spinner.View() + sDim.Render(fmt.Sprintf(" %s · %s · esc stops", what, took))
}

// agentMemory is what the model needs at the agent's context.
func (a *App) agentMemory(ref string, c int) string {
	if mi := a.st.Info[ref]; mi != nil && mi.HasArch {
		return " · about " + fmtBytes(mi.Estimate(c, fit.KVF16).Total) + " of memory"
	}
	return ""
}
