package ui

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"charm.land/bubbles/v2/key"
	"charm.land/bubbles/v2/textarea"
	"charm.land/bubbles/v2/viewport"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
)

type chatChunkMsg struct {
	ch chan tea.Msg
	c  ollama.ChatChunk
}

type chatDoneMsg struct {
	ch  chan tea.Msg
	err error
}

// chatSession is one conversation; each installed model keeps its own.
type chatSession struct {
	id      string // of the saved conversation, "" until there is one
	created time.Time
	model   string
	numCtx  int
	checked bool   // memory was checked for numCtx
	loaded  bool   // the model was in memory with numCtx when the chat opened
	runner  string // what answers, set with each message
	msgs    []ollama.Message
	vp      viewport.Model
	ta      textarea.Model
	w, h    int

	streaming    bool
	waitingFirst bool
	stopped      bool
	sentAt       time.Time
	cancel       context.CancelFunc
	ch           chan tea.Msg
	firstAt      time.Time           // when the first token arrived
	live         ollama.ChatChunk    // counts so far
	stats        map[int]*replyStats // by index in msgs
	err          error
}

const inputHeight = 3

func newChatSession(model string, numCtx int) *chatSession {
	ta := textarea.New()
	ta.Placeholder = "Message " + model + "  (/clear starts a new chat)"
	ta.ShowLineNumbers = false
	ta.CharLimit = 0
	ta.SetHeight(inputHeight)
	ta.KeyMap.InsertNewline = key.NewBinding(key.WithKeys("ctrl+j", "shift+enter"))
	return &chatSession{model: model, numCtx: numCtx, ta: ta, vp: viewport.New()}
}

// graphHeight is the rows the context graph takes in a panel h high: the
// bar, and its legend where there is room.
func graphHeight(h int) int {
	if h >= 18 {
		return 2
	}
	return 1
}

// resize fits the session into w×h cells: header, transcript, status,
// context graph, input.
func (s *chatSession) resize(w, h int) {
	if s.w == w && s.h == h {
		return
	}
	s.w, s.h = w, h
	s.ta.SetWidth(w)
	s.vp.SetWidth(w)
	s.vp.SetHeight(max(1, h-inputHeight-2-graphHeight(h)))
	s.refresh()
}

func (s *chatSession) stop() {
	if s.cancel != nil {
		s.cancel()
	}
	if s.streaming {
		s.stopped = true
		if s.live.EvalCount > 0 {
			s.stats[len(s.msgs)-1] = &replyStats{runner: s.runner, wrote: s.live.EvalCount,
				writeSpeed: s.live.TokensPerSecond(), partial: true}
		}
	}
	s.streaming, s.waitingFirst, s.ch = false, false, nil
	s.refresh()
}

func (s *chatSession) refresh() {
	atBottom := s.vp.AtBottom()
	w := max(10, s.w-1)
	wrapSt := lipgloss.NewStyle().Width(w)
	var b strings.Builder
	if len(s.msgs) == 0 {
		intro := fmt.Sprintf("Context %s tokens. The first message loads the model, which can take a while.", fmtCtx(s.numCtx))
		if s.loaded {
			intro = fmt.Sprintf("The model is in memory with a %s context, so replies start right away.", fmtCtx(s.numCtx))
		}
		b.WriteString(sDim.Render(wrap(intro+" Chats are saved by themselves; ctrl+r opens the earlier ones.", w)))
	}
	for i, m := range s.msgs {
		if m.Role == "user" {
			b.WriteString(sTitle.Render("you") + "\n" + wrapSt.Render(m.Content) + "\n\n")
			continue
		}
		b.WriteString(sGood.Bold(true).Render(s.model) + "\n")
		if m.Thinking != "" {
			b.WriteString(sDim.Italic(true).Width(w).Render(strings.TrimSpace(m.Thinking)) + "\n\n")
		}
		b.WriteString(wrapSt.Render(m.Content))
		if i == len(s.msgs)-1 {
			if s.stopped {
				b.WriteString(sDim.Render(" [stopped]"))
			}
			if s.err != nil {
				b.WriteString("\n" + sBad.Render("Error: "+s.err.Error()))
			}
		}
		if st := s.stats[i]; st != nil {
			b.WriteString("\n" + st.lines(w))
		}
		b.WriteString("\n\n")
	}
	s.vp.SetContent(b.String())
	if atBottom || s.streaming {
		s.vp.GotoBottom()
	}
}

// stopChat ends the reply being written and keeps what there is of it.
func (a *App) stopChat(s *chatSession) {
	s.stop()
	a.saveChat(s)
}

// chatFor returns the session of an installed model, creating it.
func (a *App) chatFor(ref string) *chatSession {
	if ref == "" || !a.st.IsInstalled(ref) {
		return nil
	}
	s, ok := a.chats[ref]
	if !ok {
		s = newChatSession(ref, a.selectedCtx(ref))
		a.chats[ref] = s
	}
	return s
}

// activeChat is the session receiving keys, if the chat input has focus.
func (a *App) activeChat() *chatSession {
	if a.focus != focusMain || a.panel != pInstalled || a.currentTab() != "Chat" {
		return nil
	}
	return a.chatFor(a.selectedRef())
}

// visibleChat is the session on screen, focused or not.
func (a *App) visibleChat() *chatSession {
	if a.panel != pInstalled || a.currentTab() != "Chat" {
		return nil
	}
	return a.chats[a.selectedRef()]
}

// loadedRef is the model in memory, most recently used first.
func (a *App) loadedRef() string {
	var best string
	var exp time.Time
	for _, r := range a.st.Running {
		if best == "" || r.ExpiresAt.After(exp) {
			best, exp = r.Name, r.ExpiresAt
		}
	}
	return best
}

// openChat opens the chat with ref from anywhere: an ongoing conversation
// as it is, a loaded model with the context it is loaded with (so Ollama
// does not reload it), otherwise with the chosen context.
func (a *App) openChat(ref string) tea.Cmd {
	if s, ok := a.chats[ref]; ok && (s.checked || len(s.msgs) > 0) {
		a.focusInstalled(ref)
		return a.openTab("Chat")
	}
	if r, ok := a.st.Loaded(ref); ok && r.ContextLength > 0 {
		return a.startChat(ref, r.ContextLength)
	}
	return a.startChat(ref, a.selectedCtx(ref))
}

// startChat checks memory and opens the Chat tab with numCtx.
func (a *App) startChat(ref string, numCtx int) tea.Cmd {
	if !a.requireRunner(ref) {
		return nil
	}
	if !a.st.IsInstalled(ref) {
		a.setStatus(ref+" is not installed", true)
		return nil
	}
	return a.withMemoryCheck(ref, numCtx, "run", func(c int) tea.Cmd {
		a.rememberCtx(ref, c)
		s := a.chatFor(ref)
		s.numCtx, s.checked = c, true
		r, ok := a.st.LoadedIn(ref, a.st.RunnerFor(ref))
		s.loaded = ok && r.ContextLength == c
		s.refresh()
		a.focusInstalled(ref)
		return a.openTab("Chat")
	})
}

// focusInstalled selects ref in the Installed panel.
func (a *App) focusInstalled(ref string) {
	a.panel = pInstalled
	a.filter[pInstalled] = ""
	for i, name := range a.installedItems() {
		if name == ref {
			a.cursor[pInstalled] = i
		}
	}
}

func (a *App) chatKey(msg tea.KeyPressMsg) tea.Cmd {
	s := a.activeChat()
	if s == nil {
		if msg.String() == "esc" {
			a.focus = focusLeft
		}
		return nil
	}
	switch msg.String() {
	case "esc":
		if s.streaming {
			a.stopChat(s)
			return a.chatEnded(s)
		}
		s.ta.Blur()
		a.focus = focusLeft
		return nil
	case "ctrl+r":
		return a.openHistory()
	case "pgup", "pgdown":
		var cmd tea.Cmd
		s.vp, cmd = s.vp.Update(msg)
		return cmd
	case "enter":
		if s.streaming {
			return nil
		}
		text := strings.TrimSpace(s.ta.Value())
		if text == "" {
			return nil
		}
		if text == "/clear" {
			s.ta.Reset()
			if len(s.msgs) > 0 {
				a.setStatus("New chat. The last one is saved; ctrl+r opens it.", false)
			}
			s.id, s.msgs, s.stats, s.err, s.stopped = "", nil, nil, nil, false
			s.refresh()
			return nil
		}
		if a.comparing() || !a.requireRunner(s.model) {
			return nil
		}
		send := func(c int) tea.Cmd {
			a.rememberCtx(s.model, c)
			s.numCtx, s.checked = c, true
			s.ta.Reset()
			s.msgs = append(s.msgs, ollama.Message{Role: "user", Content: text})
			return a.sendChat(s)
		}
		if a.agent.busy && a.agent.ref == s.model {
			a.setStatus("The agent is loading "+s.model+"; try again in a moment.", true)
			return nil
		}
		if as := a.agent.sess; as != nil && as.ref == s.model {
			// Share the agent's copy: another context would reload it.
			keep := a.selectedCtx(s.model)
			cmd := send(as.ctx)
			a.rememberCtx(s.model, keep)
			return cmd
		}
		if s.checked {
			return send(s.numCtx)
		}
		return a.withMemoryCheck(s.model, s.numCtx, "run", send)
	}
	var cmd tea.Cmd
	s.ta, cmd = s.ta.Update(msg)
	return cmd
}

func (a *App) sendChat(s *chatSession) tea.Cmd {
	// Earlier thinking is not sent back: it costs context, and models are
	// trained without it in the history.
	history := make([]ollama.Message, len(s.msgs))
	for i, m := range s.msgs {
		history[i] = ollama.Message{Role: m.Role, Content: m.Content}
	}
	s.msgs = append(s.msgs, ollama.Message{Role: "assistant"})

	ctx, cancel := context.WithCancel(context.Background())
	ch := make(chan tea.Msg, 64)
	s.cancel, s.ch = cancel, ch
	s.streaming, s.waitingFirst, s.stopped = true, true, false
	s.err, s.live, s.firstAt = nil, ollama.ChatChunk{}, time.Time{}
	if s.stats == nil {
		s.stats = map[int]*replyStats{}
	}
	s.runner = a.st.RunnerFor(s.model)
	s.sentAt = a.st.Now()
	s.refresh()
	a.saveChat(s)

	r, req := a.runnerForUse(s.model), ollama.ChatRequest{Model: s.model, Messages: history, NumCtx: s.numCtx}
	if as := a.agent.sess; as != nil && as.ref == s.model && as.runner == state.Ollama {
		r, req.Model = a.ol, agentAlias
	}
	go func() {
		send := func(m tea.Msg) {
			select {
			case ch <- m:
			case <-ctx.Done():
			}
		}
		err := r.Chat(ctx, req, func(c ollama.ChatChunk) { send(chatChunkMsg{ch, c}) })
		send(chatDoneMsg{ch, err})
	}()
	return waitFor(ch)
}

func (a *App) sessionFor(ch chan tea.Msg) *chatSession {
	for _, s := range a.chats {
		if s.ch == ch && ch != nil {
			return s
		}
	}
	return nil
}

func (a *App) updateChat(msg tea.Msg) tea.Cmd {
	switch msg := msg.(type) {
	case chatChunkMsg:
		s := a.sessionFor(msg.ch)
		if s == nil {
			return nil
		}
		last := &s.msgs[len(s.msgs)-1]
		last.Content += msg.c.Message.Content
		last.Thinking += msg.c.Message.Thinking
		if msg.c.Message.Content != "" || msg.c.Message.Thinking != "" {
			s.waitingFirst = false
			s.count(msg.c, a.st.Now())
		}
		if msg.c.Done {
			s.stats[len(s.msgs)-1] = a.statsOf(s, msg.c)
		}
		s.refresh()
		return waitFor(s.ch)

	case chatDoneMsg:
		s := a.sessionFor(msg.ch)
		if s == nil {
			return nil
		}
		s.streaming, s.waitingFirst, s.ch = false, false, nil
		s.checked = false // it may be unloaded before the next message
		if msg.err != nil && !errors.Is(msg.err, context.Canceled) {
			s.err = msg.err
		}
		s.refresh()
		a.saveChat(s)
		return tea.Batch(a.refresh(), a.chatEnded(s)) // the model is now loaded
	}
	return nil
}

// count updates the running totals. llama.cpp sends them with every chunk;
// for Ollama each chunk is taken as one token until its final numbers come.
func (s *chatSession) count(c ollama.ChatChunk, now time.Time) {
	if c.EvalCount > 0 {
		s.live = c
		return
	}
	if s.live.EvalCount == 0 {
		s.firstAt = now
	}
	s.live.EvalCount++
	s.live.EvalDuration = int64(now.Sub(s.firstAt))
}

func (a *App) chatTab(ref string, w, h int) string {
	if !a.st.IsInstalled(ref) {
		return sDim.Render("Install the model first (Catalog, i).")
	}
	s := a.chatFor(ref)
	s.resize(w, h)
	id := a.st.RunnerFor(ref)
	head := sBold.Render(ref) + sDim.Render(" · "+state.RunnerName(id)+" · context "+fmtCtx(s.numCtx))
	if l, ok := a.st.LoadedIn(ref, id); ok {
		head += sDim.Render(" · " + loadedSize(l) + " in memory")
	}
	if a.focus != focusMain {
		head += sDim.Render(" · enter to type")
	}
	return head + "\n" + s.vp.View() + "\n" + a.chatStatus(s) + "\n" +
		s.contextUse().view(w, graphHeight(h) > 1) + "\n" + s.ta.View()
}

func (a *App) chatStatus(s *chatSession) string {
	switch {
	case s.waitingFirst:
		return a.spinner.View() + sDim.Render(fmt.Sprintf(" loading the model and reading the prompt… %s",
			a.st.Now().Sub(s.sentAt).Round(time.Second)))
	case s.streaming:
		return a.spinner.View() + sDim.Render(" "+a.liveStats(s)+" · esc stops")
	}
	if st := s.stats[len(s.msgs)-1]; st != nil && s.numCtx > 0 && st.used()*10 >= s.numCtx*9 {
		if st.runner == state.LlamaCpp {
			return sWarn.Render("! near the context limit: llama.cpp will refuse longer chats · /clear starts over")
		}
		return sWarn.Render("! near the context limit: Ollama will drop old messages")
	}
	return ""
}

func (a *App) liveStats(s *chatSession) string {
	out := "writing · " + tokens(s.live.EvalCount)
	if v := s.live.TokensPerSecond(); v > 0 {
		out += fmt.Sprintf(" · %.1f tok/s", v)
	}
	if s.live.PromptEvalCount > 0 {
		out = "read " + tokens(s.live.PromptEvalCount) + " · " + out
	}
	return out
}
