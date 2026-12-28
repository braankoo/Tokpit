package ui

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/store"
)

// ─── Saving ────────────────────────────────────────────────────────────────

func toReply(r *replyStats) *store.Reply {
	if r == nil {
		return nil
	}
	return &store.Reply{Runner: r.runner, Read: r.read, Cached: r.cached, Wrote: r.wrote, ReadSpeed: r.readSpeed,
		WriteSpeed: r.writeSpeed, Partial: r.partial, NumCtx: r.numCtx, Memory: r.memory, UpperBound: r.upperBound}
}

func fromReply(r *store.Reply) *replyStats {
	return &replyStats{runner: r.Runner, read: r.Read, cached: r.Cached, wrote: r.Wrote, readSpeed: r.ReadSpeed,
		writeSpeed: r.WriteSpeed, partial: r.Partial, numCtx: r.NumCtx, memory: r.Memory, upperBound: r.UpperBound}
}

// saveChat writes the conversation to disk.
func (a *App) saveChat(s *chatSession) {
	if len(s.msgs) == 0 {
		return
	}
	now := a.st.Now()
	if s.id == "" {
		s.id, s.created = store.NewID(now), now
	}
	c := store.Conversation{ID: s.id, Kind: store.Chat, Model: s.model, NumCtx: s.numCtx, Created: s.created, Updated: now}
	for i, m := range s.msgs {
		if m.Role == "assistant" && m.Content == "" && m.Thinking == "" {
			continue // not answered yet, or failed
		}
		c.Messages = append(c.Messages, store.Message{Role: m.Role, Content: m.Content, Thinking: m.Thinking, Reply: toReply(s.stats[i])})
	}
	a.save(c)
}

// saveAgent writes what the agent was asked, did and said. Pi keeps the
// session itself; this is for finding, reading and resuming it.
func (a *App) saveAgent(s *agentSession) {
	var ms []store.Message
	asked := false
	for _, it := range s.items {
		switch it.kind {
		case itemUser:
			asked = true
			ms = append(ms, store.Message{Role: "user", Content: it.text})
		case itemText:
			ms = append(ms, store.Message{Role: "assistant", Content: strings.TrimSpace(it.text)})
		case itemTool:
			ms = append(ms, store.Message{Role: "tool", Content: toolName(it.tool) + " " + toolTarget(it.tool)})
		}
	}
	if !asked || s.file == "" || s.restoring {
		return
	}
	now := a.st.Now()
	if s.id == "" {
		s.id, s.created = store.NewID(now), now
	}
	a.save(store.Conversation{ID: s.id, Kind: store.Agent, Model: s.ref, NumCtx: s.ctx, Created: s.created, Updated: now,
		Messages: ms, Dir: s.dir, Session: s.file})
}

func (a *App) save(c store.Conversation) {
	if err := a.env.Store.Save(c); err != nil {
		a.setStatus("Could not save the conversation: "+err.Error(), true)
	}
}

// saveUnfinished keeps what is being written when Tokpit closes.
func (a *App) saveUnfinished() {
	for _, s := range a.chats {
		if s.streaming {
			s.stop()
			a.saveChat(s)
		}
	}
}

// ─── The list ──────────────────────────────────────────────────────────────

type historyItem struct {
	store.Conversation
	text string // what the search looks in
}

// historyView lists saved conversations over the screen.
type historyView struct {
	all      []historyItem
	input    textinput.Model
	cursor   int
	rows     int  // visible, set when drawn
	deleting bool // waiting for y
}

func (a *App) openHistory() tea.Cmd {
	list, bad, err := a.env.Store.List()
	if err != nil {
		a.setStatus("Could not read the saved conversations: "+err.Error(), true)
		return nil
	}
	if bad > 0 {
		a.setStatus(fmt.Sprintf("%d saved conversations could not be read; their files were left alone", bad), true)
	}
	h := &historyView{input: textinput.New(), rows: 10}
	h.input.Prompt = "search "
	h.input.Placeholder = "any words from the conversation"
	for _, c := range list {
		var b strings.Builder
		b.WriteString(c.Model + "\n" + c.Dir)
		for _, m := range c.Messages {
			b.WriteString("\n" + m.Content)
		}
		h.all = append(h.all, historyItem{c, strings.ToLower(b.String())})
	}
	a.history = h
	return h.input.Focus()
}

// found are the conversations containing every word typed.
func (h *historyView) found() []historyItem {
	words := strings.Fields(strings.ToLower(h.input.Value()))
	var out []historyItem
	for _, it := range h.all {
		if !slices.ContainsFunc(words, func(w string) bool { return !strings.Contains(it.text, w) }) {
			out = append(out, it)
		}
	}
	return out
}

func (a *App) historyKey(msg tea.KeyPressMsg) tea.Cmd {
	h := a.history
	list := h.found()
	h.cursor = max(0, min(h.cursor, len(list)-1))
	key := msg.String()
	if h.deleting {
		h.deleting = false
		if key == "y" && len(list) > 0 {
			a.deleteConversation(list[h.cursor].Conversation)
		}
		return nil
	}
	switch key {
	case "esc", "ctrl+r":
		a.history = nil
		return nil
	case "up":
		h.cursor--
	case "down":
		h.cursor++
	case "pgup":
		h.cursor -= h.rows
	case "pgdown":
		h.cursor += h.rows
	case "enter":
		if len(list) == 0 {
			return nil
		}
		a.history = nil
		return a.resume(list[h.cursor].Conversation)
	case "ctrl+e":
		if len(list) > 0 {
			p, err := list[h.cursor].Export(a.env.ExportDir())
			if err != nil {
				a.setStatus("Could not export: "+err.Error(), true)
			} else {
				a.setStatus("Saved as "+p, false)
			}
		}
		return nil
	case "ctrl+d":
		h.deleting = len(list) > 0
		return nil
	default:
		var cmd tea.Cmd
		before := h.input.Value()
		h.input, cmd = h.input.Update(msg)
		if h.input.Value() != before {
			h.cursor = 0
		}
		return cmd
	}
	h.cursor = max(0, min(h.cursor, len(list)-1))
	return nil
}

func (a *App) deleteConversation(c store.Conversation) {
	for _, s := range a.chats {
		if s.id == c.ID {
			a.setStatus("That chat is open on "+s.model+". Start a new one there first (/clear).", true)
			return
		}
	}
	if s := a.agent.sess; s != nil && s.id == c.ID {
		a.setStatus("The agent has that conversation open. Close it first (ctrl+x in its tab).", true)
		return
	}
	if err := a.env.Store.Delete(c.ID); err != nil {
		a.setStatus("Could not delete: "+err.Error(), true)
		return
	}
	if c.Session != "" && strings.HasSuffix(c.Session, ".jsonl") && !a.env.Demo {
		if err := os.Remove(c.Session); err != nil && !os.IsNotExist(err) {
			a.setStatus("Deleted here, but not Pi's copy: "+err.Error(), true)
			return
		}
	}
	a.history.all = slices.DeleteFunc(a.history.all, func(it historyItem) bool { return it.ID == c.ID })
	a.setStatus("Deleted", false)
}

// resume opens a saved conversation with its model, or with the selected
// one if that is gone.
func (a *App) resume(c store.Conversation) tea.Cmd {
	ref := c.Model
	usable := a.st.IsInstalled
	if c.Kind == store.Agent {
		usable = a.canAgent
	}
	if !usable(ref) {
		if ref = a.installedAt(); !usable(ref) {
			a.setStatus(c.Model+" is not installed. Select a model that can take over in panel 3, then try again.", true)
			return nil
		}
		a.setStatus(c.Model+" is not installed; going on with "+ref, false)
	}
	if c.Kind == store.Agent {
		return a.resumeAgent(ref, c)
	}
	if old := a.chats[ref]; old != nil {
		if old.id == c.ID {
			a.focusInstalled(ref)
			return a.openTab("Chat")
		}
		if old.streaming {
			a.setStatus(ref+" is still writing a reply. Stop it with esc first.", true)
			return nil
		}
	}
	a.chats[ref] = a.restoreChat(ref, c)
	a.focusInstalled(ref)
	return a.openTab("Chat")
}

func (a *App) restoreChat(ref string, c store.Conversation) *chatSession {
	n := a.selectedCtx(ref)
	if l, ok := a.st.LoadedIn(ref, a.st.RunnerFor(ref)); ok && l.ContextLength > 0 {
		n = l.ContextLength
	}
	s := newChatSession(ref, n)
	s.id, s.created, s.stats = c.ID, c.Created, map[int]*replyStats{}
	for _, m := range c.Messages {
		s.msgs = append(s.msgs, ollama.Message{Role: m.Role, Content: m.Content, Thinking: m.Thinking})
		if m.Reply != nil {
			s.stats[len(s.msgs)-1] = fromReply(m.Reply)
		}
	}
	// A conversation that outgrew this context goes on with the one it had.
	if c.NumCtx > n && s.contextUse().total()*10 > n*7 {
		s.numCtx = c.NumCtx
	}
	s.refresh()
	return s
}

func (a *App) resumeAgent(ref string, c store.Conversation) tea.Cmd {
	if s := a.agent.sess; s != nil {
		if s.id == c.ID {
			a.focusInstalled(s.ref)
			return a.openTab("Agent")
		}
		a.setStatus("The agent is open with another conversation. Close it first (ctrl+x in its tab).", true)
		return nil
	}
	if a.agent.busy {
		a.setStatus("The agent is still starting; try again in a moment.", true)
		return nil
	}
	a.focusInstalled(ref)
	show := a.openTab("Agent")
	a.agent.resume = &c
	return tea.Batch(show, a.startAgentOn(ref, false))
}

// ─── View ──────────────────────────────────────────────────────────────────

// when is a short date: the time today, else the day.
func when(t, now time.Time) string {
	t, now = t.In(now.Location()), now.In(now.Location())
	switch {
	case t.Format("20060102") == now.Format("20060102"):
		return t.Format("15:04")
	case t.Year() == now.Year():
		return t.Format("2 Jan")
	}
	return t.Format("Jan 2006")
}

func (a *App) historyView(maxW, maxH int) string {
	h := a.history
	w := min(max(20, maxW-6), 100)
	list := h.found()
	h.cursor = max(0, min(h.cursor, len(list)-1))
	h.input.SetWidth(max(5, w-8))
	h.rows = max(1, maxH-11) // border, padding, title, search, preview, keys

	lines := []string{sHeading.Render("Conversations") + sDim.Render(fmt.Sprintf("  %d of %d", len(list), len(h.all))), h.input.View(), ""}
	start, end := window(len(list), h.cursor, h.rows)
	for i := start; i < end; i++ {
		it := list[i]
		mark, title := "  ", clean(it.Title())
		if i == h.cursor {
			mark, title = sTitle.Render("▌ "), sSelected.Render(title)
		}
		kind := "chat "
		if it.Kind == store.Agent {
			kind = "agent"
		}
		left := mark + sDim.Render(pad(when(it.Updated, a.st.Now()), 8)+" "+kind+" ")
		if w >= 60 {
			left += pad(truncate(clean(it.Model), 16), 17)
		}
		lines = append(lines, truncate(left+title, w))
	}
	switch {
	case len(h.all) == 0:
		lines = append(lines, sDim.Render(truncate("Nothing yet. Chats and agent work are saved here by themselves.", w)))
	case len(list) == 0:
		lines = append(lines, sDim.Render("No conversation has all these words."))
	}
	for i := end - start; i < min(h.rows, len(h.all)); i++ {
		lines = append(lines, "") // keep the height while searching
	}
	lines = append(lines, "")
	keys := "enter continue · ctrl+e export · ctrl+d delete · esc close"
	if len(list) > 0 {
		c := list[h.cursor]
		about := fmt.Sprintf("%s · %d messages", clean(c.Model), len(c.Messages))
		if c.Dir != "" {
			about += " · " + clean(c.Dir)
		}
		lines = append(lines, sDim.Render(truncate(about, w)))
		if h.deleting {
			keys = "Delete this conversation for good?  y delete · any other key keeps it"
		}
	}
	keys = truncate(keys, w)
	if h.deleting {
		lines = append(lines, sWarn.Render(keys))
	} else {
		lines = append(lines, sDim.Render(keys))
	}
	for i, l := range lines {
		lines[i] = pad(l, w)
	}
	return sBox.Render(strings.Join(lines, "\n"))
}

// replayPast shows what happened before the session was resumed.
func (s *agentSession) replayPast(past []agent.Event, now time.Time) {
	later := s.items // written while Pi was still reading its file
	calls, read, wrote, writeTime := s.calls, s.read, s.wrote, s.writeTime
	s.items = nil
	for _, ev := range past {
		switch ev.Kind {
		case agent.User:
			s.add(agentItem{kind: itemUser, text: ev.Delta})
			s.roll()
			s.use.message += estimateTokens(ev.Delta)
			continue
		case agent.MessageEnd:
			ev.Err = "" // it was dealt with back then
		}
		s.handle(ev, now)
		if it := s.last(itemThinking); ev.Kind == agent.Thinking && it != nil {
			it.n, it.done = estimateTokens(ev.Delta), true
		}
	}
	for i := range s.items {
		s.items[i].done = true // nothing of it is still running
	}
	if len(s.items) > 0 {
		s.add(agentItem{kind: itemSummary, text: "── continued " + now.Format("2 Jan 15:04") + " ──"})
	}
	s.items = append(s.items, later...)
	s.calls, s.read, s.wrote, s.writeTime, s.liveTokens = calls, read, wrote, writeTime, 0
}

// runnerSpeeds is what was measured for ref, e.g. "Ollama 12.3 tok/s".
func (a *App) runnerSpeeds(ref string) string {
	var out []string
	for _, id := range runnerOrder {
		if v, ok := a.env.Store.Speed(ref, id); ok {
			out = append(out, fmt.Sprintf("%s %.1f tok/s", state.RunnerName(id), v.Write))
		}
	}
	return strings.Join(out, " · ")
}
