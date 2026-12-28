package ui

import (
	"fmt"
	"strings"

	"charm.land/lipgloss/v2"

	"github.com/braankoo/Tokpit/internal/ollama"
)

// contextUse is how a conversation fills its context, in tokens.
type contextUse struct {
	earlier int // the conversation before the current turn
	message int // your latest message, or the one being typed
	reply   int // the latest reply, growing while it is written
	limit   int
	approx  bool // part of it is estimated from the text length
	history []int
	// newLabel names the message part; "you" if empty.
	newLabel string
}

func (u contextUse) total() int { return u.earlier + u.message + u.reply }

// estimateTokens guesses from the length: about four bytes per token.
func estimateTokens(s string) int { return (len(s) + 3) / 4 }

// contextUse adds up the conversation. Finished replies carry the runner's
// own counts; what came after them is estimated until the next one does.
func (s *chatSession) contextUse() contextUse {
	u := contextUse{limit: s.numCtx}
	used := 0
	add := func(message, reply int) {
		u.earlier, u.message, u.reply = used, message, reply
		used += message + reply
	}
	pending := 0 // estimated size of a message without a reply yet
	for i, m := range s.msgs {
		if m.Role == "user" {
			pending = estimateTokens(m.Content)
			continue
		}
		st := s.stats[i]
		switch {
		case st != nil && !st.partial:
			prompt := st.read + st.cached
			// The prompt can be smaller than what was used before:
			// thinking is not sent back, and old messages may be dropped.
			used = min(used, prompt)
			add(prompt-used, st.wrote)
			u.approx = false
		case s.streaming && i == len(s.msgs)-1 && s.live.PromptEvalCount > 0:
			prompt := s.live.PromptEvalCount + s.live.CachedCount
			used = min(used, prompt)
			add(prompt-used, s.live.EvalCount)
			u.approx = false
		default: // being written, stopped or failed
			wrote := replyTokens(m)
			if s.streaming && i == len(s.msgs)-1 {
				wrote = s.live.EvalCount
			} else if st != nil {
				wrote = st.wrote
			}
			add(pending, wrote)
			u.approx = true
		}
		pending = 0
		u.history = append(u.history, used)
	}
	if typed := strings.TrimSpace(s.ta.Value()); typed != "" && !strings.HasPrefix(typed, "/") {
		add(estimateTokens(typed), 0)
		u.approx = true
	}
	return u
}

func replyTokens(m ollama.Message) int { return estimateTokens(m.Content + m.Thinking) }

// view draws the bar, and below it the legend with the growth per reply.
func (u contextUse) view(w int, legend bool) string {
	if u.limit <= 0 {
		return ""
	}
	pct := u.total() * 100 / u.limit
	st := sGood
	switch {
	case pct >= 90:
		st = sBad
	case pct >= 70:
		st = sWarn
	}
	approx := ""
	if u.approx {
		approx = "~"
	}
	right := fmt.Sprintf(" %s%d / %s ", approx, u.total(), fmtCtx(u.limit)) + st.Bold(true).Render(fmt.Sprintf("%d%%", pct))
	left := sDim.Render("Context ")
	barW := w - lipgloss.Width(left) - lipgloss.Width(right)
	if barW < 6 {
		return truncate(left+right, w)
	}
	line := left + segments(barW, u.limit, []int{u.earlier, u.message, u.reply},
		[]lipgloss.Style{sEarlier, sTitle, sGood}) + right
	if !legend {
		return line
	}

	who := u.newLabel
	if who == "" {
		who = "you"
	}
	keys := sEarlier.Render("█") + sDim.Render(fmt.Sprintf(" earlier %d  ", u.earlier)) +
		sTitle.Render("█") + sDim.Render(fmt.Sprintf(" %s %d  ", who, u.message)) +
		sGood.Render("█") + sDim.Render(fmt.Sprintf(" reply %d", u.reply))
	if n := len(u.history); n > 1 {
		grow := sDim.Render("growth ") + growth(u.history[max(0, n-20):], u.limit)
		if lipgloss.Width(keys)+lipgloss.Width(grow)+2 <= w {
			keys = twoCols(keys, grow, w)
		}
	}
	return line + "\n" + truncate(keys, w)
}

// segments draws counts on a bar of w cells standing for limit. Anything
// above zero gets at least one cell, so a short chat is visible too.
func segments(w, limit int, counts []int, styles []lipgloss.Style) string {
	var b strings.Builder
	left := w
	for i, n := range counts {
		if n <= 0 || left == 0 {
			continue
		}
		cells := min(left, max(1, (n*w+limit/2)/limit))
		b.WriteString(styles[i].Render(strings.Repeat("█", cells)))
		left -= cells
	}
	return b.String() + sDim.Render(strings.Repeat("░", left))
}

// growth is one column per reply: how full the context was after it. The
// scale is the fullest point, so growth shows long before the limit does;
// the colour tells how close the limit is.
func growth(history []int, limit int) string {
	blocks := []rune("▁▂▃▄▅▆▇█")
	top := 1
	for _, n := range history {
		top = max(top, n)
	}
	var b strings.Builder
	for _, n := range history {
		st := sGood
		switch {
		case n*10 >= limit*9:
			st = sBad
		case n*10 >= limit*7:
			st = sWarn
		}
		b.WriteString(st.Render(string(blocks[min(len(blocks)-1, n*len(blocks)/(top+1))])))
	}
	return b.String()
}
