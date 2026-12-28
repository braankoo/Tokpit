package ui

import (
	"strings"
	"testing"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/braankoo/Tokpit/internal/ollama"
)

func chatWith(numCtx int, stats ...*replyStats) *chatSession {
	s := newChatSession("m", numCtx)
	s.stats = map[int]*replyStats{}
	for _, st := range stats {
		s.msgs = append(s.msgs, ollama.Message{Role: "user", Content: "12345678"}, ollama.Message{Role: "assistant"})
		s.stats[len(s.msgs)-1] = st
	}
	return s
}

func TestContextUse(t *testing.T) {
	// Second prompt: 60 tokens in all, whether the runner reused some or not.
	s := chatWith(1000, &replyStats{read: 20, wrote: 30}, &replyStats{read: 15, cached: 45, wrote: 40})
	u := s.contextUse()
	if u.earlier != 50 || u.message != 10 || u.reply != 40 || u.total() != 100 || u.approx {
		t.Errorf("%+v", u)
	}
	if len(u.history) != 2 || u.history[0] != 50 || u.history[1] != 100 {
		t.Errorf("history %v", u.history)
	}

	s.ta.SetValue("twelve chars") // typing shows up before it is sent
	if u := s.contextUse(); u.total() != 103 || u.message != 3 || !u.approx {
		t.Errorf("typing: %+v", u)
	}
	s.ta.SetValue("/clear")
	if u := s.contextUse(); u.total() != 100 {
		t.Errorf("a command is not context: %+v", u)
	}

	// Thinking dropped from the history makes the prompt smaller.
	s = chatWith(1000, &replyStats{read: 20, wrote: 300}, &replyStats{read: 60, wrote: 10})
	if u := s.contextUse(); u.total() != 70 || u.message < 0 {
		t.Errorf("shrinking: %+v", u)
	}

	// While Ollama writes, only its chunks are known.
	s = chatWith(1000, &replyStats{read: 20, wrote: 30}, nil)
	s.streaming, s.live.EvalCount = true, 7
	if u := s.contextUse(); u.earlier != 50 || u.message != 2 || u.reply != 7 || !u.approx {
		t.Errorf("streaming: %+v", u)
	}
}

func TestContextGraphFits(t *testing.T) {
	for _, w := range []int{12, 30, 42, 90} {
		for _, wrote := range []int{0, 1, 500, 5000} { // empty to overfull
			u := chatWith(1000, &replyStats{read: 20, wrote: 30}, &replyStats{read: 60, wrote: wrote}).contextUse()
			for _, l := range strings.Split(u.view(w, true), "\n") {
				if n := lipgloss.Width(l); n > w {
					t.Errorf("w=%d wrote=%d: %d wide: %q", w, wrote, n, ansi.Strip(l))
				}
			}
		}
	}
	if b := ansi.Strip(segments(10, 100000, []int{5, 5, 5}, []lipgloss.Style{sDim, sDim, sDim})); b != "███░░░░░░░" {
		t.Errorf("small parts should stay visible: %q", b)
	}
}
