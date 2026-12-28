package ui

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/install"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/store"
)

const (
	// agentAlias is a temporary Ollama model carrying the agent's context.
	// Ollama reloads a model with its small default context for clients of
	// its OpenAI API, whatever Tokpit loaded it with; an alias fixes that. It
	// shares the original's files.
	agentAlias = "tokpit-agent:latest"
	// Agents send their instructions, tools and files with every request.
	agentCtx    = 32768
	agentMinCtx = 16384
)

// agentState belongs to the Agent tab.
type agentState struct {
	pi      string // Pi's executable, "" if not installed
	busy    bool   // a session is being prepared or runs
	ref     string // the model it uses, "" if none
	full    bool   // Pi's own interface was asked for
	sess    *agentSession
	resume  *store.Conversation // what the next start goes on with
	waitFor *chatSession        // the agent starts when this reply ends
	editing bool                // the folder is being typed
	input   textinput.Model
}

// agentReadyMsg starts Pi once the model is ready.
type agentReadyMsg struct {
	session agent.Session
	cleanup func(ctx context.Context) error
	err     error
}

type agentDoneMsg struct {
	err     error
	cleanup func(ctx context.Context) error
}

type agentCleanMsg struct{ runErr, err error }

// canAgent reports whether ref is installed and can call tools.
func (a *App) canAgent(ref string) bool {
	mi := a.st.Info[ref]
	return mi != nil && mi.Tools && a.st.IsInstalled(ref)
}

// agentCtxFor is the context an agent session gets: the chosen one if it is
// large enough, else up to 32k as far as memory allows.
func (a *App) agentCtxFor(ref string) int {
	if c := a.selectedCtx(ref); c >= agentMinCtx {
		return c
	}
	// A copy already in llama.cpp with room enough can be shared as it is.
	if l, ok := a.st.LoadedIn(ref, state.LlamaCpp); ok && a.st.RunnerFor(ref) == state.LlamaCpp && l.ContextLength >= agentMinCtx {
		return l.ContextLength
	}
	c := agentCtx
	if mi := a.st.Info[ref]; mi != nil && mi.HasArch {
		if mi.Arch.TrainCtx > 0 {
			c = min(c, mi.Arch.TrainCtx)
		}
		if r := mi.Evaluate(a.st.ResourcesFor(ref)); r.Verdict == fit.Fits {
			c = min(c, max(r.MaxCtxNow/1024*1024, 4096))
		}
	}
	return c
}

// agentDir is the folder Pi works in: the last one used, else where Tokpit runs.
func (a *App) agentDir() string {
	if d := a.st.Config.AgentDir; d != "" {
		if a.env.Demo {
			return d
		}
		if fi, err := os.Stat(d); err == nil && fi.IsDir() {
			return d
		}
	}
	return a.env.WorkDir()
}

// startAgent opens the agent on the selected model: inside Tokpit, or with full
// in Pi's own interface.
func (a *App) startAgent(full bool) tea.Cmd {
	if s := a.agent.sess; s != nil {
		a.focusInstalled(s.ref)
		return a.openTab("Agent")
	}
	a.agent.resume = nil
	return a.startAgentOn(a.selectedRef(), full)
}

func (a *App) startAgentOn(ref string, full bool) tea.Cmd {
	switch {
	case !a.canAgent(ref) || a.agent.busy || a.comparing():
		return nil
	case a.agent.pi == "":
		return a.installAgent()
	case !a.requireRunner(ref):
		return nil
	}
	if s := a.chats[ref]; s != nil && s.streaming && !a.agentShares(ref) {
		a.dialog = &dialog{title: "A chat reply is being written", lines: []string{
			wrap("The agent needs "+ref+" with a larger context, so it has to be loaded again. That would cut the reply off.", 60),
		}, keys: []dialogKey{
			{key: "s", label: "stop the reply and start", run: func() tea.Cmd {
				a.stopChat(s)
				return a.startAgentOn(ref, full)
			}},
			{key: "w", label: "start when it ends", run: func() tea.Cmd {
				if !s.streaming { // it ended while the question was open
					return a.startAgentOn(ref, full)
				}
				a.agent.waitFor, a.agent.full = s, full
				a.setStatus("The agent starts when the reply ends", false)
				return nil
			}},
			{key: "n", label: "cancel"},
		}}
		return nil
	}
	return a.withMemoryCheck(ref, a.agentCtxFor(ref), "start", func(c int) tea.Cmd {
		a.agent.busy, a.agent.full, a.agent.ref = true, full, ref
		a.setStatus("Loading "+ref+" in "+state.RunnerName(a.st.RunnerFor(ref))+" with "+fmtCtx(c)+" context for Pi…", false)
		return a.prepareAgent(ref, c)
	})
}

// agentShares reports whether the agent can use ref as it is loaded now.
func (a *App) agentShares(ref string) bool {
	l, ok := a.st.LoadedIn(ref, state.LlamaCpp)
	return ok && a.st.RunnerFor(ref) == state.LlamaCpp && l.ContextLength == a.agentCtxFor(ref)
}

// chatEnded starts the agent that waited for the reply in s.
func (a *App) chatEnded(s *chatSession) tea.Cmd {
	if a.agent.waitFor != s || s == nil {
		return nil
	}
	a.agent.waitFor = nil
	return a.startAgentOn(s.model, a.agent.full)
}

// prepareAgent loads the model with numCtx and says where Pi finds it.
func (a *App) prepareAgent(ref string, numCtx int) tea.Cmd {
	s := agent.Session{Dir: a.agentDir(), Model: ref, Name: ref, Ctx: numCtx}
	if c := a.agent.resume; c != nil {
		s.Dir, s.Resume = c.Dir, c.Session
	}
	if a.st.RunnerFor(ref) == state.LlamaCpp {
		r, server := a.runnerForUse(ref), a.env.LlamaCppServer
		return func() tea.Msg {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()
			if err := r.Load(ctx, ref, numCtx); err != nil {
				return agentReadyMsg{err: err}
			}
			srv, ok := server()
			if !ok {
				return agentReadyMsg{err: fmt.Errorf("llama.cpp stopped after loading %s", ref)}
			}
			s.URL = srv.URL()
			return agentReadyMsg{session: s}
		}
	}

	ol := a.ol
	var holders []runnerAPI // free the model's own copy: the alias is another
	for _, l := range a.st.Running {
		if r := a.runner(l.Runner); l.Name == ref && r != nil {
			holders = append(holders, r)
		}
	}
	s.URL, s.Model = a.st.OllamaURL, agentAlias
	cleanup := func(ctx context.Context) error {
		if err := ol.Unload(ctx, agentAlias); err != nil {
			return err
		}
		return ol.Delete(ctx, agentAlias)
	}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		for _, h := range holders {
			if err := h.Unload(ctx, ref); err != nil {
				return agentReadyMsg{err: err}
			}
		}
		if err := ol.Create(ctx, agentAlias, ref, numCtx); err != nil {
			return agentReadyMsg{err: err}
		}
		if err := ol.Load(ctx, agentAlias, numCtx); err != nil {
			_ = cleanup(context.WithoutCancel(ctx))
			return agentReadyMsg{err: err}
		}
		return agentReadyMsg{session: s, cleanup: cleanup}
	}
}

func (a *App) updateAgent(msg tea.Msg) tea.Cmd {
	switch msg := msg.(type) {
	case agentReadyMsg:
		if msg.err != nil {
			a.agent.busy, a.agent.ref = false, ""
			a.setStatus("Could not start the agent: "+msg.err.Error(), true)
			return a.refresh()
		}
		if !a.agent.full {
			return a.openAgent(msg)
		}
		return a.env.RunAgent(a.agent.pi, msg.session, func(err error) tea.Msg {
			return agentDoneMsg{err: err, cleanup: msg.cleanup}
		})

	case agentDoneMsg:
		return func() tea.Msg {
			out := agentCleanMsg{runErr: msg.err}
			if msg.cleanup != nil {
				ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				defer cancel()
				out.err = msg.cleanup(ctx)
			}
			return out
		}

	case agentCleanMsg:
		a.agent.busy, a.agent.ref = false, ""
		switch {
		case msg.runErr != nil:
			a.setStatus("Pi ended with an error: "+msg.runErr.Error(), true)
		case msg.err != nil:
			a.setStatus("Could not remove the temporary model "+agentAlias+": "+msg.err.Error(), true)
		default:
			a.setStatus("Back from Pi", false)
		}
		return a.refresh()
	}
	return nil
}

// openAgent starts Pi inside Tokpit.
func (a *App) openAgent(msg agentReadyMsg) tea.Cmd {
	ref, past := a.agent.ref, a.agent.resume
	a.agent.resume = nil
	conn, err := a.env.StartAgent(a.agent.pi, msg.session)
	if err != nil {
		return func() tea.Msg { return agentDoneMsg{err: err, cleanup: msg.cleanup} }
	}
	s := newAgentSession(ref, a.st.RunnerFor(ref), msg.session, conn, msg.cleanup)
	if past != nil {
		s.id, s.created, s.file, s.restoring = past.ID, past.Created, past.Session, true
	}
	a.agent.sess, a.agent.busy = s, false
	a.setStatus("The agent is ready in "+msg.session.Dir, false)
	cmds := []tea.Cmd{s.next(), a.refresh()}
	if a.panel == pInstalled && a.selectedRef() == ref && a.currentTab() == "Agent" && a.focus == focusMain {
		cmds = append(cmds, s.ta.Focus())
	}
	return tea.Batch(cmds...)
}

func (a *App) installAgent() tea.Cmd {
	plan := install.PlanFor("pi", a.env.Machine(a.st.Sys))
	if plan.Blocked != "" {
		a.dialog = &dialog{title: "Install " + plan.Name, lines: []string{wrap(plan.Blocked, 60)},
			keys: []dialogKey{{key: "n", label: "close"}}}
		return nil
	}
	a.showRuntimePlan(plan, install.Asset{}, nil)
	return nil
}

// ─── Folder ────────────────────────────────────────────────────────────────

func (a *App) editAgentDir() tea.Cmd {
	ti := textinput.New()
	ti.Prompt = ""
	ti.SetValue(a.agentDir())
	ti.CursorEnd()
	a.agent.input, a.agent.editing = ti, true
	return a.agent.input.Focus()
}

func (a *App) agentDirKey(msg tea.KeyPressMsg) tea.Cmd {
	switch msg.String() {
	case "esc":
		a.agent.editing = false
		return nil
	case "enter":
		dir, err := agent.ExpandDir(a.agent.input.Value())
		if err != nil {
			a.setStatus(err.Error(), true)
			return nil
		}
		a.agent.editing = false
		a.st.Config.AgentDir = dir
		a.setStatus("Pi will work in "+dir, false)
		a.saveConfig()
		return nil
	}
	var cmd tea.Cmd
	a.agent.input, cmd = a.agent.input.Update(msg)
	return cmd
}

// ─── View ──────────────────────────────────────────────────────────────────

func (a *App) agentTab(ref string, w int) string {
	var b strings.Builder
	if s := a.agent.sess; s != nil {
		return sTitle.Render("Coding agent") + "\n\n" + wrap("The agent is open on "+s.ref+", in "+s.dir+".", w) + "\n\n" +
			sDim.Render("enter goes to it")
	}
	b.WriteString(sTitle.Render("Coding agent") + sDim.Render("  ·  Pi with "+ref) + "\n\n")
	b.WriteString(wrap("Pi reads and edits files and runs commands in the folder below, using this model. "+
		"It asks before it changes a file or runs a command.", w) + "\n\n")

	pi := sGood.Render("installed")
	if a.agent.pi == "" {
		pi = sWarn.Render("not installed") + sDim.Render(" · i installs it")
	}
	b.WriteString(label("Pi") + pi + "\n")
	b.WriteString(label("Runs with") + state.RunnerName(a.st.RunnerFor(ref)) + sDim.Render(" (r changes it)") + "\n")

	c := a.agentCtxFor(ref)
	b.WriteString(label("Context") + fmtCtx(c) + sDim.Render(a.agentMemory(ref, c)) + "\n")
	if c < agentMinCtx {
		b.WriteString(label("") + sWarn.Render("! small for an agent; free memory or use a smaller model") + "\n")
	}
	dir := a.agentDir()
	if a.agent.editing {
		a.agent.input.SetWidth(max(10, w-14))
		b.WriteString(label("Folder") + a.agent.input.View() + "\n")
	} else {
		b.WriteString(label("Folder") + truncate(dir, max(10, w-12)) + "\n")
	}
	b.WriteString("\n" + sWarn.Render(wrap("! A command you allow can do anything you can. Use a folder you have in git or can lose.", w)) + "\n")
	if home, err := os.UserHomeDir(); err == nil && dir == home {
		b.WriteString(sBad.Render(wrap("! This is your whole home folder. Press f to pick a project.", w)) + "\n")
	}
	if a.st.CPUOnly() {
		b.WriteString(sDim.Render(wrap("Without a dedicated GPU expect a minute or more even for small tasks.", w)) + "\n")
	}
	b.WriteString("\n")
	switch {
	case a.agent.busy:
		b.WriteString(a.spinner.View() + " getting the model ready…\n")
	case a.agent.editing:
		b.WriteString(sDim.Render("enter use this folder · esc cancel") + "\n")
	case a.agent.pi == "":
		b.WriteString(sDim.Render("i install Pi · f folder") + "\n")
	default:
		b.WriteString(sDim.Render("enter start · f folder · t context · H earlier work · o Pi in the whole window") + "\n")
	}
	return b.String()
}

func hasTools(capabilities []string) bool { return slices.Contains(capabilities, "tools") }
