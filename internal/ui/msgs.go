package ui

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/sysinfo"
)

type sysInfoMsg struct{ info sysinfo.Info }

type reportMsg struct {
	report backend.Report
	pi     string
}

type tickMsg struct{}

type memMsg struct {
	mem     sysinfo.Memory
	memErr  error
	running runningSet
}

type localMsg struct {
	models  []ollama.Model
	running runningSet
	err     error
}

type infoMsg struct {
	ref  string
	info *state.ModelInfo
}

type statusMsg struct {
	text string
	err  bool
}

// actionDoneMsg reports a finished action; local models are reloaded.
type actionDoneMsg struct{ status string }

func errStatus(prefix string, err error) tea.Msg {
	return statusMsg{text: prefix + ": " + err.Error(), err: true}
}

func (a *App) collectSys() tea.Cmd {
	env := a.env
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return sysInfoMsg{env.CollectSys(ctx)}
	}
}

func (a *App) detect() tea.Cmd {
	env := a.env
	return func() tea.Msg { return reportMsg{env.Detect(context.Background()), env.FindPi()} }
}

func (a *App) tick() tea.Cmd {
	if a.env.Tick <= 0 {
		return nil
	}
	return tea.Tick(a.env.Tick, func(time.Time) tea.Msg { return tickMsg{} })
}

func (a *App) readMem() tea.Cmd {
	env, poll := a.env, a.pollRunning()
	return func() tea.Msg {
		var msg memMsg
		msg.mem, msg.memErr = env.ReadMem()
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		msg.running = poll(ctx)
		return msg
	}
}

func (a *App) loadLocal() tea.Cmd {
	ol, poll := a.ol, a.pollRunning()
	if ol == nil {
		return nil
	}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		models, err := ol.List(ctx)
		if err != nil {
			return localMsg{err: err}
		}
		running := poll(ctx)
		return localMsg{models: models, running: running, err: running.olErr}
	}
}

// loadLocalInfo reads metadata of an installed model from Ollama.
func (a *App) loadLocalInfo(m ollama.Model) tea.Cmd {
	ol := a.ol
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		mi := &state.ModelInfo{
			Ref:     m.Name,
			Params:  m.Details.ParameterSize,
			Quant:   m.Details.QuantizationLevel,
			Family:  m.Details.Family,
			Weights: m.Size,
			Local:   true,
		}
		show, err := ol.Show(ctx, m.Name)
		if err != nil {
			mi.Err = err
			return infoMsg{m.Name, mi}
		}
		mi.License = firstLine(show.License)
		mi.Tools = hasTools(show.Capabilities)
		mi.RecParams = formatParamsText(show.Parameters)
		setArch(mi, show.ModelInfo)
		return infoMsg{m.Name, mi}
	}
}

// fetch reads registry metadata for ref unless it is known or on its way.
func (a *App) fetch(ref string) tea.Cmd {
	if mi, ok := a.st.Info[ref]; ok && (mi.Loading || mi.HasArch) {
		return nil
	}
	a.st.Info[ref] = &state.ModelInfo{Ref: ref, Loading: true}
	env, sem := a.env, a.sem
	return func() tea.Msg {
		sem <- struct{}{}
		defer func() { <-sem }()
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		return infoMsg{ref, env.FetchRemote(ctx, ref)}
	}
}

func (a *App) unloadModel(name, runner string) tea.Cmd {
	r := a.runner(runner)
	if r == nil {
		a.setStatus(state.RunnerName(runner)+" is not running.", true)
		return nil
	}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if err := r.Unload(ctx, name); err != nil {
			return errStatus("unload "+name, err)
		}
		return actionDoneMsg{status: "Unloaded " + name + " from " + state.RunnerName(runner)}
	}
}

func (a *App) deleteModel(name string) tea.Cmd {
	ol := a.ol
	var llama runnerAPI // set when llama.cpp has the file open
	if _, ok := a.st.LoadedIn(name, state.LlamaCpp); ok {
		llama = a.runner(state.LlamaCpp)
	}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if llama != nil {
			if err := llama.Unload(ctx, name); err != nil {
				return errStatus("delete "+name, err)
			}
		}
		if err := ol.Delete(ctx, name); err != nil {
			return errStatus("delete "+name, err)
		}
		return actionDoneMsg{status: "Deleted " + name}
	}
}

// waitFor delivers the next message from ch.
func waitFor(ch chan tea.Msg) tea.Cmd {
	return func() tea.Msg {
		m, ok := <-ch
		if !ok {
			return nil
		}
		return m
	}
}

// formatParamsMap renders registry params such as {"temperature":0.6}.
func formatParamsMap(p map[string]any) string {
	var parts []string
	for k, v := range p {
		if k == "stop" {
			continue
		}
		parts = append(parts, fmt.Sprintf("%s %v", k, v))
	}
	slices.Sort(parts)
	return strings.Join(parts, " · ")
}

// formatParamsText renders Ollama's "temperature 0.6\nstop ..." block.
func formatParamsText(s string) string {
	var parts []string
	for _, line := range strings.Split(s, "\n") {
		f := strings.Fields(line)
		if len(f) < 2 || f[0] == "stop" {
			continue
		}
		parts = append(parts, f[0]+" "+strings.Join(f[1:], " "))
	}
	slices.Sort(parts)
	return strings.Join(parts, " · ")
}
