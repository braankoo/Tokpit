package ui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/install"
	"github.com/braankoo/Tokpit/internal/llamacpp"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
)

// runtimeAssetMsg brings the release to download, for the install dialog.
type runtimeAssetMsg struct {
	plan  install.Plan
	asset install.Asset
	err   error
}

// runtimeTermDoneMsg ends an install that ran in the terminal.
type runtimeTermDoneMsg struct {
	name string
	err  error
}

func canInstallRuntime(a *App) bool {
	b, ok := a.selectedBackend()
	return a.panel == pRuntimes && ok && a.st.ReportReady && b.State == backend.NotInstalled && b.ID != "" &&
		!strings.HasPrefix(b.ID, "openai:")
}

// installRuntime shows how the selected runtime would be installed.
func (a *App) installRuntime() tea.Cmd {
	b, ok := a.selectedBackend()
	if !ok {
		return nil
	}
	plan := install.PlanFor(b.ID, a.env.Machine(a.st.Sys))
	if plan.Blocked != "" {
		a.dialog = &dialog{title: "Install " + plan.Name, lines: []string{wrap(plan.Blocked, 60)},
			keys: []dialogKey{{key: "n", label: "close"}}}
		return nil
	}
	for _, m := range plan.Methods {
		if m.Kind != install.Download {
			continue
		}
		if t := a.st.TaskFor(plan.Name); t != nil && t.State == state.TaskRunning {
			a.setStatus(plan.Name+" is already being installed (panel 5)", false)
			return nil
		}
		// The dialog shows the release, so look it up first.
		a.setStatus("Looking up the latest "+plan.Name+" release…", false)
		variant := m.Variant
		latest := a.env.LatestLlamaCpp
		return func() tea.Msg {
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			asset, err := latest(ctx, variant)
			return runtimeAssetMsg{plan: plan, asset: asset, err: err}
		}
	}
	a.showRuntimePlan(plan, install.Asset{}, nil)
	return nil
}

func (a *App) showRuntimePlan(plan install.Plan, asset install.Asset, assetErr error) {
	a.status = ""
	var lines []string
	var keys []dialogKey
	for i, m := range plan.Methods {
		if i > 0 {
			lines = append(lines, "")
		}
		head := sBold.Render("["+m.Key+"] ") + sTitle.Render(m.Label)
		switch m.Kind {
		case install.Terminal:
			lines = append(lines, head, "    "+sBold.Render("$ "+m.Command))
		case install.Download:
			if assetErr != nil {
				lines = append(lines, sDim.Render("    "+m.Label+": ")+sBad.Render(assetErr.Error()))
				continue
			}
			lines = append(lines, head, fmt.Sprintf("    %s %s · %s · %s", asset.Tag, sDim.Render(m.Variant),
				fmtBytes(uint64(asset.Size)), sDim.Render("sha256 checked")))
		case install.Browser:
			lines = append(lines, head, "    "+m.URL)
		}
		if m.Note != "" {
			lines = append(lines, sDim.Render("    "+wrapIndent(m.Note, 60, 4)))
		}
		if m.Sudo {
			lines = append(lines, sWarn.Render("    May ask for your password (sudo)."))
		}
		m := m
		keys = append(keys, dialogKey{key: m.Key, label: m.Label, run: func() tea.Cmd { return a.runInstallMethod(plan, m, asset) }})
	}
	if len(keys) == 0 {
		keys = append(keys, dialogKey{key: "n", label: "close"})
	} else {
		keys = append(keys, dialogKey{key: "n", label: "cancel"})
	}
	a.dialog = &dialog{title: "Install " + plan.Name, lines: lines, keys: keys}
}

func (a *App) runInstallMethod(plan install.Plan, m install.Method, asset install.Asset) tea.Cmd {
	switch m.Kind {
	case install.Terminal:
		name := plan.Name
		return a.env.RunTerminal(m.Command, func(err error) tea.Msg { return runtimeTermDoneMsg{name: name, err: err} })
	case install.Browser:
		if err := a.env.OpenURL(m.URL); err != nil {
			a.setStatus("Could not open a browser: "+err.Error()+". Visit "+m.URL, true)
			return nil
		}
		a.setStatus("Opened "+m.URL+". Press R after installing to rescan.", false)
		return nil
	case install.Download:
		return a.startRuntimeDownload(plan, asset)
	}
	return nil
}

func (a *App) startRuntimeDownload(plan install.Plan, asset install.Asset) tea.Cmd {
	a.nextTaskID++
	id := a.nextTaskID
	t := state.NewTask(id, plan.Name, uint64(asset.Size), a.st.Now())
	t.Kind = state.TaskRuntime
	a.st.Tasks = append([]*state.Task{t}, a.st.Tasks...)
	a.cursor[pTasks] = 0

	ctx, cancel := context.WithCancel(context.Background())
	ch := make(chan tea.Msg, 16)
	a.taskCancel[id], a.taskCh[id] = cancel, ch
	a.setStatus("Installing "+plan.Name+" "+asset.Tag+" in the background (panel 5)", false)

	installFn := a.env.InstallLlamaCpp
	go func() {
		send := func(m tea.Msg) {
			select {
			case ch <- m:
			case <-ctx.Done():
			}
		}
		var last time.Time
		res, err := installFn(ctx, asset, func(done, total int64) {
			if done < total && time.Since(last) < 200*time.Millisecond {
				return
			}
			last = time.Now()
			status := "downloading " + asset.Tag
			if done >= total {
				status = "unpacking"
			}
			send(taskProgressMsg{id, ollama.PullProgress{Status: status, Digest: "all",
				Completed: uint64(done), Total: uint64(total)}})
		})
		send(taskDoneMsg{id: id, err: err, note: installedNote(plan.Name, asset.Tag, res)})
	}()
	return waitFor(ch)
}

// installedNote tells where the new commands are.
func installedNote(name, tag string, r install.Result) string {
	note := "Installed " + name + " " + tag
	switch {
	case len(r.Linked) > 0 && r.InPath:
		note += " · " + strings.Join(r.Linked, ", ") + " ready in " + r.BinDir
	case len(r.Linked) > 0:
		note += " · add " + r.BinDir + " to PATH to use " + strings.Join(r.Linked, ", ") + " in a shell"
	case r.Dir != "":
		note += " in " + r.Dir
	}
	return note
}

func (a *App) runtimeTermDone(msg runtimeTermDoneMsg) tea.Cmd {
	cmd := a.rescan()
	var exitErr *exec.ExitError
	switch {
	case errors.As(msg.err, &exitErr):
		a.setStatus(fmt.Sprintf("%s was not installed (the installer exited with %d)", msg.name, exitErr.ExitCode()), true)
	case msg.err != nil:
		a.setStatus(msg.name+" was not installed: "+msg.err.Error(), true)
	default:
		a.setStatus("Installed "+msg.name, false)
	}
	return cmd
}

// ─── Start and stop ────────────────────────────────────────────────────────

// runtimeStartedMsg reports a start or stop; rescan after a moment, since
// servers take a little while to answer.
type runtimeStartedMsg struct {
	status string
	err    error
}

func canToggleRuntime(a *App) bool {
	b, ok := a.selectedBackend()
	if a.panel != pRuntimes || !ok || b.State == backend.NotInstalled {
		return false
	}
	switch b.ID {
	case "llamacpp", "lmstudio":
		return true
	case "ollama":
		return b.Service == "systemd" || b.Service == "app" || b.Service == "brew"
	}
	return false
}

func canOpenWebUI(a *App) bool {
	b, ok := a.selectedBackend()
	return a.panel == pRuntimes && ok && b.ID == "llamacpp" && b.State == backend.Running && b.Endpoint != ""
}

func (a *App) openWebUI() tea.Cmd {
	b, _ := a.selectedBackend()
	if err := a.env.OpenURL(b.Endpoint); err != nil {
		a.setStatus("Could not open a browser: "+err.Error()+". Visit "+b.Endpoint, true)
		return nil
	}
	a.setStatus("Opened llama.cpp's chat at "+b.Endpoint, false)
	return nil
}

// toggleRuntime starts a stopped runtime or stops a running one.
func (a *App) toggleRuntime() tea.Cmd {
	b, ok := a.selectedBackend()
	if !ok {
		return nil
	}
	if a.comparing() {
		return nil
	}
	if s := a.agent.sess; s != nil && s.runner == b.ID && b.State == backend.Running && a.agentHolds(s.ref) {
		return nil
	}
	switch b.ID {
	case "llamacpp":
		return a.toggleLlamaCpp(b)
	case "lmstudio":
		verb := "start"
		if b.State == backend.Running {
			verb = "stop"
		}
		return a.quiet("LM Studio server", verb, b.Binary, "server", verb)
	case "ollama":
		return a.toggleOllama(b)
	}
	return nil
}

func (a *App) toggleLlamaCpp(b backend.Backend) tea.Cmd {
	if b.State == backend.Running {
		if b.Service != "tokpit" {
			a.setStatus("This llama.cpp server was started outside Tokpit ("+b.Endpoint+"); stop it where it was started.", true)
			return nil
		}
		a.setStatus("Stopping llama.cpp…", false)
		stop := a.env.StopLlamaCpp
		return func() tea.Msg {
			if err := stop(); err != nil {
				return runtimeStartedMsg{err: fmt.Errorf("stopping llama.cpp: %w", err)}
			}
			return runtimeStartedMsg{status: "Stopped llama.cpp"}
		}
	}

	models := a.llamaCppModels()
	if len(models) == 0 {
		a.dialog = &dialog{title: "Start llama.cpp", keys: []dialogKey{{key: "n", label: "close"}}, lines: []string{
			wrap("Tokpit starts llama.cpp with the models Ollama has downloaded, so nothing is downloaded twice. There are none yet: install a model from the Catalog (4) first.", 60),
		}}
		return nil
	}
	a.setStatus(fmt.Sprintf("Starting llama.cpp with %d models…", len(models)), false)
	start, bin := a.env.StartLlamaCpp, b.Binary
	return func() tea.Msg {
		s, err := start(bin, models)
		if err != nil {
			return runtimeStartedMsg{err: fmt.Errorf("starting llama.cpp: %w", err)}
		}
		return runtimeStartedMsg{status: fmt.Sprintf("llama.cpp serves %d models at %s · o opens its chat", s.Models, s.URL())}
	}
}

// llamaCppModels lists Ollama's downloaded models with the context Tokpit
// would use for each.
func (a *App) llamaCppModels() []llamacpp.Model {
	ol, ok := a.st.Report.Find("ollama")
	if !ok {
		return nil
	}
	var out []llamacpp.Model
	for _, dir := range ol.ModelDirs {
		for name, path := range a.env.OllamaModelFiles(dir) {
			out = append(out, llamacpp.Model{Name: name, Path: path, Ctx: a.selectedCtx(name)})
		}
		if len(out) > 0 {
			break
		}
	}
	return out
}

func (a *App) toggleOllama(b backend.Backend) tea.Cmd {
	running := b.State == backend.Running
	switch {
	case b.Service == "systemd" && !running:
		return a.env.RunTerminal("sudo systemctl start ollama", func(err error) tea.Msg {
			return runtimeStartedMsg{status: "Started Ollama", err: err}
		})
	case b.Service == "systemd":
		a.dialog = &dialog{title: "Stop Ollama?", keys: []dialogKey{
			{key: "y", label: "stop", run: func() tea.Cmd {
				return a.env.RunTerminal("sudo systemctl stop ollama", func(err error) tea.Msg {
					return runtimeStartedMsg{status: "Stopped Ollama", err: err}
				})
			}},
			{key: "n", label: "cancel"},
		}, lines: []string{"Loaded models are unloaded and downloads stop.", sDim.Render("It starts again at the next boot, or with s.")}}
		return nil
	case b.Service == "brew" && !running:
		return a.quiet("Ollama", "start", "brew", "services", "start", "ollama")
	case b.Service == "brew":
		return a.stopBrewOllama()
	case !running:
		return a.quiet("Ollama", "start", "open", "-a", "Ollama")
	default:
		return a.quiet("Ollama", "stop", "osascript", "-e", `quit app "Ollama"`)
	}
}

// stopBrewOllama stops Homebrew's service. An Ollama started by hand is not
// part of it, and brew would report success without stopping anything.
func (a *App) stopBrewOllama() tea.Cmd {
	stop := a.quiet("Ollama", "stop", "brew", "services", "stop", "ollama")
	run := a.env.RunQuiet
	return func() tea.Msg {
		out, err := run("brew", "services", "info", "ollama", "--json")
		var info []struct {
			Running bool `json:"running"`
		}
		if err == nil && json.Unmarshal([]byte(out), &info) == nil && len(info) == 1 && !info[0].Running {
			return runtimeStartedMsg{err: errors.New("Ollama was not started by Homebrew; stop it where it was started (ollama serve)")}
		}
		return stop()
	}
}

// quiet runs a short command in the background and reports the result.
func (a *App) quiet(what, verb, name string, args ...string) tea.Cmd {
	if name == "" {
		a.setStatus("Cannot find the command to "+verb+" "+what, true)
		return nil
	}
	ing, done := map[string]string{"start": "Starting", "stop": "Stopping"}[verb], map[string]string{"start": "Started", "stop": "Stopped"}[verb]
	a.setStatus(ing+" "+what+"…", false)
	run := a.env.RunQuiet
	return func() tea.Msg {
		out, err := run(name, args...)
		if err != nil {
			if out = strings.TrimSpace(out); out != "" {
				err = fmt.Errorf("%w: %s", err, lastLine(out))
			}
			return runtimeStartedMsg{err: fmt.Errorf("could not %s %s: %w", verb, what, err)}
		}
		return runtimeStartedMsg{status: done + " " + what}
	}
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return lines[len(lines)-1]
}

// rescanSoonMsg triggers a rescan once a started server had time to bind.
type rescanSoonMsg struct{}

func (a *App) runtimeStarted(msg runtimeStartedMsg) tea.Cmd {
	if msg.err != nil {
		var exitErr *exec.ExitError
		if errors.As(msg.err, &exitErr) && msg.status != "" {
			a.setStatus(msg.status+" did not finish (exit "+fmt.Sprint(exitErr.ExitCode())+")", true)
		} else {
			a.setStatus(msg.err.Error(), true)
		}
		return a.rescan()
	}
	a.setStatus(msg.status, false)
	return tea.Tick(1500*time.Millisecond, func(time.Time) tea.Msg { return rescanSoonMsg{} })
}
