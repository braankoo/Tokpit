// Package ui is the lazygit-style terminal interface: panels on the left,
// tabs for the selected item on the right.
package ui

import (
	"context"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"time"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/catalog"
	"github.com/braankoo/Tokpit/internal/config"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/install"
	"github.com/braankoo/Tokpit/internal/llamacpp"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/registry"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/store"
	"github.com/braankoo/Tokpit/internal/sysinfo"
)

// ollamaAPI is the part of Ollama the interface uses. The real client and
// the demo's fake both satisfy it. Running models goes through runnerAPI,
// which every runner implements; the rest manages Ollama's model store.
type ollamaAPI interface {
	runnerAPI
	List(ctx context.Context) ([]ollama.Model, error)
	Show(ctx context.Context, name string) (*ollama.ShowResponse, error)
	Delete(ctx context.Context, name string) error
	Create(ctx context.Context, name, from string, numCtx int) error
	Pull(ctx context.Context, name string, fn func(ollama.PullProgress)) error
}

// Env is everything that touches the outside world. Swapping it gives the
// demo mode and deterministic tests.
type Env struct {
	Version     string
	Demo        bool
	CollectSys  func(ctx context.Context) sysinfo.Info
	ReadMem     func() (sysinfo.Memory, error)
	Detect      func(ctx context.Context) backend.Report
	Ollama      func(endpoint string) ollamaAPI
	FetchRemote func(ctx context.Context, ref string) *state.ModelInfo
	// Models found online: the list itself, and what is kept of it.
	FetchCatalog func(ctx context.Context) ([]catalog.Model, error)
	SavedCatalog func() []catalog.Entry
	SaveCatalog  func([]catalog.Entry) error
	FreeDisk     func(path string) (free uint64, checked string, err error)
	Now          func() time.Time
	// Tick is how often memory and loaded models are refreshed; 0 disables.
	Tick time.Duration

	// Runtime installs.
	Machine         func(sysinfo.Info) install.Machine
	LatestLlamaCpp  func(ctx context.Context, variant string) (install.Asset, error)
	InstallLlamaCpp func(ctx context.Context, a install.Asset, progress func(done, total int64)) (install.Result, error)
	// RunTerminal runs a shell command with the interface suspended, so
	// the user sees its output and can type a password.
	RunTerminal func(command string, done func(error) tea.Msg) tea.Cmd
	OpenURL     func(url string) error

	// Saved conversations and speeds, and where exports go.
	Store     *store.Store
	ExportDir func() string

	// The coding agent.
	FindPi   func() string
	WorkDir  func() string
	RunAgent func(bin string, s agent.Session, done func(error) tea.Msg) tea.Cmd
	// StartAgent runs it in the background, for Tokpit to show.
	StartAgent func(bin string, s agent.Session) (agentConn, error)

	// Starting and stopping runtimes.
	StartLlamaCpp    func(bin string, models []llamacpp.Model) (llamacpp.Server, error)
	StopLlamaCpp     func() error
	WriteLlamaPreset func(models []llamacpp.Model) error
	LlamaCpp         func(s llamacpp.Server) llamaAPI
	LlamaCppServer   func() (llamacpp.Server, bool)
	OllamaModelFiles func(modelsDir string) map[string]string
	// RunQuiet runs a short command and returns its combined output.
	RunQuiet func(name string, args ...string) (string, error)
}

// RealEnv talks to this machine.
func RealEnv(version string) Env {
	reg := registry.New(cacheSubdir("registry"), "tokpit/"+version)
	return Env{
		Version:    version,
		CollectSys: sysinfo.Collect,
		ReadMem:    sysinfo.ReadMemory,
		Detect:     backend.Detect,
		Ollama:     func(url string) ollamaAPI { return ollama.New(url) },
		FetchRemote: func(ctx context.Context, ref string) *state.ModelInfo {
			return fetchRegistry(ctx, reg, ref)
		},
		FetchCatalog: func(ctx context.Context) ([]catalog.Model, error) {
			return catalog.FetchLibrary(ctx, catalog.LibraryURL, "tokpit/"+version)
		},
		SavedCatalog: func() []catalog.Entry { return catalog.Load(cacheSubdir("catalog.json")) },
		SaveCatalog: func(es []catalog.Entry) error {
			if p := cacheSubdir("catalog.json"); p != "" {
				return catalog.Save(p, es)
			}
			return nil
		},
		FreeDisk: sysinfo.FreeDisk,
		Now:      time.Now,
		Tick:     2 * time.Second,

		Machine: install.MachineFrom,
		LatestLlamaCpp: func(ctx context.Context, variant string) (install.Asset, error) {
			return install.LatestLlamaCpp(ctx, &http.Client{Timeout: 20 * time.Second}, variant)
		},
		InstallLlamaCpp: func(ctx context.Context, a install.Asset, progress func(done, total int64)) (install.Result, error) {
			return install.InstallLlamaCpp(ctx, http.DefaultClient, a, config.RuntimeDir("llama.cpp"), install.UserBinDir(), progress)
		},
		RunTerminal: runInTerminal,
		OpenURL:     openURL,

		Store:     store.New(config.DataDir()),
		ExportDir: exportDir,

		FindPi: agent.Find,
		WorkDir: func() string {
			d, _ := os.Getwd()
			return d
		},
		RunAgent: func(bin string, s agent.Session, done func(error) tea.Msg) tea.Cmd {
			cmd, err := agent.FullScreen(bin, piDir(), s)
			if err != nil {
				return func() tea.Msg { return done(err) }
			}
			return tea.ExecProcess(cmd, done)
		},
		StartAgent: func(bin string, s agent.Session) (agentConn, error) {
			c, err := agent.Start(bin, piDir(), s)
			if err != nil {
				return nil, err // not a nil *Conn in an interface
			}
			return c, nil
		},

		StartLlamaCpp:    llamacpp.Default().Start,
		StopLlamaCpp:     llamacpp.Default().Stop,
		LlamaCppServer:   llamacpp.Default().Running,
		WriteLlamaPreset: llamacpp.Default().WritePreset,
		LlamaCpp:         func(s llamacpp.Server) llamaAPI { return llamacpp.NewClient(s) },
		OllamaModelFiles: llamacpp.OllamaModels,
		RunQuiet: func(name string, args ...string) (string, error) {
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			out, err := exec.CommandContext(ctx, name, args...).CombinedOutput()
			return string(out), err
		},
	}
}

// terminalScript runs $1, then waits for Enter so the output stays
// readable before the interface comes back.
const terminalScript = `printf '\n\033[1m$ %s\033[0m\n\n' "$1"
sh -c "$1"
s=$?
echo
if [ $s -eq 0 ]; then printf 'Done.'; else printf 'Failed (exit %d).' $s; fi
printf ' Press Enter to return to Tokpit. '
read _
exit $s`

func runInTerminal(command string, done func(error) tea.Msg) tea.Cmd {
	return tea.ExecProcess(exec.Command("sh", "-c", terminalScript, "tokpit", command), done)
}

func openURL(url string) error {
	name := "xdg-open"
	if runtime.GOOS == "darwin" {
		name = "open"
	}
	cmd := exec.Command(name, url)
	if err := cmd.Start(); err != nil {
		return err
	}
	go cmd.Wait()
	return nil
}

// exportDir is the Documents folder, or the home folder without one.
func exportDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "."
	}
	if d := filepath.Join(home, "Documents"); isDir(d) {
		return d
	}
	return home
}

func isDir(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.IsDir()
}

// piDir holds the extension Tokpit hands to Pi.
func piDir() string {
	if d := config.DataDir(); d != "" {
		return d + "/pi"
	}
	return ""
}

func cacheSubdir(name string) string {
	if d := config.CacheDir(); d != "" {
		return d + "/" + name
	}
	return ""
}

func fetchRegistry(ctx context.Context, reg *registry.Client, ref string) *state.ModelInfo {
	mi := &state.ModelInfo{Ref: ref}
	r, err := registry.ParseRef(ref)
	if err != nil {
		mi.Err = err
		return mi
	}
	info, err := reg.Fetch(ctx, r)
	if err != nil {
		mi.Err = err
		return mi
	}
	mi.Params, mi.Quant, mi.Family = info.ModelType, info.FileType, info.Family
	mi.Weights = info.Weights
	mi.License = firstLine(info.License)
	mi.RecParams = formatParamsMap(info.Params)
	setArch(mi, info.Meta)
	return mi
}

func setArch(mi *state.ModelInfo, meta map[string]any) {
	if a, err := fit.ArchFromMetadata(meta); err == nil {
		mi.Arch, mi.HasArch = a, true
	} else {
		mi.Err = err
	}
}
