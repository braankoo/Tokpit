package ui

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/agent"
	"github.com/braankoo/Tokpit/internal/backend"
	"github.com/braankoo/Tokpit/internal/catalog"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/install"
	"github.com/braankoo/Tokpit/internal/llamacpp"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/state"
	"github.com/braankoo/Tokpit/internal/store"
	"github.com/braankoo/Tokpit/internal/sysinfo"
)

// demo_models.json holds real registry metadata for the catalog models,
// generated from Tokpit's own registry cache.
//
//go:embed demo_models.json
var demoModelsJSON []byte

type demoModel struct {
	Ref       string         `json:"ref"`
	ModelType string         `json:"model_type"`
	FileType  string         `json:"file_type"`
	Family    string         `json:"family"`
	Weights   uint64         `json:"weights"`
	License   string         `json:"license"`
	Params    map[string]any `json:"params"`
	Meta      map[string]any `json:"meta"`
}

func demoModels() map[string]demoModel {
	var list []demoModel
	if err := json.Unmarshal(demoModelsJSON, &list); err != nil {
		panic("demo_models.json: " + err.Error())
	}
	out := map[string]demoModel{}
	for _, m := range list {
		out[m.Ref] = m
	}
	return out
}

const demoInstallDir = "/usr/share/ollama/.ollama/models"

// DemoEnv is a made-up machine with a fake Ollama: three installed models,
// one loaded, a download running and a chat that answers. Nothing on the
// real machine is read or changed.
func DemoEnv(version string, now func() time.Time) Env {
	if now == nil {
		now = time.Now
	}
	models := demoModels()
	fake := newFakeOllama(models, now)
	fakeLlama := &fakeLlamaCpp{fakeOllama{models: models, now: now, pace: 65 * time.Millisecond}}
	rt := &demoRuntimes{installed: map[string]bool{}}
	return Env{
		Version:    version,
		Demo:       true,
		CollectSys: func(context.Context) sysinfo.Info { return demoSys() },
		ReadMem:    func() (sysinfo.Memory, error) { return demoSys().Memory, nil },
		Detect:     func(context.Context) backend.Report { return rt.report() },
		Ollama:     func(string) ollamaAPI { return fake },
		FetchRemote: func(_ context.Context, ref string) *state.ModelInfo {
			m, ok := models[ref]
			if !ok {
				return &state.ModelInfo{Ref: ref, Err: errors.New("not found in the Ollama registry")}
			}
			mi := &state.ModelInfo{
				Ref: ref, Params: m.ModelType, Quant: m.FileType, Family: m.Family,
				Weights: m.Weights, License: m.License, RecParams: formatParamsMap(m.Params),
			}
			setArch(mi, m.Meta)
			return mi
		},
		FetchCatalog: func(context.Context) ([]catalog.Model, error) { return nil, nil },
		SavedCatalog: func() []catalog.Entry { return nil },
		SaveCatalog:  func([]catalog.Entry) error { return nil },
		FreeDisk:     func(string) (uint64, string, error) { return 182 * gib, demoInstallDir, nil },
		Now:          now,
		Tick:         2 * time.Second,

		Machine: func(sysinfo.Info) install.Machine {
			return install.Machine{OS: "linux", Arch: "amd64", NVIDIA: true, GPU: true, Vulkan: true,
				Tools: map[string]bool{"curl": true, "uv": true, "npm": true}}
		},
		LatestLlamaCpp: func(context.Context, string) (install.Asset, error) {
			return install.Asset{Tag: "b13729", Name: "llama-b13729-bin-ubuntu-vulkan-x64.tar.gz", Size: 29531390}, nil
		},
		InstallLlamaCpp: func(ctx context.Context, a install.Asset, progress func(done, total int64)) (install.Result, error) {
			for i := int64(1); i <= 40; i++ {
				select {
				case <-time.After(150 * time.Millisecond):
				case <-ctx.Done():
					return install.Result{}, ctx.Err()
				}
				progress(a.Size*i/40, a.Size)
			}
			rt.add("llamacpp")
			return install.Result{Dir: "/home/demo/.local/share/tokpit/runtimes/llama.cpp/" + a.Tag,
				Linked: []string{"llama-server", "llama-cli"}, BinDir: "/home/demo/.local/bin", InPath: true}, nil
		},
		// The demo never runs commands: it pretends the installer worked.
		RunTerminal: func(command string, done func(error) tea.Msg) tea.Cmd {
			return tea.Tick(1500*time.Millisecond, func(time.Time) tea.Msg {
				rt.addByCommand(command)
				return done(nil)
			})
		},
		OpenURL: func(string) error { return nil },

		Store:     store.New(""),
		ExportDir: os.TempDir,

		FindPi: func() string {
			if rt.has("pi") {
				return "/home/demo/.npm-global/bin/pi"
			}
			return ""
		},
		WorkDir: func() string { return "/home/demo/project" },
		RunAgent: func(_ string, _ agent.Session, done func(error) tea.Msg) tea.Cmd {
			return func() tea.Msg { return done(nil) }
		},
		StartAgent: func(string, agent.Session) (agentConn, error) { return newFakeAgent(), nil },

		StartLlamaCpp: func(_ string, models []llamacpp.Model) (llamacpp.Server, error) {
			s := llamacpp.Server{PID: 4242, Port: llamacpp.DefaultPort, Started: now(),
				Log: "/home/demo/.local/share/tokpit/llama-server/llama-server.log", Models: len(models)}
			rt.setRunning("llamacpp", &s)
			return s, nil
		},
		StopLlamaCpp: func() error {
			rt.setRunning("llamacpp", nil)
			fakeLlama.unloadAll()
			return nil
		},
		WriteLlamaPreset: func([]llamacpp.Model) error { return nil },
		LlamaCpp:         func(llamacpp.Server) llamaAPI { return fakeLlama },
		LlamaCppServer: func() (llamacpp.Server, bool) {
			rt.mu.Lock()
			defer rt.mu.Unlock()
			s, ok := rt.servers["llamacpp"]
			if !ok {
				return llamacpp.Server{}, false
			}
			return *s, true
		},
		OllamaModelFiles: func(string) map[string]string {
			out := map[string]string{}
			for _, m := range fake.inst {
				out[m.Name] = demoInstallDir + "/blobs/sha256-" + m.Name
			}
			return out
		},
		RunQuiet: func(name string, args ...string) (string, error) {
			if len(args) == 2 && args[0] == "server" { // lms server start|stop
				rt.mu.Lock()
				rt.lmStudioUp = args[1] == "start"
				rt.mu.Unlock()
			}
			return "", nil
		},
	}
}

// demoRuntimes remembers the runtimes "installed" during the demo.
type demoRuntimes struct {
	mu         sync.Mutex
	installed  map[string]bool
	servers    map[string]*llamacpp.Server
	lmStudioUp bool
}

func (r *demoRuntimes) setRunning(id string, s *llamacpp.Server) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.servers == nil {
		r.servers = map[string]*llamacpp.Server{}
	}
	if s == nil {
		delete(r.servers, id)
		return
	}
	r.servers[id] = s
}

func (r *demoRuntimes) add(id string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.installed[id] = true
}

func (r *demoRuntimes) has(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.installed[id]
}

func (r *demoRuntimes) addByCommand(command string) {
	for id, word := range map[string]string{"ollama": "ollama", "llamacpp": "llama.cpp", "lmstudio": "lmstudio", "vllm": "vllm", "mlx": "mlx-lm", "pi": "pi-coding-agent"} {
		if strings.Contains(command, word) {
			r.add(id)
		}
	}
}

func (r *demoRuntimes) report() backend.Report {
	rep := demoReport()
	r.mu.Lock()
	defer r.mu.Unlock()
	for i, b := range rep.Backends {
		bb := &rep.Backends[i]
		if r.installed[b.ID] && b.State == backend.NotInstalled {
			bb.State, bb.Binary = backend.Installed, "/home/demo/.local/bin/"+b.ID
		}
		if s, ok := r.servers[b.ID]; ok {
			bb.State, bb.Endpoint, bb.Service, bb.Version, bb.Models = backend.Running, s.URL(), "tokpit", "b13729", s.Models
		}
		if b.ID == "lmstudio" && r.lmStudioUp {
			bb.State, bb.Endpoint, bb.Models = backend.Running, "http://127.0.0.1:1234", 0
		}
	}
	return rep
}

func demoSys() sysinfo.Info {
	return sysinfo.Info{
		OS: "linux", Arch: "amd64",
		CPU: sysinfo.CPU{Model: "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics", Cores: 8, Threads: 16},
		Memory: sysinfo.Memory{
			Total: 32 * gib, Available: 19*gib + 512*mib, Free: 9 * gib, Cached: 8 * gib,
			SwapTotal: 8 * gib, PressureFree: -1,
		},
		GPUs: []sysinfo.GPU{{
			Vendor: "NVIDIA", Name: "GeForce RTX 4060 Laptop GPU",
			VRAMTotal: 8 * gib, VRAMUsed: 6*gib + 700*mib,
		}},
	}
}

func demoReport() backend.Report {
	return backend.Report{
		Backends: []backend.Backend{
			{ID: "ollama", Name: "Ollama", State: backend.Running, Binary: "/usr/local/bin/ollama",
				Endpoint: "http://127.0.0.1:11434", Version: "0.40.16", Service: "systemd", Models: 3,
				ModelDirs: []string{demoInstallDir},
				Warnings: []string{"Ollama listens on all network interfaces (port 11434): other machines on your network can use it. " +
					"Ollama has no authentication. Unless that is intended, set OLLAMA_HOST=127.0.0.1."}},
			{ID: "llamacpp", Name: "llama.cpp", State: backend.NotInstalled, Models: -1},
			{ID: "lmstudio", Name: "LM Studio", State: backend.Installed, Binary: "/home/demo/.lmstudio/bin/lms",
				Models: -1, Hint: "lms server start"},
			{ID: "vllm", Name: "vLLM", State: backend.NotInstalled, Models: -1},
		},
		HFCache: "/home/demo/.cache/huggingface/hub", HFCacheModels: 2,
	}
}

// demoKickoffMsg starts the demo's background download once Ollama is known.
type demoKickoffMsg struct{}

func (a *App) demoStart() tea.Cmd {
	return tea.Tick(400*time.Millisecond, func(time.Time) tea.Msg { return demoKickoffMsg{} })
}

func (a *App) demoKickoff() tea.Cmd {
	const ref = "qwen3:14b"
	if a.ol == nil || a.st.IsInstalled(ref) || a.st.ActiveTask() != nil {
		return nil
	}
	var size uint64
	if mi := a.st.Info[ref]; mi != nil {
		size = mi.Weights
	}
	cmd := a.startDownload(ref, size)
	a.setStatus("Demo: made-up machine, nothing real is read or changed", false)
	return cmd
}

// fakeOllama imitates Ollama in memory.
type fakeOllama struct {
	mu      sync.Mutex
	models  map[string]demoModel
	inst    []ollama.Model
	running []ollama.Running
	now     func() time.Time
	pace    time.Duration // per word
}

func newFakeOllama(models map[string]demoModel, now func() time.Time) *fakeOllama {
	f := &fakeOllama{models: models, now: now, pace: 45 * time.Millisecond}
	for _, ref := range []string{"qwen3:8b", "llama3.1:8b", "gemma3:12b"} {
		f.add(ref)
	}
	f.running = []ollama.Running{{
		Name: "qwen3:8b", Size: 6*gib + 400*mib, SizeVRAM: 6*gib + 400*mib,
		ExpiresAt: now().Add(4*time.Minute + 12*time.Second), ContextLength: 8192,
	}}
	return f
}

func (f *fakeOllama) add(ref string) {
	m := f.models[ref]
	f.inst = append(f.inst, ollama.Model{
		Name: ref, Size: m.Weights, ModifiedAt: f.now(),
		Details: ollama.Details{Family: m.Family, ParameterSize: m.ModelType, QuantizationLevel: m.FileType},
	})
	slices.SortFunc(f.inst, func(a, b ollama.Model) int { return strings.Compare(a.Name, b.Name) })
}

func (f *fakeOllama) List(context.Context) ([]ollama.Model, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.inst), nil
}

func (f *fakeOllama) Running(context.Context) ([]ollama.Running, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.running), nil
}

func (f *fakeOllama) Show(_ context.Context, name string) (*ollama.ShowResponse, error) {
	m, ok := f.models[name]
	if !ok {
		return nil, &ollama.APIError{Status: 404, Message: "model '" + name + "' not found"}
	}
	var params []string
	for k, v := range m.Params {
		if k != "stop" {
			params = append(params, fmt.Sprintf("%s %v", k, v))
		}
	}
	caps := []string{"completion"}
	if !strings.HasPrefix(name, "gemma3") {
		caps = append(caps, "tools")
	}
	return &ollama.ShowResponse{
		Capabilities: caps,
		ModelInfo:    m.Meta,
		Details:      ollama.Details{Family: m.Family, ParameterSize: m.ModelType, QuantizationLevel: m.FileType},
		Parameters:   strings.Join(params, "\n"),
		License:      m.License,
	}, nil
}

func (f *fakeOllama) Delete(_ context.Context, name string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.inst = slices.DeleteFunc(f.inst, func(m ollama.Model) bool { return m.Name == name })
	f.running = slices.DeleteFunc(f.running, func(r ollama.Running) bool { return r.Name == name })
	return nil
}

func (f *fakeOllama) Create(_ context.Context, name, from string, _ int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, m := range f.inst {
		if m.Name == from {
			m.Name = name
			f.inst = append(f.inst, m)
			return nil
		}
	}
	return &ollama.APIError{Status: 404, Message: "model '" + from + "' not found"}
}

func (f *fakeOllama) Unload(_ context.Context, name string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.running = slices.DeleteFunc(f.running, func(r ollama.Running) bool { return r.Name == name })
	return nil
}

func (f *fakeOllama) Load(ctx context.Context, name string, numCtx int) error {
	select {
	case <-time.After(1500 * time.Millisecond):
	case <-ctx.Done():
		return ctx.Err()
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.running = slices.DeleteFunc(f.running, func(r ollama.Running) bool { return r.Name == name })
	size := f.models[name].Weights
	if a, err := fit.ArchFromMetadata(f.models[name].Meta); err == nil {
		size = fit.EstimateMemory(a, size, numCtx, fit.KVF16).Total
	}
	f.running = append(f.running, ollama.Running{
		Name: name, Size: size, ExpiresAt: f.now().Add(5 * time.Minute), ContextLength: numCtx,
	})
	return nil
}

// fakeLlamaCpp imitates a llama.cpp server: the same fake models, held apart
// from Ollama's.
type fakeLlamaCpp struct{ fakeOllama }

func (f *fakeLlamaCpp) Wait(context.Context) error   { return nil }
func (f *fakeLlamaCpp) Reload(context.Context) error { return nil }

func (f *fakeLlamaCpp) unloadAll() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.running = nil
}

// Running reports no expiry: llama.cpp keeps models until told otherwise.
func (f *fakeLlamaCpp) Running(ctx context.Context) ([]ollama.Running, error) {
	rs, err := f.fakeOllama.Running(ctx)
	for i := range rs {
		rs[i].ExpiresAt = time.Time{}
	}
	return rs, err
}

// Pull pretends to download in about a minute.
func (f *fakeOllama) Pull(ctx context.Context, name string, fn func(ollama.PullProgress)) error {
	m, ok := f.models[name]
	if !ok {
		return &ollama.APIError{Status: 404, Message: "pull model manifest: file does not exist"}
	}
	sleep := func(d time.Duration) error {
		select {
		case <-time.After(d):
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	fn(ollama.PullProgress{Status: "pulling manifest"})
	if err := sleep(600 * time.Millisecond); err != nil {
		return err
	}
	digest := "sha256:" + strings.Repeat("ab", 32)
	const steps = 120
	for i := 0; i <= steps; i++ {
		fn(ollama.PullProgress{Status: "pulling " + digest[7:19], Digest: digest, Total: m.Weights, Completed: m.Weights * uint64(i) / steps})
		if err := sleep(500 * time.Millisecond); err != nil {
			return err
		}
	}
	for _, s := range []string{"verifying sha256 digest", "writing manifest", "success"} {
		fn(ollama.PullProgress{Status: s})
		if err := sleep(300 * time.Millisecond); err != nil {
			return err
		}
	}
	f.mu.Lock()
	f.add(name)
	f.mu.Unlock()
	return nil
}

const demoReply = "Local models trade some quality for privacy and zero cost per token. " +
	"On this machine an 8B model at 4-bit quantisation fits in the GPU's 8 GiB with room for an 8k context, " +
	"so replies arrive at a comfortable reading speed. Larger contexts spill into system RAM and slow down."

func (f *fakeOllama) Chat(ctx context.Context, req ollama.ChatRequest, fn func(ollama.ChatChunk)) error {
	sleep := func(d time.Duration) error {
		select {
		case <-time.After(d):
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if err := sleep(900 * time.Millisecond); err != nil { // "loading"
		return err
	}
	if strings.HasPrefix(req.Model, "qwen3") {
		for _, w := range strings.Fields("The user asks a question; answer briefly and concretely.") {
			fn(ollama.ChatChunk{Message: ollama.Message{Role: "assistant", Thinking: w + " "}})
			if err := sleep(25 * time.Millisecond); err != nil {
				return err
			}
		}
	}
	words, reason := strings.Fields(demoReply), "stop"
	if n := req.MaxTokens * 3 / 4; n > 0 && n < len(words) {
		words, reason = words[:n], "length"
	}
	for i, w := range words {
		if i > 0 {
			w = " " + w
		}
		fn(ollama.ChatChunk{Message: ollama.Message{Role: "assistant", Content: w}})
		if err := sleep(f.pace); err != nil {
			return err
		}
	}
	prompt := 0
	for _, m := range req.Messages {
		prompt += len(strings.Fields(m.Content)) * 4 / 3
	}
	fn(ollama.ChatChunk{Done: true, DoneReason: reason, PromptEvalCount: prompt + 20, PromptEvalDuration: int64(120 * time.Millisecond),
		EvalCount: len(words) * 4 / 3, EvalDuration: int64(len(words)) * int64(f.pace)})

	f.mu.Lock()
	defer f.mu.Unlock()
	if !slices.ContainsFunc(f.running, func(r ollama.Running) bool { return r.Name == req.Model }) {
		f.running = append(f.running, ollama.Running{Name: req.Model, Size: f.models[req.Model].Weights + gib,
			ExpiresAt: f.now().Add(5 * time.Minute), ContextLength: req.NumCtx})
	}
	return nil
}
