// Package backend finds local LLM runtimes on a machine that may have none.
package backend

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/braankoo/Tokpit/internal/config"
	"github.com/braankoo/Tokpit/internal/llamacpp"
	"github.com/braankoo/Tokpit/internal/ollama"
)

// State is how far a backend is set up.
type State int

const (
	NotInstalled State = iota
	Installed          // present but not answering
	Running
)

func (s State) String() string {
	switch s {
	case Installed:
		return "installed, not running"
	case Running:
		return "running"
	}
	return "not installed"
}

// Backend is one detected runtime.
type Backend struct {
	ID        string
	Name      string
	State     State
	Binary    string
	Endpoint  string
	Version   string
	Service   string // how it is managed: systemd, app, docker…
	Models    int    // models the server reports; -1 if unknown
	ModelDirs []string
	Hint      string // what the user can do next
	Warnings  []string
	// Optional backends are listed only when found.
	Optional bool
}

// Report is the result of a scan.
type Report struct {
	Backends []Backend
	// HFCache is the Hugging Face cache directory, if present, with the
	// number of model repositories in it.
	HFCache       string
	HFCacheModels int
	Warnings      []string
}

// Find returns the backend with the given ID.
func (r Report) Find(id string) (Backend, bool) {
	for _, b := range r.Backends {
		if b.ID == id {
			return b, true
		}
	}
	return Backend{}, false
}

// Visible returns the backends worth listing: the main ones always, the
// optional ones only when found.
func (r Report) Visible() []Backend {
	var out []Backend
	for _, b := range r.Backends {
		if !b.Optional || b.State != NotInstalled {
			out = append(out, b)
		}
	}
	return out
}

type probeResult struct {
	version string
	models  int
}

type spec struct {
	id, name   string
	optional   bool
	onlyOS     string
	bins       []string
	extraBins  []string // absolute or ~/ paths
	apps       []string // macOS bundles
	unit       string   // systemd unit
	images     []string // docker image prefixes
	endpoints  func() []string
	probe      func(ctx context.Context, base string) (probeResult, bool)
	modelDirs  func() []string
	hintAbsent string
	hintStart  func(b Backend) string
}

var probeClient = &http.Client{Timeout: 900 * time.Millisecond}

func specs() []spec {
	home, _ := os.UserHomeDir()
	h := func(p string) string { return filepath.Join(home, p) }
	return []spec{
		{
			id: "ollama", name: "Ollama",
			bins:      []string{"ollama"},
			extraBins: []string{"/usr/local/bin/ollama", "/opt/homebrew/bin/ollama", "/usr/bin/ollama", "/Applications/Ollama.app/Contents/Resources/ollama"},
			apps:      []string{"/Applications/Ollama.app"},
			unit:      "ollama",
			images:    []string{"ollama/ollama"},
			endpoints: func() []string { return []string{localOllamaURL()} },
			probe:     probeOllama,
			modelDirs: func() []string {
				dirs := []string{h(".ollama/models"), "/usr/share/ollama/.ollama/models", "/var/lib/ollama/.ollama/models"}
				if v := os.Getenv("OLLAMA_MODELS"); v != "" {
					dirs = append([]string{v}, dirs...)
				}
				return dirs
			},
			hintAbsent: ollamaInstallHint(),
			hintStart: func(b Backend) string {
				switch b.Service {
				case "systemd":
					return "sudo systemctl start ollama"
				case "app":
					return "open -a Ollama"
				case "brew":
					return "brew services start ollama"
				case "docker":
					return "docker start <ollama container>"
				}
				return "ollama serve"
			},
		},
		{
			id: "llamacpp", name: "llama.cpp",
			bins: []string{"llama-server", "llama-cli"},
			extraBins: []string{"/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server", h(".local/bin/llama-server"),
				filepath.Join(config.RuntimeDir("llama.cpp"), "current", "llama-server")}, // installed by Tokpit
			endpoints: func() []string {
				var urls []string
				if s, ok := llamacpp.Default().Running(); ok {
					urls = append(urls, s.URL())
				}
				return append(urls, fmt.Sprintf("http://127.0.0.1:%d", llamacpp.DefaultPort), "http://127.0.0.1:8080")
			},
			probe: probeLlamaCpp,
			modelDirs: func() []string {
				if runtime.GOOS == "darwin" {
					return []string{h("Library/Caches/llama.cpp")}
				}
				return []string{h(".cache/llama.cpp")}
			},
			hintStart: func(Backend) string { return "llama-server -m <model.gguf>" },
		},
		{
			id: "lmstudio", name: "LM Studio",
			bins:      []string{"lms"},
			extraBins: []string{h(".lmstudio/bin/lms"), h(".cache/lm-studio/bin/lms")},
			apps:      []string{"/Applications/LM Studio.app"},
			endpoints: fixed("http://127.0.0.1:1234"),
			probe:     probeLMStudio,
			modelDirs: func() []string { return []string{h(".lmstudio/models"), h(".cache/lm-studio/models")} },
			hintStart: func(Backend) string { return "lms server start" },
		},
		{
			id: "vllm", name: "vLLM", onlyOS: "linux",
			bins:      []string{"vllm"},
			images:    []string{"vllm/vllm-openai"},
			endpoints: fixed("http://127.0.0.1:8000"),
			probe:     probeVLLM,
			hintStart: func(Backend) string { return "vllm serve <model>" },
		},
		{
			id: "mlx", name: "MLX (mlx-lm)", onlyOS: "darwin",
			bins:      []string{"mlx_lm.server"},
			hintStart: func(Backend) string { return "mlx_lm.server --model <repo>  (full support planned)" },
		},
		{
			id: "koboldcpp", name: "KoboldCpp", optional: true,
			bins:      []string{"koboldcpp"},
			endpoints: fixed("http://127.0.0.1:5001"),
			probe:     probeKobold,
		},
		{
			id: "jan", name: "Jan", optional: true,
			apps:      []string{"/Applications/Jan.app"},
			endpoints: fixed("http://127.0.0.1:1337"),
			probe:     probeOpenAI,
		},
	}
}

// genericPorts are checked for unknown OpenAI-compatible servers.
var genericPorts = []string{"8080", "8000", "5000", "1234", "1337"}

func fixed(urls ...string) func() []string { return func() []string { return urls } }

func ollamaInstallHint() string {
	if runtime.GOOS == "darwin" {
		return "brew install ollama   or download the app from https://ollama.com/download"
	}
	return "curl -fsSL https://ollama.com/install.sh | sh"
}

// Detect scans the machine. It returns within about two seconds.
func Detect(ctx context.Context) Report {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	containers := dockerContainers(ctx)
	var all []spec
	for _, s := range specs() {
		if s.onlyOS == "" || s.onlyOS == runtime.GOOS {
			all = append(all, s)
		}
	}

	out := make([]Backend, len(all))
	var wg sync.WaitGroup
	for i, s := range all {
		wg.Go(func() { out[i] = detectOne(ctx, s, containers) })
	}

	var generic []Backend
	var hfDir string
	var hfCount int
	wg.Go(func() { hfDir, hfCount = hfCache() })
	wg.Wait()

	claimed := map[string]bool{}
	for _, b := range out {
		if b.State == Running {
			claimed[portOf(b.Endpoint)] = true
		}
	}
	var gmu sync.Mutex
	for _, port := range genericPorts {
		if claimed[port] {
			continue
		}
		wg.Go(func() {
			base := "http://127.0.0.1:" + port
			if r, ok := probeOpenAI(ctx, base); ok {
				gmu.Lock()
				generic = append(generic, Backend{
					ID: "openai:" + port, Name: "OpenAI-compatible server", State: Running,
					Endpoint: base, Models: r.models, Optional: true,
				})
				gmu.Unlock()
			}
		})
	}
	wg.Wait()
	slices.SortFunc(generic, func(a, b Backend) int { return strings.Compare(a.Endpoint, b.Endpoint) })

	rep := Report{Backends: append(out, generic...), HFCache: hfDir, HFCacheModels: hfCount}
	for i := range rep.Backends {
		b := &rep.Backends[i]
		if b.State == Running {
			if w := exposureWarning(b); w != "" {
				b.Warnings = append(b.Warnings, w)
			}
		}
		if b.ID == "ollama" && b.Service == "docker" && runtime.GOOS == "darwin" {
			b.Warnings = append(b.Warnings, "Ollama runs in Docker: on macOS containers have no GPU access, so models run on the CPU only.")
		}
	}
	if host, ok := remoteOllamaHost(); ok {
		rep.Warnings = append(rep.Warnings, "OLLAMA_HOST points to another machine ("+host+
			"). Tokpit manages only this machine, so it checked the local default address instead.")
	}
	if b, ok := rep.Find("ollama"); ok && b.State == NotInstalled && !anyRunning(rep.Backends) {
		rep.Warnings = append(rep.Warnings, "No LLM runtime found. Ollama is the easiest start: "+b.Hint)
	}
	return rep
}

// localOllamaURL is the Ollama address from OLLAMA_HOST when it is on this
// machine, else the default local address. Tokpit judges fit with this machine's
// memory, so a server elsewhere must not be mistaken for a local one.
func localOllamaURL() string {
	if base := ollama.BaseURL(); isLocalURL(base) {
		return base
	}
	return "http://127.0.0.1:" + ollama.DefaultPort
}

// remoteOllamaHost returns the host OLLAMA_HOST names if it is not local.
func remoteOllamaHost() (string, bool) {
	base := ollama.BaseURL()
	if isLocalURL(base) {
		return "", false
	}
	u, _ := url.Parse(base)
	return u.Host, true
}

// isLocalURL reports whether base points to this machine: loopback, one of
// its own interface addresses, or its own hostname. No DNS lookups.
func isLocalURL(base string) bool {
	u, err := url.Parse(base)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	if host == "localhost" || strings.HasSuffix(host, ".localhost") {
		return true
	}
	if name, err := os.Hostname(); err == nil && strings.EqualFold(host, name) {
		return true
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return false
	}
	if ip.IsLoopback() || ip.IsUnspecified() {
		return true
	}
	addrs, _ := net.InterfaceAddrs()
	for _, a := range addrs {
		if n, ok := a.(*net.IPNet); ok && n.IP.Equal(ip) {
			return true
		}
	}
	return false
}

func anyRunning(bs []Backend) bool {
	for _, b := range bs {
		if b.State == Running {
			return true
		}
	}
	return false
}

func detectOne(ctx context.Context, s spec, containers []container) Backend {
	b := Backend{ID: s.id, Name: s.name, Models: -1, Optional: s.optional}

	b.Binary = findBinary(s.bins, s.extraBins)
	for _, app := range s.apps {
		if runtime.GOOS == "darwin" && exists(app) {
			b.Service = "app"
		}
	}
	if s.id == "ollama" && b.Service == "" && runtime.GOOS == "darwin" && fromHomebrew(b.Binary, "ollama") {
		b.Service = "brew"
	}
	if s.unit != "" && runtime.GOOS == "linux" && systemdUnitLoaded(ctx, s.unit) {
		b.Service = "systemd"
	}
	for _, c := range containers {
		for _, img := range s.images {
			if strings.HasPrefix(c.image, img) {
				b.Service = "docker"
			}
		}
	}
	if s.modelDirs != nil {
		for _, d := range s.modelDirs() {
			if exists(d) && !slices.Contains(b.ModelDirs, d) {
				b.ModelDirs = append(b.ModelDirs, d)
			}
		}
	}
	if b.Binary != "" || b.Service != "" {
		b.State = Installed
	}

	if s.probe != nil && s.endpoints != nil {
		for _, base := range s.endpoints() {
			if r, ok := s.probe(ctx, base); ok {
				b.State, b.Endpoint, b.Version, b.Models = Running, base, r.version, r.models
				break
			}
		}
	}

	if s.id == "llamacpp" && b.State == Running {
		if srv, ok := llamacpp.Default().Running(); ok && srv.URL() == b.Endpoint {
			b.Service = "tokpit"
		}
	}

	switch b.State {
	case NotInstalled:
		b.Hint = s.hintAbsent
	case Installed:
		if s.hintStart != nil {
			b.Hint = s.hintStart(b)
		}
	}
	return b
}

func findBinary(names, extra []string) string {
	for _, n := range names {
		if p, err := exec.LookPath(n); err == nil {
			return p
		}
	}
	for _, p := range extra {
		if st, err := os.Stat(p); err == nil && !st.IsDir() && st.Mode()&0o111 != 0 {
			return p
		}
	}
	return ""
}

// fromHomebrew tells whether a command belongs to a Homebrew formula: brew
// links it into its bin folder from Cellar/<formula>/<version>.
func fromHomebrew(bin, formula string) bool {
	if bin == "" {
		return false
	}
	p, err := filepath.EvalSymlinks(bin)
	return err == nil && strings.Contains(p, "/Cellar/"+formula+"/")
}

// exists treats "permission denied" as present: model folders of system
// services are often not readable by the user.
func exists(p string) bool {
	_, err := os.Stat(p)
	return err == nil || errors.Is(err, fs.ErrPermission)
}

func systemdUnitLoaded(ctx context.Context, unit string) bool {
	if _, err := exec.LookPath("systemctl"); err != nil {
		return false
	}
	out, err := exec.CommandContext(ctx, "systemctl", "show", "-p", "LoadState", "--value", unit+".service").Output()
	return err == nil && strings.TrimSpace(string(out)) == "loaded"
}

type container struct{ image, state string }

func dockerContainers(ctx context.Context) []container {
	if _, err := exec.LookPath("docker"); err != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(ctx, "docker", "ps", "-a", "--format", "{{.Image}}|{{.State}}").Output()
	if err != nil {
		return nil // not running, or no permission
	}
	var cs []container
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if img, state, ok := strings.Cut(line, "|"); ok {
			cs = append(cs, container{img, state})
		}
	}
	return cs
}

func hfCache() (string, int) {
	dir := os.Getenv("HF_HUB_CACHE")
	if dir == "" {
		home := os.Getenv("HF_HOME")
		if home == "" {
			h, _ := os.UserHomeDir()
			home = filepath.Join(h, ".cache", "huggingface")
		}
		dir = filepath.Join(home, "hub")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", 0
	}
	n := 0
	for _, e := range entries {
		if e.IsDir() && strings.HasPrefix(e.Name(), "models--") {
			n++
		}
	}
	return dir, n
}

func portOf(base string) string {
	u, err := url.Parse(base)
	if err != nil {
		return ""
	}
	return u.Port()
}

// getJSON fetches a small JSON document; ok is false on any failure.
func getJSON(ctx context.Context, u string, v any) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return false
	}
	resp, err := probeClient.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(v) == nil
}

func probeOllama(ctx context.Context, base string) (probeResult, bool) {
	var v struct {
		Version string `json:"version"`
	}
	if !getJSON(ctx, base+"/api/version", &v) || v.Version == "" {
		return probeResult{}, false
	}
	r := probeResult{version: v.Version, models: -1}
	var tags struct {
		Models []json.RawMessage `json:"models"`
	}
	if getJSON(ctx, base+"/api/tags", &tags) {
		r.models = len(tags.Models)
	}
	return r, true
}

func probeLlamaCpp(ctx context.Context, base string) (probeResult, bool) {
	var v map[string]json.RawMessage
	if !getJSON(ctx, base+"/props", &v) {
		return probeResult{}, false
	}
	if _, ok := v["default_generation_settings"]; !ok {
		return probeResult{}, false
	}
	r := probeResult{models: 1}
	_ = json.Unmarshal(v["build_info"], &r.version)
	var role string
	_ = json.Unmarshal(v["role"], &role)
	if role == "router" { // serves many models, loaded on demand
		var list struct {
			Data []json.RawMessage `json:"data"`
		}
		r.models = -1
		if getJSON(ctx, base+"/v1/models", &list) {
			r.models = len(list.Data)
		}
	}
	return r, true
}

func probeLMStudio(ctx context.Context, base string) (probeResult, bool) {
	var v struct {
		Data []json.RawMessage `json:"data"`
	}
	if !getJSON(ctx, base+"/api/v0/models", &v) || v.Data == nil {
		return probeResult{}, false
	}
	return probeResult{models: len(v.Data)}, true
}

func probeVLLM(ctx context.Context, base string) (probeResult, bool) {
	var v struct {
		Version string `json:"version"`
	}
	if !getJSON(ctx, base+"/version", &v) || v.Version == "" {
		return probeResult{}, false
	}
	r := probeResult{version: v.Version, models: -1}
	if m, ok := probeOpenAI(ctx, base); ok {
		r.models = m.models
	}
	return r, true
}

func probeKobold(ctx context.Context, base string) (probeResult, bool) {
	var v struct {
		Result string `json:"result"`
	}
	if !getJSON(ctx, base+"/api/v1/model", &v) || v.Result == "" {
		return probeResult{}, false
	}
	var ver struct {
		Version string `json:"version"`
	}
	getJSON(ctx, base+"/api/extra/version", &ver)
	return probeResult{version: ver.Version, models: 1}, true
}

func probeOpenAI(ctx context.Context, base string) (probeResult, bool) {
	var v struct {
		Data []json.RawMessage `json:"data"`
	}
	if !getJSON(ctx, base+"/v1/models", &v) || v.Data == nil {
		return probeResult{}, false
	}
	return probeResult{models: len(v.Data)}, true
}
