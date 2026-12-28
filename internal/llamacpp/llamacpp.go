// Package llamacpp runs llama.cpp's llama-server for Tokpit, in router mode,
// serving the models Ollama already downloaded. The server outlives Tokpit;
// a small state file remembers how to find and stop it.
package llamacpp

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/braankoo/Tokpit/internal/config"
)

// DefaultPort is the first port Tokpit tries; it moves up when that is busy.
const DefaultPort = 9931

// maxModels bounds how many models the server keeps in memory. Tokpit checks
// that each one fits before loading it; this limits other clients, which
// can make the server load models by just asking for them.
const maxModels = 4

// Model is one model to serve.
type Model struct {
	Name string // the name clients ask for, e.g. "qwen3:8b"
	Path string // GGUF file
	Ctx  int    // context size; 0 lets llama.cpp choose (the trained size)
}

// Server describes a llama-server Tokpit started.
type Server struct {
	PID     int       `json:"pid"`
	Port    int       `json:"port"`
	Started time.Time `json:"started"`
	Log     string    `json:"log"`
	Models  int       `json:"models"`
}

// URL is the server's address.
func (s Server) URL() string { return "http://127.0.0.1:" + strconv.Itoa(s.Port) }

// ─── Ollama's models ──────────────────────────────────────────────────────

// OllamaModels maps Ollama model names to their GGUF files, read from the
// manifests in an Ollama models directory. Models whose files cannot be
// read are left out.
func OllamaModels(modelsDir string) map[string]string {
	out := map[string]string{}
	root := filepath.Join(modelsDir, "manifests")
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		rel, _ := filepath.Rel(root, p)
		parts := strings.Split(filepath.ToSlash(rel), "/")
		if len(parts) != 4 { // host/namespace/model/tag
			return nil
		}
		name := parts[2] + ":" + parts[3]
		switch {
		case parts[0] != "registry.ollama.ai":
			name = strings.Join(parts[:3], "/") + ":" + parts[3]
		case parts[1] != "library":
			name = parts[1] + "/" + name
		}
		if blob := modelBlob(p, modelsDir); blob != "" {
			out[name] = blob
		}
		return nil
	})
	return out
}

func modelBlob(manifest, modelsDir string) string {
	b, err := os.ReadFile(manifest)
	if err != nil {
		return ""
	}
	var m struct {
		Layers []struct {
			MediaType string `json:"mediaType"`
			Digest    string `json:"digest"`
		} `json:"layers"`
	}
	if json.Unmarshal(b, &m) != nil {
		return ""
	}
	for _, l := range m.Layers {
		if l.MediaType != "application/vnd.ollama.image.model" {
			continue
		}
		p := filepath.Join(modelsDir, "blobs", strings.Replace(l.Digest, ":", "-", 1))
		if f, err := os.Open(p); err == nil {
			f.Close()
			return p
		}
	}
	return ""
}

// ─── Preset ───────────────────────────────────────────────────────────────

var unsafeSection = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// Preset renders the router's INI file. Section names are sanitised; the
// real name is set as alias, since llama.cpp rewrites some section names.
func Preset(models []Model) string {
	ms := slices.Clone(models)
	slices.SortFunc(ms, func(a, b Model) int { return strings.Compare(a.Name, b.Name) })
	var b strings.Builder
	b.WriteString("; Written by Tokpit. Changes are lost when Tokpit restarts llama.cpp.\n")
	seen := map[string]bool{}
	for _, m := range ms {
		if strings.ContainsAny(m.Path, "\n\r") || strings.ContainsAny(m.Name, "\n\r") {
			continue
		}
		sec := unsafeSection.ReplaceAllString(m.Name, "-")
		for seen[sec] {
			sec += "_"
		}
		seen[sec] = true
		fmt.Fprintf(&b, "\n[%s]\nmodel = %s\nalias = %s\n", sec, m.Path, m.Name)
		if m.Ctx > 0 {
			fmt.Fprintf(&b, "ctx-size = %d\n", m.Ctx)
		}
	}
	return b.String()
}

// ─── Process ──────────────────────────────────────────────────────────────

// Manager starts and stops the server; Dir holds its files.
type Manager struct{ Dir string }

// Default is the manager for Tokpit's own server files.
func Default() Manager {
	d := config.DataDir()
	if d == "" {
		return Manager{}
	}
	return Manager{Dir: filepath.Join(d, "llama-server")}
}

func (m Manager) statePath() string { return filepath.Join(m.Dir, "server.json") }

func (m Manager) presetPath() string { return filepath.Join(m.Dir, "models.ini") }

// WritePreset saves the models to serve. A running server picks the change
// up with Client.Reload.
func (m Manager) WritePreset(models []Model) error {
	return os.WriteFile(m.presetPath(), []byte(Preset(models)), 0o644)
}

// Running returns the server Tokpit started, if it is still alive.
func (m Manager) Running() (Server, bool) {
	if m.Dir == "" {
		return Server{}, false
	}
	b, err := os.ReadFile(m.statePath())
	if err != nil {
		return Server{}, false
	}
	var s Server
	if json.Unmarshal(b, &s) != nil || s.PID <= 0 || !isLlamaServer(s.PID) {
		return Server{}, false
	}
	return s, true
}

// Start launches llama-server in its own session, so it keeps running
// after Tokpit exits, listening on 127.0.0.1 only.
func (m Manager) Start(bin string, models []Model) (Server, error) {
	if s, ok := m.Running(); ok {
		return s, nil
	}
	if m.Dir == "" {
		return Server{}, errors.New("no data directory for the server's files")
	}
	if len(models) == 0 {
		return Server{}, errors.New("there are no models to serve: install one with Ollama first")
	}
	if err := os.MkdirAll(m.Dir, 0o755); err != nil {
		return Server{}, err
	}
	if err := m.WritePreset(models); err != nil {
		return Server{}, err
	}
	port, err := freePort(DefaultPort, 20)
	if err != nil {
		return Server{}, err
	}
	logPath := filepath.Join(m.Dir, "llama-server.log")
	logf, err := os.Create(logPath)
	if err != nil {
		return Server{}, err
	}
	defer logf.Close()

	cmd := exec.Command(bin,
		"--models-preset", m.presetPath(),
		"--models-max", strconv.Itoa(maxModels),
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
	)
	cmd.Stdout, cmd.Stderr = logf, logf
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		return Server{}, err
	}
	s := Server{PID: cmd.Process.Pid, Port: port, Started: time.Now(), Log: logPath, Models: len(models)}
	go cmd.Wait() // reap it if it dies while Tokpit runs

	b, _ := json.Marshal(s)
	if err := os.WriteFile(m.statePath(), b, 0o644); err != nil {
		syscall.Kill(-s.PID, syscall.SIGTERM)
		return Server{}, err
	}
	return s, nil
}

// Stop ends the server and the model processes it started (they share
// its process group).
func (m Manager) Stop() error {
	s, ok := m.Running()
	os.Remove(m.statePath())
	if !ok {
		return nil
	}
	if err := syscall.Kill(-s.PID, syscall.SIGTERM); err != nil && !errors.Is(err, syscall.ESRCH) {
		return err
	}
	// Wait for the whole group: model processes exit after the router.
	for range 50 {
		if syscall.Kill(-s.PID, 0) != nil {
			return nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	syscall.Kill(-s.PID, syscall.SIGKILL)
	return nil
}

func alive(pid int) bool { return syscall.Kill(pid, 0) == nil }

// isLlamaServer checks that pid is still llama-server, not a reused PID.
func isLlamaServer(pid int) bool {
	if !alive(pid) {
		return false
	}
	if b, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid)); err == nil {
		return strings.Contains(string(b), "llama-server")
	}
	out, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "comm=").Output() // macOS
	return err == nil && strings.Contains(string(out), "llama-server")
}

func freePort(from, tries int) (int, error) {
	for p := from; p < from+tries; p++ {
		l, err := net.Listen("tcp", "127.0.0.1:"+strconv.Itoa(p))
		if err == nil {
			l.Close()
			return p, nil
		}
	}
	return 0, fmt.Errorf("ports %d–%d are all busy", from, from+tries-1)
}
