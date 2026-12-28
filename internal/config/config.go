// Package config stores user settings. It holds no secrets.
package config

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
)

const appName = "tokpit"

// ModelSettings are remembered per model.
type ModelSettings struct {
	Ctx    int    `json:"ctx,omitempty"`
	Runner string `json:"runner,omitempty"` // backend ID, e.g. "llamacpp"
}

// Config is the user's settings file.
type Config struct {
	// ReserveBytes is memory kept free for the OS and other apps;
	// 0 means automatic (10% of RAM, at least 2 GiB).
	ReserveBytes uint64                   `json:"reserve_bytes"`
	Models       map[string]ModelSettings `json:"models,omitempty"`

	// AgentDir is the folder the coding agent last worked in.
	AgentDir string `json:"agent_dir,omitempty"`

	path string
}

// Path returns the settings file location:
// ~/.config/tokpit/config.json on Linux, ~/Library/Application Support/tokpit on macOS.
func Path() (string, error) {
	dir, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, appName, "config.json"), nil
}

// CacheDir returns the cache location, or "" if there is none.
func CacheDir() string {
	dir, err := os.UserCacheDir()
	if err != nil {
		return ""
	}
	return filepath.Join(dir, appName)
}

// DataDir is where Tokpit keeps what it installs, such as runtimes:
// $XDG_DATA_HOME/tokpit or ~/.local/share/tokpit on Linux, and
// ~/Library/Application Support/tokpit on macOS.
func DataDir() string {
	if runtime.GOOS == "darwin" {
		if dir, err := os.UserConfigDir(); err == nil { // ~/Library/Application Support
			return filepath.Join(dir, appName)
		}
		return ""
	}
	if d := os.Getenv("XDG_DATA_HOME"); filepath.IsAbs(d) {
		return filepath.Join(d, appName)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".local", "share", appName)
}

// RuntimeDir is where Tokpit installs the runtime id, e.g. "llama.cpp".
func RuntimeDir(id string) string {
	d := DataDir()
	if d == "" {
		return ""
	}
	return filepath.Join(d, "runtimes", id)
}

// Load reads the settings; a missing file gives defaults.
func Load() (*Config, error) {
	p, err := Path()
	if err != nil {
		return &Config{}, err
	}
	c := &Config{path: p}
	b, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return c, nil
	}
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(b, c); err != nil {
		return &Config{path: p}, err
	}
	return c, nil
}

// ModelCtx returns the remembered context for a model, 0 if none.
func (c *Config) ModelCtx(model string) int {
	return c.Models[model].Ctx
}

// SetModelCtx remembers a context for a model.
func (c *Config) SetModelCtx(model string, ctx int) {
	if c.Models == nil {
		c.Models = map[string]ModelSettings{}
	}
	s := c.Models[model]
	s.Ctx = ctx
	c.Models[model] = s
}

// ModelRunner returns the runner chosen for a model, "" if none.
func (c *Config) ModelRunner(model string) string {
	return c.Models[model].Runner
}

// SetModelRunner remembers which runner a model uses.
func (c *Config) SetModelRunner(model, runner string) {
	if c.Models == nil {
		c.Models = map[string]ModelSettings{}
	}
	s := c.Models[model]
	s.Runner = runner
	c.Models[model] = s
}

// Save writes the settings atomically.
func (c *Config) Save() error {
	if c.path == "" {
		p, err := Path()
		if err != nil {
			return err
		}
		c.path = p
	}
	b, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(c.path), 0o755); err != nil {
		return err
	}
	tmp := c.path + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, c.path)
}
