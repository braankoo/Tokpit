package config

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestMoveOld(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("uses the XDG folders")
	}
	root := t.TempDir()
	for env, d := range map[string]string{"XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data", "XDG_CACHE_HOME": "cache"} {
		t.Setenv(env, filepath.Join(root, d))
	}
	bin := filepath.Join(root, "bin")
	write := func(p, s string) {
		p = filepath.Join(root, p)
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	read := func(p string) string { b, _ := os.ReadFile(p); return string(b) }
	if err := MoveOld(bin); err != nil { // nothing there yet
		t.Fatal(err)
	}
	write("config/lm/config.json", `{"agent_dir":"/x"}`)
	write("data/lm/conversations/a.json", "chat")
	write("data/lm/runtimes/llama-server", "server")
	write("bin/other", "mine")
	os.Symlink(filepath.Join(root, "data/lm/runtimes/llama-server"), filepath.Join(bin, "llama-server"))

	for range 2 { // the second start finds nothing to do
		if err := MoveOld(bin); err != nil {
			t.Fatal(err)
		}
	}
	if c, _ := Load(); c.AgentDir != "/x" {
		t.Error("settings were not taken over")
	}
	if read(filepath.Join(DataDir(), "conversations/a.json")) != "chat" {
		t.Error("conversations were not taken over")
	}
	if read(filepath.Join(root, "data/lm/conversations/a.json")) != "chat" {
		t.Error("the old path must still work for a running server")
	}
	if to, _ := os.Readlink(filepath.Join(bin, "llama-server")); to != filepath.Join(DataDir(), "runtimes/llama-server") {
		t.Errorf("command links to %s", to)
	}
	if read(filepath.Join(bin, "other")) != "mine" {
		t.Error("other commands must stay")
	}

	// Existing Tokpit data is never replaced.
	write("cache/lm/x", "old")
	write("cache/tokpit/x", "new")
	if err := MoveOld(bin); err != nil || read(filepath.Join(CacheDir(), "x")) != "new" {
		t.Error("overwrote", err)
	}
}
