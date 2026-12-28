package agent

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestCommand(t *testing.T) {
	ext, dir := filepath.Join(t.TempDir(), "pi"), t.TempDir()
	cmd, err := command("/x/pi", ext, Session{Dir: dir, URL: "http://127.0.0.1:9931/", Model: "qwen3:4b", Name: "qwen3:4b", Ctx: 32768})
	if err != nil {
		t.Fatal(err)
	}
	if cmd.Dir != dir {
		t.Errorf("dir = %s", cmd.Dir)
	}
	if !strings.HasSuffix(strings.Join(cmd.Args, " "), "--provider tokpit --model qwen3:4b") {
		t.Errorf("args = %q", cmd.Args)
	}
	for _, want := range []string{"TOKPIT_AGENT_URL=http://127.0.0.1:9931/v1", "TOKPIT_AGENT_CTX=32768"} {
		if !slices.Contains(cmd.Env, want) {
			t.Errorf("environment lacks %s", want)
		}
	}
	if _, err := os.Stat(filepath.Join(ext, "provider.js")); err != nil {
		t.Error(err)
	}
	if _, err := command("", ext, Session{}); err == nil {
		t.Error("a missing Pi must be an error")
	}
}

func TestExpandDir(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	os.Mkdir(filepath.Join(home, "p"), 0o755)
	os.WriteFile(filepath.Join(home, "file"), nil, 0o644)
	if got, err := ExpandDir(" ~/p "); err != nil || got != filepath.Join(home, "p") {
		t.Errorf("got %q, %v", got, err)
	}
	for _, bad := range []string{"", "~/none", "~/file"} {
		if got, err := ExpandDir(bad); err == nil {
			t.Errorf("ExpandDir(%q) = %q, want an error", bad, got)
		}
	}
}
