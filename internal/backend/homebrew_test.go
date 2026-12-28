package backend

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFromHomebrew(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	link := func(target, name string) string {
		t.Helper()
		target, name = filepath.Join(dir, target), filepath.Join(dir, name)
		for _, p := range []string{target, name} {
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		if err := os.WriteFile(target, nil, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, name); err != nil {
			t.Fatal(err)
		}
		return name
	}
	for _, c := range []struct {
		name, bin string
		want      bool
	}{
		{"formula", link("Cellar/ollama/0.34.3/bin/ollama", "bin/ollama"), true},
		{"other formula", link("Cellar/other/1.0/bin/ollama", "bin2/ollama"), false},
		{"not brew", link("opt/ollama", "bin3/ollama"), false},
		{"missing", filepath.Join(dir, "nothing"), false},
		{"empty", "", false},
	} {
		if got := fromHomebrew(c.bin, "ollama"); got != c.want {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
}
