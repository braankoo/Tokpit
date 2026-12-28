package ui

import (
	"slices"
	"strings"
	"testing"

	"github.com/braankoo/Tokpit/internal/backend"
)

func TestToggleHomebrewOllama(t *testing.T) {
	t.Parallel()
	const info = "services info ollama --json"
	for _, c := range []struct {
		name, info string
		state      backend.State
		want       []string
		wantErr    string
	}{
		{name: "start", state: backend.Installed, want: []string{"services start ollama"}},
		{name: "stop", state: backend.Running, info: `[{"running": true}]`, want: []string{info, "services stop ollama"}},
		{name: "started by hand", state: backend.Running, info: `[{"running": false}]`, want: []string{info}, wantErr: "not started by Homebrew"},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			a := demoApp(t, 120, 40)
			var calls []string
			a.env.RunQuiet = func(name string, args ...string) (string, error) {
				if name != "brew" {
					t.Errorf("ran %s", name)
				}
				calls = append(calls, strings.Join(args, " "))
				return c.info, nil
			}
			a.panel = pRuntimes
			for i := range a.st.Report.Backends {
				if b := &a.st.Report.Backends[i]; b.ID == "ollama" {
					b.Service, b.State = "brew", c.state
				}
			}
			b, ok := a.selectedBackend()
			if !ok || b.ID != "ollama" {
				t.Fatalf("selected %+v", b)
			}
			if !canToggleRuntime(a) {
				t.Fatal("s should be offered")
			}
			msg, ok := a.toggleRuntime()().(runtimeStartedMsg)
			if !ok {
				t.Fatal("no result")
			}
			if !slices.Equal(calls, c.want) {
				t.Errorf("ran %q, want %q", calls, c.want)
			}
			if c.wantErr == "" && msg.err != nil || c.wantErr != "" && (msg.err == nil || !strings.Contains(msg.err.Error(), c.wantErr)) {
				t.Errorf("err = %v, want %q", msg.err, c.wantErr)
			}
		})
	}
}
