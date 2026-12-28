// Package agent starts Pi, a coding agent for the terminal, on a local model.
package agent

import (
	_ "embed"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

//go:embed provider.js
var provider []byte

// Session is one run of Pi.
type Session struct {
	Dir   string // the folder Pi works in
	URL   string // the runner's address, without /v1
	Model string // what the runner calls the model
	Name  string // what the user calls it
	Ctx   int
	// Resume is the file of an earlier session to go on with, "" for a new one.
	Resume string
}

// Find returns Pi's executable, or "" if it is not installed.
func Find() string {
	if p, err := exec.LookPath("pi"); err == nil {
		return p
	}
	// npm may install outside this process's PATH.
	if out, err := exec.Command("npm", "prefix", "-g").Output(); err == nil {
		p := filepath.Join(strings.TrimSpace(string(out)), "bin", "pi")
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
			return p
		}
	}
	return ""
}

// script keeps an error readable before the interface comes back.
const script = `"$@"
s=$?
if [ $s -ne 0 ]; then printf '\nPi ended with an error (exit %d). Press Enter to return to Tokpit. ' $s; read _; fi
exit $s`

// command prepares Pi for s. extDir holds the extension Tokpit hands to Pi.
func command(bin, extDir string, s Session, extra ...string) (*exec.Cmd, error) {
	if bin == "" {
		return nil, errors.New("Pi is not installed")
	}
	if extDir == "" {
		return nil, errors.New("no data directory for Pi's extension")
	}
	if err := os.MkdirAll(extDir, 0o755); err != nil {
		return nil, err
	}
	ext := filepath.Join(extDir, "provider.js")
	if err := os.WriteFile(ext, provider, 0o644); err != nil {
		return nil, err
	}
	args := append([]string{bin, "-e", ext, "--provider", "tokpit", "--model", s.Model}, extra...)
	if s.Resume != "" {
		// Pi would quietly start a new session without them.
		if _, err := os.Stat(s.Resume); err != nil {
			return nil, errors.New("Pi no longer has this conversation")
		}
		if fi, err := os.Stat(s.Dir); err != nil || !fi.IsDir() {
			return nil, errors.New("the folder " + s.Dir + " is gone")
		}
		args = append(args, "--session", s.Resume)
	}
	cmd := exec.Command(args[0], args[1:]...)
	cmd.Dir = s.Dir
	cmd.Env = append(os.Environ(),
		"TOKPIT_AGENT_URL="+strings.TrimSuffix(s.URL, "/")+"/v1",
		"TOKPIT_AGENT_MODEL="+s.Model,
		"TOKPIT_AGENT_NAME="+s.Name,
		"TOKPIT_AGENT_CTX="+strconv.Itoa(s.Ctx))
	return cmd, nil
}

// FullScreen prepares Pi's own interface, which takes over the terminal.
func FullScreen(bin, extDir string, s Session) (*exec.Cmd, error) {
	pi, err := command(bin, extDir, s)
	if err != nil {
		return nil, err
	}
	cmd := exec.Command("sh", append([]string{"-c", script, "tokpit"}, pi.Args...)...)
	cmd.Dir, cmd.Env = pi.Dir, pi.Env
	return cmd, nil
}

// ExpandDir turns what the user typed into an existing folder's full path.
func ExpandDir(s string) (string, error) {
	s = strings.TrimSpace(s)
	if s == "~" || strings.HasPrefix(s, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		s = filepath.Join(home, s[1:])
	}
	if s == "" {
		return "", errors.New("type a folder")
	}
	p, err := filepath.Abs(s)
	if err != nil {
		return "", err
	}
	fi, err := os.Stat(p)
	if err != nil {
		return "", errors.New("there is no folder " + p)
	}
	if !fi.IsDir() {
		return "", errors.New(p + " is not a folder")
	}
	return p, nil
}
