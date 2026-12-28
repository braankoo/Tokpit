// Command tokpit is a terminal UI for running local LLMs: it finds the runtimes
// on a machine, shows which models fit and with how much context, and
// installs and runs them.
package main

import (
	"fmt"
	"os"
	"runtime/debug"
	"strings"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/config"
	"github.com/braankoo/Tokpit/internal/install"
	"github.com/braankoo/Tokpit/internal/ui"
)

// version is set at build time with -ldflags "-X main.version=…".
var version = "dev"

const usage = `Tokpit: run local LLMs that fit this machine

Usage:
  tokpit             start the interface
  tokpit --demo      start with a made-up machine and fake Ollama (changes nothing)
  tokpit --version   print the version
  tokpit --help      show this help

Inside: ? lists the keys for where you are.

Settings: %s
`

func main() {
	if version == "dev" { // installed with go install
		if bi, ok := debug.ReadBuildInfo(); ok && bi.Main.Version != "" && bi.Main.Version != "(devel)" {
			version = strings.TrimPrefix(bi.Main.Version, "v")
		}
	}

	demo := false
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "--demo", "demo":
			demo = true
		case "--version", "-v", "version":
			fmt.Println("tokpit", version)
			return
		case "--help", "-h", "help":
			p, _ := config.Path()
			fmt.Printf(usage, p)
			return
		default:
			fmt.Fprintf(os.Stderr, "tokpit: unknown argument %q (try --help)\n", os.Args[1])
			os.Exit(2)
		}
	}

	env := ui.RealEnv(version)
	cfg := &config.Config{}
	if demo {
		env = ui.DemoEnv(version, nil)
	} else {
		if err := config.MoveOld(install.UserBinDir()); err != nil {
			fmt.Fprintln(os.Stderr, "tokpit: could not take over everything from lm:", err)
		}
		var err error
		if cfg, err = config.Load(); err != nil {
			fmt.Fprintln(os.Stderr, "tokpit: settings file ignored:", err)
		}
	}
	if _, err := tea.NewProgram(ui.New(env, cfg)).Run(); err != nil {
		fmt.Fprintln(os.Stderr, "Tokpit:", err)
		os.Exit(1)
	}
}
