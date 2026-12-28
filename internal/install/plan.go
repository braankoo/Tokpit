// Package install knows how to install each runtime on this machine: which
// official method applies, what it runs, and whether it needs a password.
// It never runs anything by itself; the interface shows the plan first.
package install

import (
	"os"
	"os/exec"
	"path/filepath"

	"github.com/braankoo/Tokpit/internal/sysinfo"
)

// Kind is how a method installs.
type Kind int

const (
	// Terminal runs Command in the terminal, with Tokpit suspended, so the
	// user sees the output and can type a password.
	Terminal Kind = iota
	// Download fetches a prebuilt release into Tokpit's data directory, in the
	// background, verified by checksum. No password.
	Download
	// Browser opens URL, for desktop apps that ship as installers.
	Browser
)

// Method is one way to install a runtime.
type Method struct {
	Key     string // dialog key
	Label   string
	Kind    Kind
	Command string // Terminal: shown and run verbatim
	URL     string // Browser
	Variant string // Download: release variant, e.g. "ubuntu-vulkan-x64"
	Sudo    bool   // may ask for the user's password
	Note    string
}

// Plan lists the methods for one runtime, best first.
type Plan struct {
	ID, Name string
	Methods  []Method
	// Blocked explains why the runtime cannot be installed here; Methods
	// is then empty.
	Blocked string
	Notes   []string
}

// Machine is what the plan depends on.
type Machine struct {
	OS, Arch string
	NVIDIA   bool // NVIDIA GPU with its own memory
	GPU      bool // any GPU that Vulkan could use
	Vulkan   bool // the Vulkan loader (libvulkan.so.1) is installed
	Tools    map[string]bool
}

// MachineFrom derives a Machine from collected system information and the
// tools found on PATH.
func MachineFrom(s sysinfo.Info) Machine {
	m := Machine{OS: s.OS, Arch: s.Arch, Tools: map[string]bool{}}
	for _, g := range s.GPUs {
		m.GPU = m.GPU || !g.Unified
		m.NVIDIA = m.NVIDIA || (g.Vendor == "NVIDIA" && g.Discrete())
	}
	for _, t := range []string{"brew", "uv", "pipx", "curl", "npm"} {
		_, err := exec.LookPath(t)
		m.Tools[t] = err == nil
	}
	m.Vulkan = hasVulkanLoader()
	return m
}

func hasVulkanLoader() bool {
	for _, pat := range []string{
		"/usr/lib/*/libvulkan.so.1", "/usr/lib64/libvulkan.so.1", "/usr/lib/libvulkan.so.1",
		"/usr/local/lib/libvulkan.so.1",
	} {
		if m, _ := filepath.Glob(pat); len(m) > 0 {
			return true
		}
	}
	_, err := os.Stat("/run/opengl-driver/lib/libvulkan.so.1") // NixOS
	return err == nil
}

const (
	ollamaScript   = "curl -fsSL https://ollama.com/install.sh | sh"
	lmstudioScript = "curl -fsSL https://lmstudio.ai/install.sh | sh"
	lmstudioPage   = "https://lmstudio.ai/download"
)

// PlanFor returns how to install runtime id on m.
func PlanFor(id string, m Machine) Plan {
	switch id {
	case "ollama":
		return ollamaPlan(m)
	case "llamacpp":
		return llamaCppPlan(m)
	case "lmstudio":
		return lmStudioPlan(m)
	case "vllm":
		return pythonToolPlan("vllm", "vLLM", "vllm", m, vllmBlocked(m))
	case "mlx":
		blocked := ""
		if m.OS != "darwin" || m.Arch != "arm64" {
			blocked = "MLX runs only on Macs with Apple Silicon."
		}
		return pythonToolPlan("mlx", "MLX (mlx-lm)", "mlx-lm", m, blocked)
	}
	if id == "pi" {
		return piPlan(m)
	}
	return Plan{ID: id, Name: id, Blocked: "Tokpit does not know how to install this runtime."}
}

// piPlan installs the Pi coding agent, which is an npm package.
func piPlan(m Machine) Plan {
	p := Plan{ID: "pi", Name: "Pi"}
	if m.Tools["npm"] {
		p.Methods = append(p.Methods, Method{Key: "y", Label: "npm", Kind: Terminal,
			Command: "npm install -g @earendil-works/pi-coding-agent",
			Note:    "Needs Node.js 22.19 or newer. Installs into npm's global folder."})
		return p
	}
	p.Blocked = "Pi needs Node.js 22.19 or newer, which includes npm. Install it from https://nodejs.org, then try again."
	return p
}

func ollamaPlan(m Machine) Plan {
	p := Plan{ID: "ollama", Name: "Ollama"}
	script := Method{Key: "y", Label: "official install script", Kind: Terminal, Command: ollamaScript, Sudo: true}
	switch m.OS {
	case "linux":
		script.Note = "Installs to /usr/local and sets up a systemd service that starts Ollama now and at boot."
	case "darwin":
		script.Note = "Installs Ollama.app to /Applications, links the ollama command and starts it."
	}
	if !m.Tools["curl"] {
		p.Blocked = "The install script needs curl, which is not installed."
		return p
	}
	p.Methods = append(p.Methods, script)
	if m.OS == "darwin" && m.Tools["brew"] {
		p.Methods = append(p.Methods, Method{Key: "b", Label: "Homebrew", Kind: Terminal,
			Command: "brew install ollama && brew services start ollama"})
	}
	return p
}

// LlamaCppVariant is the prebuilt llama.cpp build for m, or "" if none.
func LlamaCppVariant(m Machine) string {
	switch {
	case m.OS == "darwin" && m.Arch == "arm64":
		return "macos-arm64" // Metal
	case m.OS == "linux" && (m.Arch == "amd64" || m.Arch == "arm64"):
		arch := map[string]string{"amd64": "x64", "arm64": "arm64"}[m.Arch]
		if m.GPU && m.Vulkan {
			return "ubuntu-vulkan-" + arch
		}
		return "ubuntu-" + arch
	}
	return ""
}

func llamaCppPlan(m Machine) Plan {
	p := Plan{ID: "llamacpp", Name: "llama.cpp"}
	if v := LlamaCppVariant(m); v != "" {
		note := "CPU build."
		switch {
		case v == "macos-arm64":
			note = "Runs on the GPU through Metal."
		case m.GPU && m.Vulkan:
			note = "Vulkan build: runs on this machine's GPU, CPU as fallback."
		case m.GPU:
			note = "CPU build: the GPU needs the Vulkan loader (package libvulkan1 or vulkan-loader) for the faster Vulkan build."
		}
		p.Methods = append(p.Methods, Method{Key: "y", Label: "prebuilt release from GitHub", Kind: Download,
			Variant: v, Note: note + " Goes to Tokpit's data folder; llama-server and llama-cli are linked into ~/.local/bin."})
	}
	if m.Tools["brew"] {
		key := "b"
		if len(p.Methods) == 0 {
			key = "y"
		}
		p.Methods = append(p.Methods, Method{Key: key, Label: "Homebrew", Kind: Terminal, Command: "brew install llama.cpp"})
	}
	if len(p.Methods) == 0 {
		p.Blocked = "There is no prebuilt llama.cpp for " + m.OS + "/" + m.Arch + ". Install Homebrew, then: brew install llama.cpp"
	}
	return p
}

func lmStudioPlan(m Machine) Plan {
	p := Plan{ID: "lmstudio", Name: "LM Studio"}
	if m.Tools["curl"] {
		p.Methods = append(p.Methods, Method{Key: "y", Label: "headless (llmster + lms)", Kind: Terminal,
			Command: lmstudioScript, Note: "Installs the LM Studio server and its lms command into ~/.lmstudio, without the desktop app. No password."})
	}
	if m.OS == "darwin" && m.Tools["brew"] {
		p.Methods = append(p.Methods, Method{Key: "b", Label: "desktop app with Homebrew", Kind: Terminal,
			Command: "brew install --cask lm-studio"})
	}
	p.Methods = append(p.Methods, Method{Key: "w", Label: "desktop app from lmstudio.ai", Kind: Browser,
		URL: lmstudioPage, Note: "Opens the download page in your browser."})
	return p
}

func vllmBlocked(m Machine) string {
	switch {
	case m.OS != "linux":
		return "vLLM runs on Linux only."
	case !m.NVIDIA:
		return "vLLM needs an NVIDIA GPU with CUDA, and this machine has none. Ollama or llama.cpp run here."
	}
	return ""
}

// pythonToolPlan installs a Python package as an isolated command with uv
// or pipx.
func pythonToolPlan(id, name, pkg string, m Machine, blocked string) Plan {
	p := Plan{ID: id, Name: name, Blocked: blocked}
	if blocked != "" {
		return p
	}
	if m.Tools["uv"] {
		p.Methods = append(p.Methods, Method{Key: "y", Label: "uv", Kind: Terminal, Command: "uv tool install " + pkg,
			Note: "Installs into its own environment; no password."})
	}
	if m.Tools["pipx"] {
		key := "p"
		if len(p.Methods) == 0 {
			key = "y"
		}
		p.Methods = append(p.Methods, Method{Key: key, Label: "pipx", Kind: Terminal, Command: "pipx install " + pkg,
			Note: "Installs into its own environment; no password."})
	}
	if len(p.Methods) == 0 {
		p.Blocked = name + " is a Python package. Install uv (https://docs.astral.sh/uv/) or pipx, then press i again."
	}
	return p
}
