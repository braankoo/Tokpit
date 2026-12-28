package install

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func tools(names ...string) map[string]bool {
	m := map[string]bool{}
	for _, n := range names {
		m[n] = true
	}
	return m
}

func TestLlamaCppVariant(t *testing.T) {
	cases := []struct {
		m    Machine
		want string
	}{
		{Machine{OS: "linux", Arch: "amd64", GPU: true, Vulkan: true}, "ubuntu-vulkan-x64"},
		{Machine{OS: "linux", Arch: "amd64", GPU: true}, "ubuntu-x64"},    // no Vulkan loader
		{Machine{OS: "linux", Arch: "amd64", Vulkan: true}, "ubuntu-x64"}, // no GPU
		{Machine{OS: "linux", Arch: "arm64", GPU: true, Vulkan: true}, "ubuntu-vulkan-arm64"},
		{Machine{OS: "darwin", Arch: "arm64"}, "macos-arm64"},
		{Machine{OS: "darwin", Arch: "amd64"}, ""},
	}
	for _, c := range cases {
		if got := LlamaCppVariant(c.m); got != c.want {
			t.Errorf("%+v: got %q, want %q", c.m, got, c.want)
		}
	}
}

func TestPlans(t *testing.T) {
	linux := Machine{OS: "linux", Arch: "amd64", GPU: true, Vulkan: true, Tools: tools("curl", "uv", "pipx")}
	mac := Machine{OS: "darwin", Arch: "arm64", Tools: tools("curl", "brew")}

	p := PlanFor("ollama", linux)
	if len(p.Methods) != 1 || p.Methods[0].Command != ollamaScript || !p.Methods[0].Sudo {
		t.Errorf("ollama/linux: %+v", p)
	}
	if p := PlanFor("ollama", mac); len(p.Methods) != 2 || p.Methods[1].Key != "b" {
		t.Errorf("ollama/mac should offer the script and Homebrew: %+v", p)
	}
	if p := PlanFor("ollama", Machine{OS: "linux", Tools: tools()}); p.Blocked == "" {
		t.Error("ollama without curl should be blocked")
	}

	p = PlanFor("llamacpp", linux)
	if p.Methods[0].Kind != Download || p.Methods[0].Variant != "ubuntu-vulkan-x64" {
		t.Errorf("llamacpp/linux: %+v", p.Methods)
	}
	if p := PlanFor("llamacpp", Machine{OS: "darwin", Arch: "amd64", Tools: tools()}); p.Blocked == "" {
		t.Error("llamacpp on an Intel Mac without brew should be blocked")
	}
	if p := PlanFor("llamacpp", Machine{OS: "darwin", Arch: "amd64", Tools: tools("brew")}); len(p.Methods) != 1 || p.Methods[0].Key != "y" {
		t.Errorf("Homebrew should be the main method on Intel Macs: %+v", p.Methods)
	}

	if p := PlanFor("vllm", linux); !strings.Contains(p.Blocked, "NVIDIA") {
		t.Errorf("vllm without NVIDIA should be blocked: %+v", p)
	}
	nv := linux
	nv.NVIDIA = true
	if p := PlanFor("vllm", nv); len(p.Methods) != 2 || p.Methods[0].Command != "uv tool install vllm" || p.Methods[1].Key != "p" {
		t.Errorf("vllm with NVIDIA: %+v", p.Methods)
	}
	if p := PlanFor("mlx", Machine{OS: "darwin", Arch: "arm64", Tools: tools("pipx")}); len(p.Methods) != 1 || p.Methods[0].Key != "y" {
		t.Errorf("mlx with only pipx: %+v", p)
	}
	if p := PlanFor("mlx", mac); p.Blocked == "" {
		t.Error("mlx without uv or pipx should be blocked")
	}

	p = PlanFor("lmstudio", linux)
	if p.Methods[0].Command != lmstudioScript || p.Methods[len(p.Methods)-1].Kind != Browser {
		t.Errorf("lmstudio: %+v", p.Methods)
	}

	// Every plan has unique keys, and none uses n (cancel).
	for _, id := range []string{"ollama", "llamacpp", "lmstudio", "vllm", "mlx"} {
		for _, m := range []Machine{linux, mac, nv} {
			seen := map[string]bool{}
			for _, meth := range PlanFor(id, m).Methods {
				if seen[meth.Key] || meth.Key == "n" {
					t.Errorf("%s: key %q reused", id, meth.Key)
				}
				seen[meth.Key] = true
			}
		}
	}
}

const sum64 = "13beb4f4e63e957da0488131eaf19358097f2870ecb690e42eac845575c65d9e"

func TestPickAsset(t *testing.T) {
	js := `[
	 {"tag_name":"v1.2.0","assets":[{"name":"nightly-tag.txt"}]},
	 {"tag_name":"b2","draft":true,"assets":[{"name":"llama-b2-bin-ubuntu-x64.tar.gz"}]},
	 {"tag_name":"b1","assets":[
	   {"name":"llama-b1-bin-ubuntu-vulkan-x64.tar.gz","size":9,"digest":"sha256:` + sum64 + `",
	    "browser_download_url":"https://github.com/ggml-org/llama.cpp/releases/download/b1/llama-b1-bin-ubuntu-vulkan-x64.tar.gz"},
	   {"name":"llama-b1-bin-ubuntu-x64.tar.gz","size":9,
	    "browser_download_url":"https://github.com/ggml-org/llama.cpp/releases/download/b1/llama-b1-bin-ubuntu-x64.tar.gz"}]}
	]`
	a, err := pickAsset(strings.NewReader(js), "ubuntu-vulkan-x64")
	if err != nil || a.Tag != "b1" || a.SHA256 != sum64 {
		t.Fatalf("got %+v, %v", a, err)
	}
	if _, err := pickAsset(strings.NewReader(js), "ubuntu-x64"); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Errorf("an asset without checksum must be refused, got %v", err)
	}
	if _, err := pickAsset(strings.NewReader(js), "macos-arm64"); err == nil {
		t.Error("a missing variant must be an error")
	}
}

type entry struct {
	name, body, link string
	typ              byte
}

func tarGz(t *testing.T, entries []entry) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, e := range entries {
		h := &tar.Header{Name: e.name, Typeflag: e.typ, Mode: 0o755, Size: int64(len(e.body)), Linkname: e.link}
		if e.typ != tar.TypeReg {
			h.Size = 0
		}
		if err := tw.WriteHeader(h); err != nil {
			t.Fatal(err)
		}
		if e.typ == tar.TypeReg {
			tw.Write([]byte(e.body))
		}
	}
	tw.Close()
	gz.Close()
	return buf.Bytes()
}

var goodArchive = []entry{
	{name: "llama-b1/", typ: tar.TypeDir},
	{name: "llama-b1/llama-server", body: "#!/bin/sh\necho server\n", typ: tar.TypeReg},
	{name: "llama-b1/llama-cli", body: "#!/bin/sh\necho cli\n", typ: tar.TypeReg},
	{name: "llama-b1/libggml.so.1", body: "lib", typ: tar.TypeReg},
	{name: "llama-b1/libggml.so", link: "libggml.so.1", typ: tar.TypeSymlink},
}

func TestExtractRefusesEscapes(t *testing.T) {
	bad := [][]entry{
		{{name: "llama-b1/../../evil", body: "x", typ: tar.TypeReg}},
		{{name: "/etc/evil", body: "x", typ: tar.TypeReg}},
		{{name: "llama-b1/l", link: "/etc/passwd", typ: tar.TypeSymlink}},
		{{name: "llama-b1/l", link: "../../outside", typ: tar.TypeSymlink}},
	}
	for i, entries := range bad {
		dir := t.TempDir()
		p := filepath.Join(dir, "a.tar.gz")
		os.WriteFile(p, tarGz(t, entries), 0o644)
		dest := filepath.Join(dir, "out")
		os.Mkdir(dest, 0o755)
		if err := extractTarGz(p, dest); err == nil {
			t.Errorf("case %d: unsafe archive was accepted", i)
		}
	}
}

func serve(t *testing.T, body []byte) (*httptest.Server, Asset) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(body) }))
	t.Cleanup(srv.Close)
	sum := sha256.Sum256(body)
	return srv, Asset{Tag: "b1", Name: "llama-b1-bin-test.tar.gz", URL: srv.URL, Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:])}
}

func TestInstallLlamaCpp(t *testing.T) {
	dir := t.TempDir()
	root, bin := filepath.Join(dir, "data", "llama.cpp"), filepath.Join(dir, "bin")
	// Something of the user's own is already called llama-cli.
	os.MkdirAll(bin, 0o755)
	os.WriteFile(filepath.Join(bin, "llama-cli"), []byte("mine"), 0o755)
	// An older version and a leftover from an interrupted install.
	os.MkdirAll(filepath.Join(root, "b0"), 0o755)
	os.MkdirAll(filepath.Join(root, ".unpack-123"), 0o755)

	srv, a := serve(t, tarGz(t, goodArchive))
	var last int64
	res, err := InstallLlamaCpp(context.Background(), srv.Client(), a, root, bin, func(done, total int64) { last = done })
	if err != nil {
		t.Fatal(err)
	}
	if last != a.Size {
		t.Errorf("progress ended at %d of %d", last, a.Size)
	}
	if out, err := os.ReadFile(filepath.Join(bin, "llama-server")); err != nil || !strings.Contains(string(out), "server") {
		t.Errorf("llama-server not linked: %v", err)
	}
	if out, _ := os.ReadFile(filepath.Join(bin, "llama-cli")); string(out) != "mine" {
		t.Error("the user's own llama-cli was replaced")
	}
	if len(res.Linked) != 1 || len(res.Skipped) != 1 || res.Skipped[0] != "llama-cli" {
		t.Errorf("linked %v skipped %v", res.Linked, res.Skipped)
	}
	if fi, err := os.Stat(res.Dir); err != nil || fi.Mode().Perm() != 0o755 {
		t.Errorf("install folder mode = %v, want 0755", fi.Mode().Perm())
	}
	if target, _ := os.Readlink(filepath.Join(res.Dir, "libggml.so")); target != "libggml.so.1" {
		t.Errorf("library link = %q", target)
	}
	entries, _ := os.ReadDir(root)
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	if strings.Join(names, ",") != "b1,current" {
		t.Errorf("root holds %v, want only b1 and current", names)
	}

	// Installing again (an update) replaces the link Tokpit made.
	if _, err := InstallLlamaCpp(context.Background(), srv.Client(), a, root, bin, nil); err != nil {
		t.Fatalf("reinstall: %v", err)
	}
}

func TestChecksumMismatch(t *testing.T) {
	dir := t.TempDir()
	srv, a := serve(t, tarGz(t, goodArchive))
	a.SHA256 = sum64 // wrong
	_, err := InstallLlamaCpp(context.Background(), srv.Client(), a, filepath.Join(dir, "r"), filepath.Join(dir, "bin"), nil)
	if err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("got %v, want checksum error", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "r", "current")); err == nil {
		t.Error("nothing should be installed after a checksum mismatch")
	}
}
