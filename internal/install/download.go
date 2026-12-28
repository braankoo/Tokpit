package install

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// Asset is one prebuilt release file.
type Asset struct {
	Tag    string
	Name   string
	URL    string
	Size   int64
	SHA256 string // hex
}

const llamaCppReleases = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"

// LatestLlamaCpp finds the newest llama.cpp release with a build for
// variant. llama.cpp publishes every build as a prerelease, so GitHub's
// "latest" release is not the one to use.
func LatestLlamaCpp(ctx context.Context, client *http.Client, variant string) (Asset, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, llamaCppReleases, nil)
	if err != nil {
		return Asset{}, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "tokpit")
	resp, err := client.Do(req)
	if err != nil {
		return Asset{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return Asset{}, fmt.Errorf("GitHub answered %s", resp.Status)
	}
	return pickAsset(io.LimitReader(resp.Body, 16<<20), variant)
}

func pickAsset(r io.Reader, variant string) (Asset, error) {
	var releases []struct {
		Tag    string `json:"tag_name"`
		Draft  bool   `json:"draft"`
		Assets []struct {
			Name   string `json:"name"`
			URL    string `json:"browser_download_url"`
			Size   int64  `json:"size"`
			Digest string `json:"digest"`
		} `json:"assets"`
	}
	if err := json.NewDecoder(r).Decode(&releases); err != nil {
		return Asset{}, fmt.Errorf("reading GitHub releases: %w", err)
	}
	for _, rel := range releases {
		if rel.Draft {
			continue
		}
		want := "llama-" + rel.Tag + "-bin-" + variant + ".tar.gz"
		for _, a := range rel.Assets {
			if a.Name != want {
				continue
			}
			sum, ok := strings.CutPrefix(a.Digest, "sha256:")
			if !ok || len(sum) != 64 {
				return Asset{}, fmt.Errorf("%s has no checksum, so Tokpit will not install it", a.Name)
			}
			if !strings.HasPrefix(a.URL, "https://github.com/ggml-org/llama.cpp/releases/download/") {
				return Asset{}, fmt.Errorf("unexpected download address %s", a.URL)
			}
			return Asset{Tag: rel.Tag, Name: a.Name, URL: a.URL, Size: a.Size, SHA256: sum}, nil
		}
	}
	return Asset{}, fmt.Errorf("no recent llama.cpp release has a %s build", variant)
}

// Result describes a finished install.
type Result struct {
	Dir     string   // the installed version
	Linked  []string // commands linked into BinDir
	Skipped []string // commands not linked because something else is there
	BinDir  string
	InPath  bool // BinDir is on PATH
}

// llamaCppCommands are linked into the user's bin directory.
var llamaCppCommands = []string{"llama-server", "llama-cli"}

// InstallLlamaCpp downloads a, checks its checksum, unpacks it into
// root/<tag>, points root/current at it, removes older versions and links
// the main commands into binDir. progress gets downloaded and total bytes.
func InstallLlamaCpp(ctx context.Context, client *http.Client, a Asset, root, binDir string, progress func(done, total int64)) (Result, error) {
	if root == "" {
		return Result{}, errors.New("no data directory to install into")
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return Result{}, err
	}
	archive, err := download(ctx, client, a, root, progress)
	if err != nil {
		return Result{}, err
	}
	defer os.Remove(archive)

	staging, err := os.MkdirTemp(root, ".unpack-")
	if err != nil {
		return Result{}, err
	}
	defer os.RemoveAll(staging) // no-op once renamed
	if err := extractTarGz(archive, staging); err != nil {
		return Result{}, err
	}
	if _, err := os.Stat(filepath.Join(staging, "llama-server")); err != nil {
		return Result{}, errors.New("the archive has no llama-server")
	}

	final := filepath.Join(root, a.Tag)
	if err := os.RemoveAll(final); err != nil {
		return Result{}, err
	}
	if err := os.Chmod(staging, 0o755); err != nil { // MkdirTemp makes it 0700
		return Result{}, err
	}
	if err := os.Rename(staging, final); err != nil {
		return Result{}, err
	}
	if err := setCurrent(root, a.Tag); err != nil {
		return Result{}, err
	}
	removeOld(root, a.Tag)

	res := Result{Dir: final, BinDir: binDir}
	if binDir != "" {
		res.Linked, res.Skipped = linkCommands(root, binDir, llamaCppCommands)
		res.InPath = onPath(binDir)
	}
	return res, nil
}

func download(ctx context.Context, client *http.Client, a Asset, dir string, progress func(done, total int64)) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.URL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "tokpit")
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("download failed: %s", resp.Status)
	}
	f, err := os.CreateTemp(dir, ".download-")
	if err != nil {
		return "", err
	}
	name := f.Name()
	h := sha256.New()
	total := max(a.Size, resp.ContentLength)
	var done int64
	buf := make([]byte, 256<<10)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, err := f.Write(buf[:n]); err != nil {
				f.Close()
				os.Remove(name)
				return "", err
			}
			h.Write(buf[:n])
			done += int64(n)
			if progress != nil {
				progress(done, total)
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			f.Close()
			os.Remove(name)
			return "", rerr
		}
	}
	if err := f.Close(); err != nil {
		os.Remove(name)
		return "", err
	}
	if got := hex.EncodeToString(h.Sum(nil)); !strings.EqualFold(got, a.SHA256) {
		os.Remove(name)
		return "", fmt.Errorf("checksum mismatch for %s: the download is damaged or was altered", a.Name)
	}
	return name, nil
}

const maxUnpacked = 4 << 30

// extractTarGz unpacks archive into dest, dropping the top-level folder.
// It refuses entries that would land outside dest.
func extractTarGz(archive, dest string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	var written int64
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		rel, ok := stripTop(hdr.Name)
		if !ok {
			return fmt.Errorf("unsafe path in archive: %s", hdr.Name)
		}
		if rel == "" {
			continue
		}
		target := filepath.Join(dest, rel)
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			mode := os.FileMode(0o644)
			if hdr.Mode&0o111 != 0 {
				mode = 0o755
			}
			out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
			if err != nil {
				return err
			}
			n, err := io.Copy(out, io.LimitReader(tr, maxUnpacked-written+1))
			written += n
			if cerr := out.Close(); err == nil {
				err = cerr
			}
			if err != nil {
				return err
			}
			if written > maxUnpacked {
				return errors.New("archive unpacks to more than 4 GiB")
			}
		case tar.TypeSymlink:
			// Libraries link to their versioned names next to them.
			if filepath.IsAbs(hdr.Linkname) || !filepath.IsLocal(filepath.Join(filepath.Dir(rel), hdr.Linkname)) {
				return fmt.Errorf("unsafe link in archive: %s -> %s", hdr.Name, hdr.Linkname)
			}
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			if err := os.Symlink(hdr.Linkname, target); err != nil {
				return err
			}
		default:
			// Hard links, devices and the like have no place here.
		}
	}
}

// stripTop removes the first path element; ok is false for unsafe names.
func stripTop(name string) (string, bool) {
	name = strings.TrimPrefix(filepath.ToSlash(name), "./")
	if name == "" || strings.HasPrefix(name, "/") {
		return "", false
	}
	_, rest, _ := strings.Cut(name, "/")
	rest = strings.TrimSuffix(rest, "/")
	if rest == "" {
		return "", true
	}
	if !filepath.IsLocal(rest) {
		return "", false
	}
	return filepath.FromSlash(rest), true
}

func setCurrent(root, tag string) error {
	tmp := filepath.Join(root, ".current-new")
	os.Remove(tmp)
	if err := os.Symlink(tag, tmp); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(root, "current"))
}

// removeOld deletes versions other than keep, and leftovers of interrupted
// installs.
func removeOld(root, keep string) {
	entries, err := os.ReadDir(root)
	if err != nil {
		return
	}
	for _, e := range entries {
		if n := e.Name(); n != keep && n != "current" {
			os.RemoveAll(filepath.Join(root, n))
		}
	}
}

// linkCommands links root/current/<name> into binDir. An existing file is
// replaced only if it is a link Tokpit made earlier.
func linkCommands(root, binDir string, names []string) (linked, skipped []string) {
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		return nil, names
	}
	for _, n := range names {
		dst := filepath.Join(binDir, n)
		src := filepath.Join(root, "current", n)
		if fi, err := os.Lstat(dst); err == nil {
			old, _ := os.Readlink(dst)
			if fi.Mode()&os.ModeSymlink == 0 || !strings.HasPrefix(old, root+string(filepath.Separator)) {
				skipped = append(skipped, n)
				continue
			}
			os.Remove(dst)
		}
		if err := os.Symlink(src, dst); err != nil {
			skipped = append(skipped, n)
			continue
		}
		linked = append(linked, n)
	}
	return linked, skipped
}

func onPath(dir string) bool {
	for _, p := range filepath.SplitList(os.Getenv("PATH")) {
		if filepath.Clean(p) == filepath.Clean(dir) {
			return true
		}
	}
	return false
}

// UserBinDir is ~/.local/bin, where user-installed commands usually go.
func UserBinDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".local", "bin")
}
