package catalog

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

// LibraryURL lists every model in Ollama's library. Ollama has no API for
// this, so the page itself is read.
const LibraryURL = "https://ollama.com/library?sort=newest"

// Model is one entry of Ollama's library.
type Model struct {
	Name  string
	Tags  []string // capabilities, e.g. tools, vision
	Sizes []string // e.g. 8b; each is also a tag to install
	Pulls float64
}

var (
	reName  = regexp.MustCompile(`href="/library/([A-Za-z0-9._-]+)"`)
	reLabel = regexp.MustCompile(`<span\s+class="inline-flex[^>]*>([^<]*)</span>`)
	reSize  = regexp.MustCompile(`^e?(?:(\d+)x)?(\d+(?:\.\d+)?)([bm])$`)
	rePulls = regexp.MustCompile(`<span\s*>([\d.]+)([KMB]?)</span>\s*<span[^>]*>(?:&nbsp;|\s)*Pulls`)
)

// ParseLibrary reads the page, keeping its order: newest first.
func ParseLibrary(page string) ([]Model, error) {
	var out []Model
	for _, item := range strings.Split(page, "<li ")[1:] {
		name := reName.FindStringSubmatch(item)
		if name == nil {
			continue
		}
		m := Model{Name: name[1]}
		for _, l := range reLabel.FindAllStringSubmatch(item, -1) {
			switch label := strings.ToLower(strings.TrimSpace(html.UnescapeString(l[1]))); {
			case label == "" || len(label) > 20:
			case reSize.MatchString(label):
				m.Sizes = append(m.Sizes, label)
			default:
				m.Tags = append(m.Tags, label)
			}
		}
		if p := rePulls.FindStringSubmatch(item); p != nil {
			m.Pulls, _ = strconv.ParseFloat(p[1], 64)
			m.Pulls *= map[string]float64{"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[p[2]]
		}
		out = append(out, m)
	}
	if len(out) < 20 { // it has hundreds
		return nil, errors.New("ollama.com's model list could not be read; the page may have changed")
	}
	return out, nil
}

// weights guesses the bytes of a size such as 8b at the usual 4 bits.
func weights(size string) float64 {
	p := reSize.FindStringSubmatch(size)
	if p == nil {
		return 0
	}
	n, _ := strconv.ParseFloat(p[2], 64)
	if p[1] != "" {
		k, _ := strconv.ParseFloat(p[1], 64)
		n *= k
	}
	if p[3] == "m" {
		n /= 1000
	}
	return n * 0.55e9
}

const (
	newest  = 30
	popular = 40
)

// Pick chooses the newest and the most popular models that could fit into
// maxBytes (0: any), newest first. Models that only run in Ollama's cloud and
// those that cannot chat are left out.
func Pick(all []Model, maxBytes uint64) []Entry {
	fits := func(m Model) (refs []string) {
		if len(m.Sizes) == 0 {
			return []string{m.Name + ":latest"} // its metadata tells
		}
		for _, s := range m.Sizes {
			if maxBytes == 0 || weights(s) <= float64(maxBytes) {
				refs = append(refs, m.Name+":"+s)
			}
		}
		return refs
	}
	var local []Model
	for _, m := range all {
		cloudOnly := slices.Contains(m.Tags, "cloud") && len(m.Sizes) == 0
		if !cloudOnly && !slices.Contains(m.Tags, "embedding") && len(fits(m)) > 0 {
			local = append(local, m)
		}
	}
	byPulls := slices.Clone(local)
	slices.SortStableFunc(byPulls, func(a, b Model) int {
		switch {
		case a.Pulls > b.Pulls:
			return -1
		case a.Pulls < b.Pulls:
			return 1
		}
		return 0
	})
	recent := local[:min(newest, len(local))]
	var out []Entry
	seen := map[string]bool{}
	for i, m := range slices.Concat(recent, byPulls[:min(popular, len(byPulls))]) {
		for _, ref := range fits(m) {
			if !seen[ref] {
				seen[ref] = true
				tags := slices.DeleteFunc(slices.Clone(m.Tags), func(t string) bool { return t == "cloud" })
				out = append(out, Entry{Ref: ref, Tags: tags, New: i < len(recent)})
			}
		}
	}
	return out
}

// FetchLibrary downloads and reads Ollama's list.
func FetchLibrary(ctx context.Context, url, userAgent string) ([]Model, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", userAgent)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ollama.com: HTTP %d", resp.StatusCode)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	return ParseLibrary(string(b))
}

// Load reads what Save wrote; nothing if there is none.
func Load(path string) []Entry {
	var out []Entry
	if b, err := os.ReadFile(path); err == nil && json.Unmarshal(b, &out) == nil {
		return out
	}
	return nil
}

// Save keeps the models found online for the next start.
func Save(path string, entries []Entry) error {
	b, err := json.Marshal(entries)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
