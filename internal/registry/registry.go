// Package registry reads model metadata from the Ollama registry without
// downloading models: the manifest gives sizes, and a ranged read of the start
// of the GGUF blob gives the architecture.
package registry

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/gguf"
)

// DefaultHost is the public Ollama registry.
const DefaultHost = "https://registry.ollama.ai"

const (
	mediaModel     = "application/vnd.ollama.image.model"
	mediaProjector = "application/vnd.ollama.image.projector"
	mediaParams    = "application/vnd.ollama.image.params"
	mediaLicense   = "application/vnd.ollama.image.license"

	headLimit    = 16 << 20 // most GGUF metadata blocks are far smaller
	licenseLimit = 4 << 10
	infoTTL      = 24 * time.Hour
)

// ErrNotFound means the registry has no such model or tag.
var ErrNotFound = errors.New("not found in the Ollama registry")

// Ref names a model in the registry.
type Ref struct {
	Namespace string
	Model     string
	Tag       string
}

// ParseRef parses "model", "model:tag" or "namespace/model:tag".
func ParseRef(s string) (Ref, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "registry.ollama.ai/")
	if s == "" {
		return Ref{}, errors.New("empty model name")
	}
	if strings.HasPrefix(s, "hf.co/") || strings.HasPrefix(s, "huggingface.co/") {
		return Ref{}, errors.New("Hugging Face models are not supported yet")
	}
	r := Ref{Namespace: "library", Tag: "latest"}
	name := s
	if i := strings.LastIndex(s, ":"); i > 0 && !strings.Contains(s[i:], "/") {
		name, r.Tag = s[:i], s[i+1:]
	}
	switch parts := strings.Split(name, "/"); len(parts) {
	case 1:
		r.Model = parts[0]
	case 2:
		r.Namespace, r.Model = parts[0], parts[1]
	default:
		return Ref{}, fmt.Errorf("invalid model name %q", s)
	}
	for _, p := range []string{r.Namespace, r.Model, r.Tag} {
		if !validPart(p) {
			return Ref{}, fmt.Errorf("invalid model name %q", s)
		}
	}
	return r, nil
}

func validPart(s string) bool {
	if s == "" || s == "." || s == ".." {
		return false
	}
	for _, c := range s {
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			c == '-' || c == '_' || c == '.'
		if !ok {
			return false
		}
	}
	return true
}

// String returns the short form Ollama uses: "model:tag" for the library
// namespace, "namespace/model:tag" otherwise.
func (r Ref) String() string {
	if r.Namespace == "library" {
		return r.Model + ":" + r.Tag
	}
	return r.Namespace + "/" + r.Model + ":" + r.Tag
}

// Info is what the registry tells about a model.
type Info struct {
	Ref       string         `json:"ref"`
	Digest    string         `json:"digest"`
	Weights   uint64         `json:"weights"`
	ModelType string         `json:"model_type"` // e.g. "8.2B"
	FileType  string         `json:"file_type"`  // e.g. "Q4_K_M"
	Family    string         `json:"family"`
	Params    map[string]any `json:"params,omitempty"`
	License   string         `json:"license,omitempty"`
	Meta      map[string]any `json:"meta"`
	FetchedAt time.Time      `json:"fetched_at"`
}

// Arch decodes the architecture from the GGUF metadata.
func (i *Info) Arch() (fit.Arch, error) { return fit.ArchFromMetadata(i.Meta) }

// ErrNoModel means the model has no file llama.cpp or Ollama's engine for
// GGUF can read.
var ErrNoModel = errors.New("manifest has no model layer")

// Client talks to the registry and caches results on disk.
type Client struct {
	HTTP      *http.Client
	Host      string
	CacheDir  string // empty disables caching
	UserAgent string
}

// New returns a client with sensible defaults. cacheDir may be empty.
func New(cacheDir, userAgent string) *Client {
	return &Client{
		HTTP:      &http.Client{Timeout: 30 * time.Second},
		Host:      DefaultHost,
		CacheDir:  cacheDir,
		UserAgent: userAgent,
	}
}

type manifest struct {
	Config layer   `json:"config"`
	Layers []layer `json:"layers"`
}

type layer struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
	Size      uint64 `json:"size"`
}

type config struct {
	ModelType   string `json:"model_type"`
	FileType    string `json:"file_type"`
	ModelFamily string `json:"model_family"`
}

// Fetch returns metadata for a model, from cache when fresh.
func (c *Client) Fetch(ctx context.Context, ref Ref) (*Info, error) {
	stale := c.cachedInfo(ref)
	if stale != nil && time.Since(stale.FetchedAt) <= infoTTL {
		return stale, nil
	}
	info, err := c.download(ctx, ref)
	if err != nil && stale != nil && !errors.Is(err, ErrNotFound) {
		return stale, nil // offline: yesterday's figures beat none
	}
	return info, err
}

func (c *Client) download(ctx context.Context, ref Ref) (*Info, error) {
	var m manifest
	if err := c.getJSON(ctx, c.url(ref, "manifests/"+ref.Tag), "application/vnd.docker.distribution.manifest.v2+json", &m); err != nil {
		return nil, err
	}
	info := &Info{Ref: ref.String(), FetchedAt: time.Now()}
	var model, params, license *layer
	for i := range m.Layers {
		l := &m.Layers[i]
		switch l.MediaType {
		case mediaModel:
			model = l
			info.Weights += l.Size
		case mediaProjector:
			info.Weights += l.Size
		case mediaParams:
			params = l
		case mediaLicense:
			license = l
		}
	}
	if model == nil {
		return nil, fmt.Errorf("%s: %w", ref, ErrNoModel)
	}
	info.Digest = model.Digest

	var cfg config
	if m.Config.Digest != "" {
		if err := c.getJSON(ctx, c.url(ref, "blobs/"+m.Config.Digest), "", &cfg); err == nil {
			info.ModelType, info.FileType, info.Family = cfg.ModelType, cfg.FileType, cfg.ModelFamily
		}
	}
	if params != nil {
		_ = c.getJSON(ctx, c.url(ref, "blobs/"+params.Digest), "", &info.Params)
	}
	if license != nil {
		if b, err := c.getBytes(ctx, c.url(ref, "blobs/"+license.Digest), licenseLimit); err == nil {
			info.License = string(b)
		}
	}

	meta, err := c.blobMeta(ctx, ref, model.Digest)
	if err != nil {
		return nil, err
	}
	info.Meta = meta
	c.storeInfo(ref, info)
	return info, nil
}

// blobMeta reads the GGUF metadata at the start of a blob. Metadata is keyed
// by digest, which is immutable, so it is cached forever.
func (c *Client) blobMeta(ctx context.Context, ref Ref, digest string) (map[string]any, error) {
	cachePath := c.cachePath("meta", digest+".json")
	if cachePath != "" {
		if b, err := os.ReadFile(cachePath); err == nil {
			var md map[string]any
			if json.Unmarshal(b, &md) == nil {
				return md, nil
			}
		}
	}

	req, err := c.newRequest(ctx, c.url(ref, "blobs/"+digest))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Range", fmt.Sprintf("bytes=0-%d", headLimit-1))
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		return nil, fmt.Errorf("%s: blob: HTTP %d", ref, resp.StatusCode)
	}
	md, err := gguf.Read(io.LimitReader(resp.Body, headLimit), func(key string, m gguf.Metadata) bool {
		return fit.StopAfterArchitecture(key, m)
	})
	if err != nil && len(md) == 0 {
		return nil, fmt.Errorf("%s: read metadata: %w", ref, err)
	}
	if cachePath != "" {
		writeJSON(cachePath, md)
	}
	return md, nil
}

func (c *Client) url(ref Ref, path string) string {
	return fmt.Sprintf("%s/v2/%s/%s/%s", c.Host, ref.Namespace, ref.Model, path)
}

func (c *Client) newRequest(ctx context.Context, url string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	if c.UserAgent != "" {
		req.Header.Set("User-Agent", c.UserAgent)
	}
	return req, nil
}

func (c *Client) getBytes(ctx context.Context, url string, limit int64) ([]byte, error) {
	req, err := c.newRequest(ctx, url)
	if err != nil {
		return nil, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	return io.ReadAll(io.LimitReader(resp.Body, limit))
}

func (c *Client) getJSON(ctx context.Context, url, accept string, v any) error {
	req, err := c.newRequest(ctx, url)
	if err != nil {
		return err
	}
	if accept != "" {
		req.Header.Set("Accept", accept)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return ErrNotFound
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("registry: HTTP %d", resp.StatusCode)
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(v)
}

func (c *Client) cachePath(kind, name string) string {
	if c.CacheDir == "" {
		return ""
	}
	return filepath.Join(c.CacheDir, kind, name)
}

func infoName(ref Ref) string {
	return ref.Namespace + "_" + ref.Model + "_" + ref.Tag + ".json"
}

func (c *Client) cachedInfo(ref Ref) *Info {
	p := c.cachePath("info", infoName(ref))
	if p == "" {
		return nil
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return nil
	}
	var info Info
	if json.Unmarshal(b, &info) != nil {
		return nil
	}
	return &info
}

func (c *Client) storeInfo(ref Ref, info *Info) {
	if p := c.cachePath("info", infoName(ref)); p != "" {
		writeJSON(p, info)
	}
}

// writeJSON writes atomically; cache failures are not fatal.
func writeJSON(path string, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		return
	}
	if os.MkdirAll(filepath.Dir(path), 0o755) != nil {
		return
	}
	tmp := path + ".tmp"
	if os.WriteFile(tmp, b, 0o644) == nil {
		_ = os.Rename(tmp, path)
	}
}
