package catalog

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// item is one entry as ollama.com wrote it in December 2026.
func item(name, pulls string, labels ...string) string {
	s := `<li  class="flex"><a href="/library/` + name + `" class="group"><p>Meta&#39;s <b>model</b></p>`
	for _, l := range labels {
		s += "\n<span  class=\"inline-flex items-center px-2\">" + l + "</span>"
	}
	return s + "<span >" + pulls + "</span>\n<span class=\"hidden sm:flex\">&nbsp;Pulls</span></a></li>"
}

func TestLibrary(t *testing.T) {
	page := "<ul>" + item("fresh", "1.5K", "tools", "4b", "70b") + item("far", "2M", "cloud") + item("vec", "9M", "embedding", "22m") +
		item("both", "3M", "cloud", "8x7b", "e2b") + item("plain", "7")
	if _, err := ParseLibrary(page); err == nil {
		t.Error("a nearly empty page must be refused")
	}
	for i := range 40 {
		page += item(fmt.Sprint("m", i), fmt.Sprint(i, "K"), "1b")
	}
	all, err := ParseLibrary(page)
	if err != nil || len(all) != 45 || all[0].Pulls != 1500 || strings.Join(all[0].Sizes, ",") != "4b,70b" {
		t.Fatalf("%d %+v %v", len(all), all[:1], err)
	}
	got := map[string]Entry{}
	es := Pick(all, 20e9)
	for _, e := range es {
		got[e.Ref] = e
	}
	if es[0].Ref != "fresh:4b" || !es[0].New || es[0].Tags[0] != "tools" {
		t.Errorf("first %+v", es[0])
	}
	for _, bad := range []string{"fresh:70b", "far:latest", "vec:22m", "both:8x7b"} {
		if _, ok := got[bad]; ok {
			t.Errorf("%s should be left out", bad)
		}
	}
	if e, ok := got["both:e2b"]; !ok || len(e.Tags) != 0 {
		t.Errorf("both: %+v", e)
	}
	if e, ok := got["m39:1b"]; !ok || e.New { // popular, not recent
		t.Errorf("m39: %+v %v", e, ok)
	}
	p := filepath.Join(t.TempDir(), "x", "c.json")
	if err := Save(p, es); err != nil || len(Load(p)) != len(es) {
		t.Error("not saved", err)
	}
}

func TestLiveLibrary(t *testing.T) {
	if os.Getenv("TOKPIT_LIVE") == "" {
		t.Skip("set TOKPIT_LIVE=1 to read ollama.com")
	}
	all, err := FetchLibrary(context.Background(), LibraryURL, "tokpit/test")
	if err != nil {
		t.Fatal(err)
	}
	pulls := 0
	for _, m := range all {
		if m.Pulls > 0 {
			pulls++
		}
	}
	if es := Pick(all, 24<<30); len(all) < 100 || pulls < len(all)*9/10 || len(es) < 40 {
		t.Errorf("%d models, %d with pulls, %d picked", len(all), pulls, len(es))
	}
}
