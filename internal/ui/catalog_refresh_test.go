package ui

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/braankoo/Tokpit/internal/catalog"
	"github.com/braankoo/Tokpit/internal/registry"
	"github.com/braankoo/Tokpit/internal/state"
)

func TestRefreshCatalog(t *testing.T) {
	t.Parallel()
	a := demoApp(t, 120, 40)
	builtIn := len(a.st.Catalog)
	var saved []catalog.Entry
	a.env.SaveCatalog = func(es []catalog.Entry) error { saved = es; return nil }
	a.env.FetchCatalog = func(context.Context) ([]catalog.Model, error) {
		return []catalog.Model{{Name: "nova", Sizes: []string{"4b", "900b"}}, {Name: "ghost"}, {Name: "qwen3", Sizes: []string{"8b"}}}, nil
	}
	remote := a.env.FetchRemote
	a.env.FetchRemote = func(ctx context.Context, ref string) *state.ModelInfo {
		switch ref {
		case "ghost:latest":
			return &state.ModelInfo{Ref: ref, Err: registry.ErrNoModel}
		case "nova:4b":
			mi := *remote(ctx, "qwen3:4b")
			mi.Ref = ref
			return &mi
		}
		return remote(ctx, ref)
	}
	press(a, "4")
	run(a, a.refreshCatalog())
	if len(a.st.Catalog) != builtIn+1 || a.st.Catalog[0].Ref != "nova:4b" || len(saved) != 1 {
		t.Fatalf("%d rows, first %+v, saved %v", len(a.st.Catalog)-builtIn, a.st.Catalog[0], saved)
	}
	if out := screen(a); !strings.Contains(out, "nova:4b new") {
		t.Errorf("not shown:\n%s", out)
	}
	run(a, a.refreshCatalog())
	if len(a.st.Catalog) != builtIn+2-1 || a.st.Catalog[0].New {
		t.Errorf("a second refresh must not repeat models: %+v", a.st.Catalog[:2])
	}
	a.env.FetchCatalog = func(context.Context) ([]catalog.Model, error) { return nil, errors.New("offline") }
	run(a, a.refreshCatalog())
	if len(a.st.Catalog) != builtIn+1 || !a.statusErr || a.catalogBusy {
		t.Errorf("a failure must keep the list: %q", a.status)
	}
}
