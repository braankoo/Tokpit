package ui

import (
	"context"
	"errors"
	"fmt"
	"slices"

	tea "charm.land/bubbletea/v2"

	"github.com/braankoo/Tokpit/internal/catalog"
	"github.com/braankoo/Tokpit/internal/registry"
	"github.com/braankoo/Tokpit/internal/state"
)

type catalogMsg struct {
	models []catalog.Model
	err    error
}

// refreshCatalog asks Ollama's library for its newest and most popular
// models. Nothing is installed.
func (a *App) refreshCatalog() tea.Cmd {
	if a.catalogBusy {
		return nil
	}
	a.catalogBusy = true
	a.setStatus("Reading the model list from ollama.com…", false)
	fetch := a.env.FetchCatalog
	return func() tea.Msg {
		ms, err := fetch(context.Background())
		return catalogMsg{ms, err}
	}
}

func (a *App) updateCatalog(msg catalogMsg) tea.Cmd {
	a.catalogBusy = false
	if msg.err != nil {
		a.setStatus("The catalog was not refreshed: "+msg.err.Error(), true)
		return nil
	}
	known := map[string]bool{}
	for i := range a.st.Catalog {
		a.st.Catalog[i].New = false
		known[a.st.Catalog[i].Ref] = true
	}
	var rows []state.CatalogRow
	fresh := 0
	for _, e := range catalog.Pick(msg.models, a.st.Budget().Freed) {
		if known[e.Ref] {
			continue
		}
		rows = append(rows, state.CatalogRow{Ref: e.Ref, Tags: e.Tags, New: e.New, Online: true})
		if e.New {
			fresh++
		}
	}
	a.st.Catalog = append(rows, a.st.Catalog...)
	a.filter[pCatalog], a.cursor[pCatalog] = "", 0
	if len(rows) == 0 {
		a.setStatus("The catalog is up to date", false)
	} else {
		a.setStatus(fmt.Sprintf("Added %d models, %d of them new", len(rows), fresh), false)
	}
	a.saveCatalog()
	var cmds []tea.Cmd
	for _, r := range rows {
		cmds = append(cmds, a.fetch(r.Ref))
	}
	return tea.Batch(cmds...)
}

func (a *App) saveCatalog() {
	var out []catalog.Entry
	for _, r := range a.st.Catalog {
		if r.Online {
			out = append(out, catalog.Entry{Ref: r.Ref, Tags: r.Tags, New: r.New})
		}
	}
	if err := a.env.SaveCatalog(out); err != nil {
		a.setStatus("Could not save the catalog: "+err.Error(), true)
	}
}

// dropUnusable removes a model found online that turned out to have nothing
// to download, or nothing the runners can read.
func (a *App) dropUnusable(mi *state.ModelInfo) {
	if !errors.Is(mi.Err, registry.ErrNotFound) && !errors.Is(mi.Err, registry.ErrNoModel) {
		return
	}
	items, at := a.catalogItems(), ""
	if c := a.cursor[pCatalog]; c < len(items) {
		at = items[c].Ref
	}
	n := len(a.st.Catalog)
	a.st.Catalog = slices.DeleteFunc(a.st.Catalog, func(r state.CatalogRow) bool { return r.Online && r.Ref == mi.Ref })
	if len(a.st.Catalog) == n {
		return
	}
	for i, r := range a.catalogItems() {
		if r.Ref == at {
			a.cursor[pCatalog] = i
		}
	}
	a.clampCursors()
	a.saveCatalog()
}
