package catalog

import (
	"testing"

	"github.com/braankoo/Tokpit/internal/registry"
)

func TestEntries(t *testing.T) {
	seen := map[string]bool{}
	for _, e := range Entries() {
		r, err := registry.ParseRef(e.Ref)
		if err != nil {
			t.Errorf("%s: %v", e.Ref, err)
		}
		if r.String() != e.Ref {
			t.Errorf("%s: not in canonical form (%s)", e.Ref, r)
		}
		if seen[e.Ref] {
			t.Errorf("%s: duplicate", e.Ref)
		}
		seen[e.Ref] = true
	}
}
