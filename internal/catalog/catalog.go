// Package catalog is the built-in list of suggested models. It holds names
// only: every number shown for a model is read from the model file itself.
package catalog

import (
	_ "embed"
	"encoding/json"
)

//go:embed catalog.json
var data []byte

// Entry is one suggested model.
type Entry struct {
	Ref  string   `json:"ref"`
	Tags []string `json:"tags"`
	New  bool     `json:"new,omitempty"` // only for models found online
}

// Entries returns the catalog in display order (smallest first).
func Entries() []Entry {
	var out []Entry
	if err := json.Unmarshal(data, &out); err != nil {
		panic("catalog.json: " + err.Error()) // caught by tests
	}
	return out
}
