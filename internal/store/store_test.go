package store

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestConversations(t *testing.T) {
	now := time.Date(2026, 12, 28, 12, 0, 0, 0, time.UTC)
	for _, dir := range []string{"", t.TempDir()} {
		s := New(dir)
		if l, _, err := s.List(); err != nil || len(l) != 0 {
			t.Fatalf("empty store: %v %v", l, err)
		}
		old := Conversation{ID: NewID(now), Kind: Chat, Model: "m", Updated: now, Messages: []Message{
			{Role: "user", Content: "hello\nthere"}, {Role: "assistant", Content: "hi", Reply: &Reply{Read: 5, Wrote: 1}}}}
		later := Conversation{ID: NewID(now), Kind: Agent, Updated: now.Add(time.Hour)}
		for _, c := range []Conversation{old, later, old} {
			if err := s.Save(c); err != nil {
				t.Fatal(err)
			}
		}
		l, _, err := s.List()
		if err != nil || len(l) != 2 || l[0].ID != later.ID || l[1].Title() != "hello there" || l[1].Messages[1].Reply.Read != 5 {
			t.Fatalf("%+v %v", l, err)
		}
		if err := s.Delete(old.ID); err != nil {
			t.Fatal(err)
		}
		if l, _, _ := s.List(); len(l) != 1 {
			t.Errorf("not deleted: %+v", l)
		}
		for _, id := range []string{"", "../x", ".hidden"} {
			if s.Save(Conversation{ID: id}) == nil || s.Delete(id) == nil {
				t.Errorf("%q must be refused", id)
			}
		}
	}
}

func TestFilesArePrivateAndDamageIsKept(t *testing.T) {
	dir := t.TempDir()
	s := New(dir)
	c := Conversation{ID: NewID(time.Now())}
	if err := s.Save(c); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, "conversations", c.ID+".json")
	if fi, _ := os.Stat(p); fi.Mode().Perm() != 0o600 {
		t.Errorf("mode %v", fi.Mode())
	}
	bad := filepath.Join(dir, "conversations", "bad.json")
	os.WriteFile(bad, []byte("{"), 0o600)
	if l, n, err := s.List(); len(l) != 1 || n != 1 || err != nil {
		t.Errorf("%v %d %v", l, n, err)
	}
	if _, err := os.Stat(bad); err != nil {
		t.Error("a damaged file must stay")
	}
}

func TestSpeeds(t *testing.T) {
	dir := t.TempDir()
	if _, ok := New(dir).Speed("m", "ollama"); ok {
		t.Error("nothing was measured")
	}
	if err := New(dir).SetSpeed("m", "ollama", Speed{Write: 12.5}); err != nil {
		t.Fatal(err)
	}
	if v, ok := New(dir).Speed("m", "ollama"); !ok || v.Write != 12.5 {
		t.Errorf("%+v", v)
	}
}

func TestExport(t *testing.T) {
	dir := t.TempDir()
	c := Conversation{Kind: Agent, Model: "qwen3:4b", Created: time.Date(2026, 12, 28, 12, 0, 0, 0, time.Local), Dir: "/p", Messages: []Message{
		{Role: "user", Content: "Fix ../../etc: čćž please"}, {Role: "tool", Content: "edit a.txt"}, {Role: "assistant", Content: "Done."}}}
	p1, err := c.Export(dir)
	if err != nil {
		t.Fatal(err)
	}
	p2, _ := c.Export(dir)
	if filepath.Dir(p1) != dir || filepath.Base(p1) != "tokpit-2026-12-28-fix-etc-please.md" || p1 == p2 {
		t.Errorf("%s, %s", p1, p2)
	}
	b, _ := os.ReadFile(p1)
	for _, want := range []string{"## You\n\nFix", "- `edit a.txt`", "\nDone.\n", "Coding agent with qwen3:4b"} {
		if !strings.Contains(string(b), want) {
			t.Errorf("lacks %q:\n%s", want, b)
		}
	}
}
