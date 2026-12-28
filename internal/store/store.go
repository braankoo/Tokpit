// Package store keeps conversations and measured speeds on disk.
package store

import (
	"cmp"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

// Kinds of conversation.
const (
	Chat  = "chat"
	Agent = "agent"
)

// Message is one entry of a conversation. Role is user, assistant, or tool
// for something the agent did.
type Message struct {
	Role     string `json:"role"`
	Content  string `json:"content"`
	Thinking string `json:"thinking,omitempty"`
	Reply    *Reply `json:"reply,omitempty"`
}

// Reply is what a reply cost.
type Reply struct {
	Runner     string  `json:"runner,omitempty"`
	Read       int     `json:"read,omitempty"`
	Cached     int     `json:"cached,omitempty"`
	Wrote      int     `json:"wrote,omitempty"`
	ReadSpeed  float64 `json:"read_speed,omitempty"`
	WriteSpeed float64 `json:"write_speed,omitempty"`
	Partial    bool    `json:"partial,omitempty"`
	NumCtx     int     `json:"num_ctx,omitempty"`
	Memory     uint64  `json:"memory,omitempty"`
	UpperBound bool    `json:"upper_bound,omitempty"`
}

// Conversation is a saved chat, or a session of the coding agent.
type Conversation struct {
	ID       string    `json:"id"`
	Kind     string    `json:"kind"`
	Model    string    `json:"model"`
	NumCtx   int       `json:"num_ctx,omitempty"`
	Created  time.Time `json:"created"`
	Updated  time.Time `json:"updated"`
	Messages []Message `json:"messages"`

	// The agent's folder, and the file in which Pi keeps the session.
	Dir     string `json:"dir,omitempty"`
	Session string `json:"session,omitempty"`
}

// Title is the first thing the user wrote, on one line.
func (c Conversation) Title() string {
	for _, m := range c.Messages {
		if m.Role == "user" {
			return strings.Join(strings.Fields(m.Content), " ")
		}
	}
	return "(empty)"
}

// Speed is a measurement of one model in one runner on this machine.
type Speed struct {
	Write  float64   `json:"write"` // tokens per second
	Read   float64   `json:"read,omitempty"`
	Memory uint64    `json:"memory,omitempty"`
	Ctx    int       `json:"ctx,omitempty"`
	At     time.Time `json:"at"`
}

// Store keeps its files under dir; with an empty dir it only remembers.
type Store struct {
	dir    string
	mu     sync.Mutex
	mem    map[string][]byte
	speeds map[string]Speed // by speedKey; nil until read
}

func New(dir string) *Store { return &Store{dir: dir, mem: map[string][]byte{}} }

func (s *Store) chatDir() string { return filepath.Join(s.dir, "conversations") }

// NewID names a conversation started at t; names sort by time.
func NewID(t time.Time) string {
	b := make([]byte, 4)
	_, _ = rand.Read(b)
	return t.Format("20060102-150405-") + hex.EncodeToString(b)
}

func validID(id string) bool {
	return id != "" && !strings.ContainsAny(id, `/\`) && !strings.HasPrefix(id, ".")
}

// Save writes a conversation, replacing its earlier version.
func (s *Store) Save(c Conversation) error {
	if !validID(c.ID) {
		return errors.New("conversation without a valid ID")
	}
	b, err := json.MarshalIndent(c, "", " ")
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dir == "" {
		s.mem[c.ID] = b
		return nil
	}
	return writeFile(filepath.Join(s.chatDir(), c.ID+".json"), b)
}

// List returns all conversations, the latest first. Files it cannot read
// are left alone and counted.
func (s *Store) List() (list []Conversation, unreadable int, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	add := func(b []byte) {
		var c Conversation
		if json.Unmarshal(b, &c) != nil || !validID(c.ID) {
			unreadable++
			return
		}
		list = append(list, c)
	}
	if s.dir == "" {
		for _, b := range s.mem {
			add(b)
		}
	} else {
		entries, err := os.ReadDir(s.chatDir())
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, 0, err
		}
		for _, e := range entries {
			if filepath.Ext(e.Name()) != ".json" {
				continue
			}
			b, err := os.ReadFile(filepath.Join(s.chatDir(), e.Name()))
			if err != nil {
				unreadable++
				continue
			}
			add(b)
		}
	}
	slices.SortFunc(list, func(a, b Conversation) int {
		return cmp.Or(b.Updated.Compare(a.Updated), strings.Compare(b.ID, a.ID))
	})
	return list, unreadable, nil
}

// Delete removes a conversation.
func (s *Store) Delete(id string) error {
	if !validID(id) {
		return errors.New("not a conversation: " + id)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dir == "" {
		delete(s.mem, id)
		return nil
	}
	err := os.Remove(filepath.Join(s.chatDir(), id+".json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

// ─── Speeds ────────────────────────────────────────────────────────────────

func speedKey(model, runner string) string { return model + " " + runner }

func (s *Store) readSpeeds() {
	if s.speeds != nil {
		return
	}
	s.speeds = map[string]Speed{}
	if s.dir != "" {
		if b, err := os.ReadFile(filepath.Join(s.dir, "speeds.json")); err == nil {
			_ = json.Unmarshal(b, &s.speeds) // measured again when lost
		}
		if s.speeds == nil { // the file said null
			s.speeds = map[string]Speed{}
		}
	}
}

// Speed returns the last measurement of model in runner.
func (s *Store) Speed(model, runner string) (Speed, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.readSpeeds()
	v, ok := s.speeds[speedKey(model, runner)]
	return v, ok
}

// SetSpeed remembers a measurement.
func (s *Store) SetSpeed(model, runner string, v Speed) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.readSpeeds()
	s.speeds[speedKey(model, runner)] = v
	if s.dir == "" {
		return nil
	}
	b, err := json.MarshalIndent(s.speeds, "", "  ")
	if err != nil {
		return err
	}
	return writeFile(filepath.Join(s.dir, "speeds.json"), b)
}

// writeFile replaces path in one step. Conversations are private, so only
// the user can read them.
func writeFile(path string, b []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".tmp-*") // readable by the user only
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	if e := f.Close(); err == nil {
		err = e
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	if err != nil {
		os.Remove(f.Name())
	}
	return err
}

// ─── Export ────────────────────────────────────────────────────────────────

// Markdown renders a conversation for reading elsewhere.
func (c Conversation) Markdown() string {
	var b strings.Builder
	fmt.Fprintf(&b, "# %s\n\n", c.Title())
	what := "Chat"
	if c.Kind == Agent {
		what = "Coding agent"
	}
	fmt.Fprintf(&b, "%s with %s, %s", what, c.Model, c.Created.Local().Format("2 January 2006 15:04"))
	if c.Dir != "" {
		fmt.Fprintf(&b, ", in `%s`", c.Dir)
	}
	b.WriteString("\n")
	prev := ""
	for _, m := range c.Messages {
		switch m.Role {
		case "tool":
			if prev != "tool" {
				b.WriteString("\n")
			}
			fmt.Fprintf(&b, "- `%s`\n", strings.ReplaceAll(m.Content, "`", "'"))
		case "user":
			fmt.Fprintf(&b, "\n## You\n\n%s\n", strings.TrimSpace(m.Content))
		default:
			if prev == "user" || prev == "" {
				fmt.Fprintf(&b, "\n## %s\n", c.Model)
			}
			fmt.Fprintf(&b, "\n%s\n", strings.TrimSpace(m.Content))
		}
		prev = m.Role
	}
	return b.String()
}

// Export writes the conversation as Markdown into dir under a new name.
func (c Conversation) Export(dir string) (string, error) {
	slug := strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9':
			return r
		case r >= 'A' && r <= 'Z':
			return r + 'a' - 'A'
		}
		return '-'
	}, c.Title())
	words := strings.FieldsFunc(slug, func(r rune) bool { return r == '-' })
	name := "tokpit-" + c.Created.Local().Format("2006-01-02")
	for _, w := range words {
		if len(name)+len(w) > 60 {
			break
		}
		name += "-" + w
	}
	for i := 1; ; i++ {
		p := filepath.Join(dir, name+".md")
		if i > 1 {
			p = filepath.Join(dir, fmt.Sprintf("%s-%d.md", name, i))
		}
		f, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if errors.Is(err, os.ErrExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		_, err = f.WriteString(c.Markdown())
		if e := f.Close(); err == nil {
			err = e
		}
		return p, err
	}
}
