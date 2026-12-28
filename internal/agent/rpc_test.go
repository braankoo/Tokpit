package agent

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// Records as Pi 1.5.2 wrote them.
func TestParse(t *testing.T) {
	one := func(line string) Event {
		t.Helper()
		ev, ok := parse([]byte(line))
		if !ok {
			t.Fatalf("not understood: %s", line)
		}
		return ev
	}
	if ev := one(`{"type":"message_update","usage":{},"assistantMessageEvent":{"type":"thinking_delta","contentIndex":0,"delta":"Okay"}}`); ev.Kind != Thinking || ev.Delta != "Okay" {
		t.Errorf("%+v", ev)
	}
	ev := one(`{"type":"extension_ui_request","id":"8309","method":"confirm","title":"tokpit-approve","message":"{\"tool\":\"edit\",\"input\":{\"path\":\"a.txt\",\"edits\":[{\"oldText\":\"old\",\"newText\":\"new\"}]},\"outside\":true}"}`)
	if ev.Kind != Approve || ev.ID != "8309" || ev.Tool.Name != "edit" || !ev.Tool.Outside || ev.Tool.Input["path"] != "a.txt" {
		t.Errorf("%+v", ev)
	}
	ev = one(`{"type":"tool_execution_end","toolCallId":"c02","toolName":"edit","result":{"content":[{"type":"text","text":"Successfully replaced 1 block(s) in a.txt."}],"details":{"diff":"-1 old line\n+1 new line","firstChangedLine":1}},"isError":false,"durationMs":6}`)
	if ev.Kind != ToolEnd || ev.Tool.Diff != "-1 old line\n+1 new line" || ev.Tool.Failed || ev.Tool.ID != "c02" {
		t.Errorf("%+v", ev)
	}
	ev = one(`{"type":"message_end","message":{"role":"assistant","content":[],"usage":{"input":400,"output":287,"cacheRead":1240,"cacheWrite":0},"stopReason":"stop"}}`)
	if ev.Kind != MessageEnd || ev.Usage != (Usage{400, 1240, 287}) || ev.Err != "" {
		t.Errorf("%+v", ev)
	}
	if ev := one(`{"type":"extension_ui_request","id":"9","method":"select","title":"Pick","options":["a"]}`); ev.Kind != unanswerable {
		t.Errorf("%+v", ev)
	}
	if ev := one(`{"type":"response","command":"prompt","success":false,"error":"no"}`); ev.Kind != Failed || ev.Err != "no" {
		t.Errorf("%+v", ev)
	}
	for _, line := range []string{"", "not json", `{"type":"turn_start"}`, `{"type":"message_end","message":{"role":"user","content":"x"}}`,
		`{"type":"response","command":"prompt","success":true}`} {
		if ev, ok := parse([]byte(line)); ok {
			t.Errorf("%q gave %+v", line, ev)
		}
	}
}

func TestUnexpectedExit(t *testing.T) {
	c, err := start(exec.Command("sh", "-c", "echo 'cannot find model' >&2; exit 3"))
	if err != nil {
		t.Fatal(err)
	}
	var last Event
	for ev := range c.Events() {
		last = ev
	}
	if last.Kind != Exited || !strings.Contains(last.Err, "cannot find model") {
		t.Errorf("%+v", last)
	}
	if c.Prompt("x") == nil {
		t.Error("sending to a dead process must fail")
	}
	c.Close()
}

func TestCloseEndsStubbornProcess(t *testing.T) {
	t.Parallel()
	c, err := start(exec.Command("sh", "-c", "sleep 60")) // ignores stdin closing
	if err != nil {
		t.Fatal(err)
	}
	began := time.Now()
	c.Close()
	if d := time.Since(began); d > 5*time.Second {
		t.Errorf("took %v", d)
	}
}

// lastModel is what the latest request to a scriptedModel asked for.
var lastModel atomic.Value

// scriptedModel is an OpenAI-compatible server: for each message it makes
// the given tool calls in turn, then says "done".
func scriptedModel(t *testing.T, calls ...[2]string) *httptest.Server {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model    string `json:"model"`
			Messages []struct {
				Role string `json:"role"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		lastModel.Store(req.Model)
		n := 0
		for _, m := range req.Messages {
			if m.Role == "tool" {
				n++
			}
		}
		chunk := func(delta map[string]any, finish any) {
			b, _ := json.Marshal(map[string]any{"id": "x", "object": "chat.completion.chunk", "model": "m",
				"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if n < len(calls) {
			chunk(map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"index": 0, "id": fmt.Sprint("c", n), "type": "function",
				"function": map[string]any{"name": calls[n][0], "arguments": calls[n][1]}}}}, nil)
			chunk(map[string]any{}, "tool_calls")
		} else {
			chunk(map[string]any{"role": "assistant", "content": "done"}, nil)
			chunk(map[string]any{}, "stop")
		}
		fmt.Fprint(w, "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5,\"total_tokens\":105}}\n\ndata: [DONE]\n\n")
	}))
	t.Cleanup(s.Close)
	return s
}

// The real Pi against a scripted model. Run with TOKPIT_LIVE=1.
func TestLivePi(t *testing.T) {
	bin := Find()
	if os.Getenv("TOKPIT_LIVE") == "" || bin == "" {
		t.Skip("set TOKPIT_LIVE=1, with Pi installed")
	}
	root := t.TempDir()
	dir := filepath.Join(root, "project")
	os.Mkdir(dir, 0o755)
	os.WriteFile(filepath.Join(dir, "a.txt"), []byte("old line\n"), 0o644)
	os.WriteFile(filepath.Join(root, "secret.txt"), []byte("secret\n"), 0o644)
	t.Setenv("PI_CODING_AGENT_DIR", filepath.Join(root, "pi"))
	t.Setenv("PI_OFFLINE", "1")
	t.Setenv("PI_CODING_AGENT_SESSION_DIR", filepath.Join(root, "sessions"))
	model := scriptedModel(t,
		[2]string{"read", `{"path":"a.txt"}`},
		[2]string{"read", `{"path":"../secret.txt"}`},
		[2]string{"edit", `{"path":"a.txt","edits":[{"oldText":"old line","newText":"new line"}]}`},
		[2]string{"bash", `{"command":"touch ran"}`},
		[2]string{"bash", `{"command":"sleep 30"}`})
	c, err := Start(bin, filepath.Join(root, "ext"), Session{Dir: dir, URL: model.URL, Model: "qwen3:4b", Name: "m", Ctx: 32768})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if err := c.Prompt("go"); err != nil {
		t.Fatal(err)
	}
	var asked []string
	saved := ""
	timeout := time.After(25 * time.Second)
	for settled := false; !settled; {
		select {
		case ev, ok := <-c.Events():
			switch {
			case !ok || ev.Kind == Exited || ev.Kind == Failed || ev.Kind == MessageEnd && ev.Err != "" && len(asked) < 4:
				t.Fatalf("%+v", ev)
			case ev.Kind == Opened:
				saved = ev.ID
			case ev.Kind == Approve:
				asked = append(asked, fmt.Sprint(ev.Tool.Name, " ", ev.Tool.Outside))
				switch len(asked) {
				case 1, 3: // the secret and the first command
					c.Answer(ev.ID, false)
				case 2:
					c.Answer(ev.ID, true)
				default: // stop while the question is open, as esc does
					c.Answer(ev.ID, false)
					c.Abort()
				}
			case ev.Kind == ToolEnd && strings.Contains(ev.Tool.Output, "secret\n"):
				t.Error("a refused read must not happen")
			case ev.Kind == Settled:
				settled = true
			}
		case <-timeout:
			t.Fatalf("no end; asked %v", asked)
		}
	}
	if got := strings.Join(asked, ","); got != "read true,edit false,bash false,bash false" {
		t.Errorf("asked %s", got)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "a.txt")); string(b) != "new line\n" {
		t.Errorf("a.txt = %q", b)
	}
	if _, err := os.Stat(filepath.Join(dir, "ran")); err == nil {
		t.Error("a refused command must not run")
	}

	// Go on with it under the name another runner uses.
	c.Close()
	if saved == "" {
		t.Fatal("Pi did not say where it keeps the session")
	}
	// Sessions from before the app was renamed name another provider.
	b, _ := os.ReadFile(saved)
	if !strings.Contains(string(b), `"provider":"tokpit"`) {
		t.Fatal("the session does not name its provider")
	}
	os.WriteFile(saved, []byte(strings.ReplaceAll(string(b), `"provider":"tokpit"`, `"provider":"lm"`)), 0o600)
	c, err = Start(bin, filepath.Join(root, "ext"), Session{Dir: dir, URL: model.URL, Model: "other", Name: "m", Ctx: 32768, Resume: saved})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	var past []Event
	for ev := range c.Events() {
		if ev.Kind == Exited {
			t.Fatalf("%+v", ev)
		}
		if ev.Kind == Replay {
			past = ev.Past
			break
		}
	}
	got := ""
	for _, ev := range past {
		if ev.Kind == User || ev.Kind == ToolEnd && ev.Tool.Diff != "" {
			got += ev.Delta + ev.Tool.Name + " "
		}
	}
	if got != "go edit " {
		t.Errorf("earlier events: %q (%d)", got, len(past))
	}
	if err := c.Prompt("and now?"); err != nil {
		t.Fatal(err)
	}
	for ev := range c.Events() {
		if ev.Kind == Failed || ev.Kind == Exited || ev.Kind == Approve || ev.Err != "" {
			t.Fatalf("%+v", ev)
		}
		if ev.Kind == Settled {
			break
		}
	}
	if m := lastModel.Load(); m != "other" {
		t.Errorf("the resumed session used model %v", m)
	}
	if _, err := Start(bin, filepath.Join(root, "ext"), Session{Dir: dir, Resume: saved + "x"}); err == nil {
		t.Error("a missing session must not start a new one")
	}
}
