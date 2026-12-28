package state

import (
	"testing"
	"time"

	"github.com/braankoo/Tokpit/internal/config"
	"github.com/braankoo/Tokpit/internal/fit"
	"github.com/braankoo/Tokpit/internal/ollama"
	"github.com/braankoo/Tokpit/internal/sysinfo"
)

const gib = 1 << 30

func llama8B(t *testing.T) fit.Arch {
	a, err := fit.ArchFromMetadata(map[string]any{
		"general.architecture":          "llama",
		"llama.block_count":             float64(32),
		"llama.context_length":          float64(131072),
		"llama.embedding_length":        float64(4096),
		"llama.attention.head_count":    float64(32),
		"llama.attention.head_count_kv": float64(8),
	})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestDefaultCtx(t *testing.T) {
	s := New(&config.Config{}, nil)
	s.Sys = sysinfo.Info{Memory: sysinfo.Memory{Total: 32 * gib, Available: 28 * gib}}
	s.Info["m"] = &ModelInfo{Ref: "m", Weights: 5 * gib, Arch: llama8B(t), HasArch: true}

	if got := s.DefaultCtx("m"); got != 8192 {
		t.Errorf("default = %d, want 8192", got)
	}
	s.Config.SetModelCtx("m", 32768)
	if got := s.DefaultCtx("m"); got != 32768 {
		t.Errorf("remembered = %d, want 32768", got)
	}
	s.Config.SetModelCtx("m", 1<<20)
	if got := s.DefaultCtx("m"); got != 131072 {
		t.Errorf("capped = %d, want 131072", got)
	}
}

func TestResourcesForLoadedModel(t *testing.T) {
	s := New(nil, nil)
	s.Sys = sysinfo.Info{Memory: sysinfo.Memory{Total: 32 * gib, Available: 20 * gib}}
	s.Running = []Loaded{{Running: ollama.Running{Name: "m", Size: 6 * gib}, Runner: Ollama}}
	if got, want := s.ResourcesFor("m").Now, s.Resources().Now+6*gib; got != want {
		t.Errorf("ResourcesFor = %d, want %d", got, want)
	}
	if s.LoadedBytes() != 6*gib {
		t.Errorf("LoadedBytes = %d", s.LoadedBytes())
	}
}

func TestTaskProgress(t *testing.T) {
	t0 := time.Unix(0, 0)
	task := NewTask(1, "m", 1000, t0)
	task.Progress("pulling a", "a", 0, 800, t0)
	task.Progress("pulling a", "a", 400, 800, t0.Add(time.Second))
	task.Progress("pulling b", "b", 100, 200, t0.Add(2*time.Second))
	done, total := task.Totals()
	if done != 500 || total != 1000 {
		t.Errorf("totals = %d/%d, want 500/1000", done, total)
	}
	if task.Speed <= 0 || task.ETA() <= 0 {
		t.Errorf("speed %v eta %v", task.Speed, task.ETA())
	}
	task.Finish(TaskDone, "", t0.Add(3*time.Second))
	if task.Fraction() != 1 {
		t.Errorf("finished fraction = %v", task.Fraction())
	}
}
