package state

import "time"

// TaskState is the life cycle of a background task.
type TaskState int

const (
	TaskRunning TaskState = iota
	TaskDone
	TaskFailed
	TaskCancelled
)

// TaskKind is what a task does.
type TaskKind int

const (
	TaskModel   TaskKind = iota // download a model through Ollama
	TaskRuntime                 // download and install a runtime
)

// Task is background work shown in the Tasks panel.
type Task struct {
	ID       int
	Kind     TaskKind
	Ref      string // model reference, or runtime name
	State    TaskState
	Status   string
	Err      string
	Expected uint64 // size known before starting
	Started  time.Time
	Finished time.Time
	Speed    float64 // bytes per second, smoothed

	layers   map[string][2]uint64 // digest → completed, total
	lastDone uint64
	lastAt   time.Time
}

// NewTask starts tracking a download of ref.
func NewTask(id int, ref string, expected uint64, now time.Time) *Task {
	return &Task{
		ID: id, Ref: ref, State: TaskRunning, Status: "starting",
		Expected: expected, Started: now, lastAt: now,
		layers: map[string][2]uint64{},
	}
}

// Progress records a progress report for one layer.
func (t *Task) Progress(status, digest string, completed, total uint64, now time.Time) {
	t.Status = status
	if digest != "" && total > 0 {
		t.layers[digest] = [2]uint64{completed, total}
	}
	done, _ := t.Totals()
	if dt := now.Sub(t.lastAt).Seconds(); dt >= 0.5 {
		inst := float64(sub(done, t.lastDone)) / dt
		if t.Speed == 0 {
			t.Speed = inst
		} else {
			t.Speed = 0.7*t.Speed + 0.3*inst
		}
		t.lastDone, t.lastAt = done, now
	}
}

// Finish ends the task.
func (t *Task) Finish(state TaskState, err string, now time.Time) {
	t.State, t.Err, t.Finished = state, err, now
	if state == TaskDone {
		_, total := t.Totals()
		t.layers = map[string][2]uint64{"all": {total, total}}
	}
}

// Totals sums all layers; total is at least the expected size.
func (t *Task) Totals() (done, total uint64) {
	for _, l := range t.layers {
		done += l[0]
		total += l[1]
	}
	return done, max(total, t.Expected)
}

// Fraction is the completed share, 0 to 1.
func (t *Task) Fraction() float64 {
	done, total := t.Totals()
	if total == 0 {
		return 0
	}
	return min(1, float64(done)/float64(total))
}

// ETA is the estimated time left, 0 if unknown.
func (t *Task) ETA() time.Duration {
	done, total := t.Totals()
	if t.Speed <= 0 || done >= total {
		return 0
	}
	return time.Duration(float64(total-done)/t.Speed) * time.Second
}

func sub(a, b uint64) uint64 {
	if b >= a {
		return 0
	}
	return a - b
}
