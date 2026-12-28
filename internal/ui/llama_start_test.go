package ui

import (
	"context"
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/braankoo/Tokpit/internal/llamacpp"
)

// slowLlama answers after a while.
type slowLlama struct {
	llamaAPI
	after time.Duration
}

func (s slowLlama) Wait(ctx context.Context) error {
	select {
	case <-time.After(s.after):
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func TestWaitForLlamaCppStart(t *testing.T) {
	t.Parallel()
	const never = time.Hour
	for _, c := range []struct {
		name        string
		after, dies time.Duration
		wantErr     string
		atMost      time.Duration
	}{
		{name: "slow start", after: 30 * time.Second, dies: never, atMost: 30 * time.Second},
		{name: "died", after: never, dies: 2 * time.Second, wantErr: "stopped while it was starting", atMost: 3 * time.Second},
		{name: "hangs", after: never, dies: never, wantErr: context.DeadlineExceeded.Error(), atMost: llamaStartTimeout},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				start := time.Now()
				r := &llamaRunner{env: Env{LlamaCppServer: func() (llamacpp.Server, bool) {
					return llamacpp.Server{}, time.Since(start) < c.dies
				}}}
				err := r.waitReady(t.Context(), slowLlama{after: c.after})
				if err == nil {
					err = errors.New("")
				}
				if c.wantErr == "" && err.Error() != "" || !strings.Contains(err.Error(), c.wantErr) {
					t.Errorf("err = %v, want %q", err, c.wantErr)
				}
				if took := time.Since(start); took > c.atMost {
					t.Errorf("took %s, want at most %s", took, c.atMost)
				}
			})
		})
	}
}
