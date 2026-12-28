// Package sysinfo reports the hardware and memory of the current machine.
package sysinfo

import (
	"context"
	"runtime"
)

const (
	KiB = 1 << 10
	MiB = 1 << 20
	GiB = 1 << 30
)

// Memory is the state of system memory, in bytes.
type Memory struct {
	Total     uint64
	Available uint64 // what can be allocated without swapping
	Free      uint64 // completely unused
	Cached    uint64 // file cache, mostly reclaimable
	SwapTotal uint64
	SwapUsed  uint64
	// CgroupLimit is the container memory limit, 0 if none. Total and
	// Available are already capped by it.
	CgroupLimit uint64
	// PressureFree is macOS's own estimate of free memory in percent
	// (kern.memorystatus_level); -1 when unknown.
	PressureFree int
}

// GPU describes one graphics device.
type GPU struct {
	Vendor     string
	Name       string
	Integrated bool // shares system RAM, no VRAM of its own
	Unified    bool // Apple Silicon unified memory
	VRAMTotal  uint64
	VRAMUsed   uint64
	// Limit is the share of unified memory the GPU may use (Apple only).
	Limit      uint64
	LimitIsSet bool // Limit comes from iogpu.wired_limit_mb, not the default
}

// Discrete reports whether the GPU has its own memory.
func (g GPU) Discrete() bool { return !g.Integrated && !g.Unified && g.VRAMTotal > 0 }

// CPU describes the processor.
type CPU struct {
	Model     string
	Cores     int // physical cores
	Threads   int // logical CPUs
	PerfCores int // performance cores on hybrid designs, 0 if unknown
}

// Info is a snapshot of the machine.
type Info struct {
	OS     string
	Arch   string
	CPU    CPU
	Memory Memory
	GPUs   []GPU
	Errors []string // non-fatal problems while collecting
}

// Collect gathers everything. It does not fail: problems end up in Errors.
func Collect(ctx context.Context) Info {
	info := Info{OS: runtime.GOOS, Arch: runtime.GOARCH}
	var err error
	if info.Memory, err = ReadMemory(); err != nil {
		info.Errors = append(info.Errors, "memory: "+err.Error())
	}
	info.CPU = readCPU()
	info.GPUs = readGPUs(ctx, info.Memory.Total, info.CPU.Model)
	return info
}

// Budget is how much memory models may use.
type Budget struct {
	Reserve uint64
	// Now is what a new model may use at this moment.
	Now uint64
	// Freed is what becomes reachable by closing applications and
	// unloading models.
	Freed uint64
	// VRAM is free memory on discrete GPUs, included in Now and Freed.
	VRAM uint64
	// GPULimited is set when Apple's GPU limit, not RAM, is the cap.
	GPULimited bool
}

// DefaultReserve is the memory left for the OS and other applications:
// 10% of RAM, at least 2 GiB.
func DefaultReserve(total uint64) uint64 {
	return max(2*GiB, total/10)
}

// vramMargin is left free on each discrete GPU for the driver and display.
const vramMargin = 512 * MiB

// Budget computes the model budget. reserve 0 means DefaultReserve.
func (i Info) Budget(reserve uint64) Budget {
	m := i.Memory
	if reserve == 0 {
		reserve = DefaultReserve(m.Total)
	}
	b := Budget{
		Reserve: reserve,
		Now:     sub(m.Available, reserve),
		Freed:   sub(m.Total, 2*reserve),
	}
	b.Freed = max(b.Freed, b.Now)

	for _, g := range i.GPUs {
		switch {
		case g.Unified && g.Limit > 0:
			if g.Limit < b.Freed {
				b.GPULimited = true
			}
			b.Now = min(b.Now, g.Limit)
			b.Freed = min(b.Freed, g.Limit)
		case g.Discrete():
			free := sub(sub(g.VRAMTotal, g.VRAMUsed), vramMargin)
			b.VRAM += free
			b.Now += free
			b.Freed += sub(g.VRAMTotal, vramMargin)
		}
	}
	return b
}

// sub is saturating subtraction.
func sub(a, b uint64) uint64 {
	if b >= a {
		return 0
	}
	return a - b
}

// AppleGPULimit is the default share of unified memory macOS lets the GPU
// wire: about two thirds up to 36 GiB, three quarters above.
func AppleGPULimit(total uint64) uint64 {
	if total <= 36*GiB {
		return total * 2 / 3
	}
	return total * 3 / 4
}
