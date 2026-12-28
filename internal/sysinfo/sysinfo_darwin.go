package sysinfo

import (
	"context"
	"encoding/binary"
	"os/exec"
	"runtime"
	"time"

	"golang.org/x/sys/unix"
)

// ReadMemory combines sysctl and vm_stat. macOS has no MemAvailable; free,
// speculative and inactive pages are what can be handed out without swapping.
func ReadMemory() (Memory, error) {
	total, err := unix.SysctlUint64("hw.memsize")
	if err != nil {
		return Memory{}, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "/usr/bin/vm_stat").Output()
	if err != nil {
		return Memory{Total: total, PressureFree: -1}, err
	}
	pages, pageSize := parseVMStat(string(out))
	m := memoryFromVMStat(total, pages, pageSize)

	// struct xsw_usage { u64 total, avail, used; u32 pagesize; bool encrypted }
	if raw, err := unix.SysctlRaw("vm.swapusage"); err == nil && len(raw) >= 24 {
		m.SwapTotal = binary.LittleEndian.Uint64(raw[0:8])
		m.SwapUsed = binary.LittleEndian.Uint64(raw[16:24])
	}
	if lvl, err := unix.SysctlUint32("kern.memorystatus_level"); err == nil {
		m.PressureFree = int(lvl)
	}
	return m, nil
}

func readCPU() CPU {
	c := CPU{Threads: runtime.NumCPU()}
	c.Model, _ = unix.Sysctl("machdep.cpu.brand_string")
	if v, err := unix.SysctlUint32("hw.physicalcpu"); err == nil {
		c.Cores = int(v)
	}
	if v, err := unix.SysctlUint32("hw.logicalcpu"); err == nil {
		c.Threads = int(v)
	}
	if v, err := unix.SysctlUint32("hw.perflevel0.physicalcpu"); err == nil {
		c.PerfCores = int(v)
	}
	if c.Cores == 0 {
		c.Cores = c.Threads
	}
	return c
}

func readGPUs(_ context.Context, total uint64, cpuModel string) []GPU {
	if runtime.GOARCH != "arm64" {
		// Intel Macs: Metal on these GPUs brings little for LLMs.
		return nil
	}
	g := GPU{Vendor: "Apple", Name: cpuModel + " GPU", Unified: true, Limit: AppleGPULimit(total)}
	if mb, err := unix.SysctlUint32("iogpu.wired_limit_mb"); err == nil && mb > 0 {
		g.Limit = uint64(mb) * MiB
		g.LimitIsSet = true
	}
	return []GPU{g}
}
