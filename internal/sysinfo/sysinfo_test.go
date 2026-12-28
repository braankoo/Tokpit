package sysinfo

import "testing"

const meminfo = `MemTotal:       31854232 kB
MemFree:        18764088 kB
MemAvailable:   25490568 kB
Buffers:          123456 kB
Cached:          5892228 kB
SwapTotal:       8388604 kB
SwapFree:        8388604 kB
`

func TestMeminfo(t *testing.T) {
	m := memoryFromMeminfo(parseMeminfo(meminfo))
	if m.Total != 31854232*KiB || m.Available != 25490568*KiB || m.Free != 18764088*KiB {
		t.Errorf("unexpected memory: %+v", m)
	}
	if m.SwapTotal != 8388604*KiB || m.SwapUsed != 0 {
		t.Errorf("swap: %+v", m)
	}
}

func TestMeminfoWithoutAvailable(t *testing.T) {
	m := memoryFromMeminfo(parseMeminfo("MemTotal: 1000 kB\nMemFree: 100 kB\nCached: 200 kB\nBuffers: 50 kB\n"))
	if m.Available != 350*KiB {
		t.Errorf("Available = %d, want %d", m.Available, 350*KiB)
	}
}

const vmStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            234567.
Pages inactive:                          200000.
Pages speculative:                         5000.
Pages throttled:                              0.
Pages wired down:                         98765.
Pages purgeable:                           1234.
"Translation faults":                 123456789.
File-backed pages:                       111111.
Anonymous pages:                         222222.
Pages occupied by compressor:             44444.
`

func TestVMStat(t *testing.T) {
	pages, ps := parseVMStat(vmStat)
	if ps != 16384 {
		t.Fatalf("page size = %d", ps)
	}
	m := memoryFromVMStat(32*GiB, pages, ps)
	if m.Free != 10000*16384 {
		t.Errorf("Free = %d", m.Free)
	}
	if want := uint64(10000+5000+200000) * 16384; m.Available != want {
		t.Errorf("Available = %d, want %d", m.Available, want)
	}
	if m.Cached != 111111*16384 {
		t.Errorf("Cached = %d", m.Cached)
	}
}

const cpuinfo = `processor	: 0
model name	: Test CPU
physical id	: 0
core id		: 0

processor	: 1
model name	: Test CPU
physical id	: 0
core id		: 0

processor	: 2
model name	: Test CPU
physical id	: 0
core id		: 1
`

func TestCPUInfo(t *testing.T) {
	model, cores := parseCPUInfo(cpuinfo)
	if model != "Test CPU" || cores != 2 {
		t.Errorf("model %q cores %d", model, cores)
	}
}

func TestCgroupPaths(t *testing.T) {
	if p, ok := parseCgroupV2Path("0::/user.slice/user-1000.slice\n"); !ok || p != "/user.slice/user-1000.slice" {
		t.Errorf("v2 path = %q %v", p, ok)
	}
	v1 := "12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n"
	if p, ok := parseCgroupV1MemoryPath(v1); !ok || p != "/docker/abc" {
		t.Errorf("v1 path = %q %v", p, ok)
	}
	if parseLimit("max") != 0 || parseLimit("9223372036854771712") != 0 || parseLimit("1073741824\n") != GiB {
		t.Error("parseLimit")
	}
}

func TestBudget(t *testing.T) {
	cpuOnly := Info{Memory: Memory{Total: 30 * GiB, Available: 24 * GiB}}
	b := cpuOnly.Budget(0)
	if b.Reserve != 3*GiB || b.Now != 21*GiB || b.Freed != 24*GiB {
		t.Errorf("cpu budget: %+v", b)
	}

	apple := Info{
		Memory: Memory{Total: 16 * GiB, Available: 14 * GiB},
		GPUs:   []GPU{{Unified: true, Limit: AppleGPULimit(16 * GiB)}},
	}
	b = apple.Budget(0)
	if want := AppleGPULimit(16 * GiB); b.Now != min(12*GiB, want) || b.Freed != want || !b.GPULimited {
		t.Errorf("apple budget: %+v", b)
	}

	nvidia := Info{
		Memory: Memory{Total: 32 * GiB, Available: 20 * GiB},
		GPUs:   []GPU{{Vendor: "NVIDIA", VRAMTotal: 12 * GiB, VRAMUsed: 1 * GiB}},
	}
	b = nvidia.Budget(0)
	vram := 11*GiB - vramMargin
	if b.VRAM != uint64(vram) || b.Now != 20*GiB-uint64(DefaultReserve(32*GiB))+uint64(vram) {
		t.Errorf("nvidia budget: %+v", b)
	}

	// Reserve larger than available must not underflow.
	tight := Info{Memory: Memory{Total: 4 * GiB, Available: 1 * GiB}}
	if b := tight.Budget(0); b.Now != 0 {
		t.Errorf("tight budget: %+v", b)
	}
}
