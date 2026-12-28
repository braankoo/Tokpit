package sysinfo

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// ReadMemory reads /proc/meminfo and applies any cgroup limit.
func ReadMemory() (Memory, error) {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return Memory{}, err
	}
	m := memoryFromMeminfo(parseMeminfo(string(b)))
	if limit, usage := cgroupLimit(); limit > 0 && limit < m.Total {
		m.CgroupLimit = limit
		m.Total = limit
		m.Available = min(m.Available, sub(limit, usage))
		m.Free = min(m.Free, m.Available)
	}
	return m, nil
}

// cgroupLimit returns the tightest memory limit on this process's cgroup and
// its ancestors, with the usage at that level. 0 means unlimited.
func cgroupLimit() (limit, usage uint64) {
	b, err := os.ReadFile("/proc/self/cgroup")
	if err != nil {
		return 0, 0
	}
	if p, ok := parseCgroupV2Path(string(b)); ok {
		for dir := filepath.Join("/sys/fs/cgroup", p); strings.HasPrefix(dir, "/sys/fs/cgroup"); dir = filepath.Dir(dir) {
			l := parseLimit(readString(filepath.Join(dir, "memory.max")))
			if l > 0 && (limit == 0 || l < limit) {
				limit = l
				usage, _ = strconv.ParseUint(readString(filepath.Join(dir, "memory.current")), 10, 64)
			}
			if dir == "/sys/fs/cgroup" {
				break
			}
		}
		if limit > 0 {
			return limit, usage
		}
	}
	if p, ok := parseCgroupV1MemoryPath(string(b)); ok {
		// Inside a container the path is often not visible; try the root too.
		for _, dir := range []string{filepath.Join("/sys/fs/cgroup/memory", p), "/sys/fs/cgroup/memory"} {
			if l := parseLimit(readString(filepath.Join(dir, "memory.limit_in_bytes"))); l > 0 {
				u, _ := strconv.ParseUint(readString(filepath.Join(dir, "memory.usage_in_bytes")), 10, 64)
				return l, u
			}
		}
	}
	return 0, 0
}

func readString(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func readCPU() CPU {
	c := CPU{Threads: runtime.NumCPU()}
	if b, err := os.ReadFile("/proc/cpuinfo"); err == nil {
		c.Model, c.Cores = parseCPUInfo(string(b))
	}
	if c.Cores == 0 || c.Cores > c.Threads {
		c.Cores = c.Threads
	}
	return c
}

func readGPUs(ctx context.Context, _ uint64, _ string) []GPU {
	gpus := nvidiaGPUs(ctx)
	haveNvidia := len(gpus) > 0

	cards, _ := filepath.Glob("/sys/class/drm/card[0-9]*")
	for _, card := range cards {
		if strings.Contains(filepath.Base(card), "-") {
			continue // connectors such as card0-HDMI-A-1
		}
		dev := filepath.Join(card, "device")
		vendor := readString(filepath.Join(dev, "vendor"))
		g := GPU{Name: pciName(ctx, dev)}
		switch vendor {
		case "0x10de":
			if haveNvidia {
				continue
			}
			g.Vendor = "NVIDIA"
			if g.Name == "" {
				g.Name = "NVIDIA GPU (nvidia-smi not found, VRAM unknown)"
			}
		case "0x1002":
			g.Vendor = "AMD"
			g.VRAMTotal, _ = strconv.ParseUint(readString(filepath.Join(dev, "mem_info_vram_total")), 10, 64)
			g.VRAMUsed, _ = strconv.ParseUint(readString(filepath.Join(dev, "mem_info_vram_used")), 10, 64)
			// APUs report a small carve-out as VRAM.
			g.Integrated = g.VRAMTotal <= 2*GiB
		case "0x8086":
			g.Vendor = "Intel"
			g.Integrated = true
		default:
			continue
		}
		if g.Name == "" {
			g.Name = g.Vendor + " graphics"
		}
		gpus = append(gpus, g)
	}
	return gpus
}

func nvidiaGPUs(ctx context.Context) []GPU {
	if _, err := exec.LookPath("nvidia-smi"); err != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "nvidia-smi",
		"--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil
	}
	var gpus []GPU
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		f := strings.Split(line, ",")
		if len(f) != 3 {
			continue
		}
		total, _ := strconv.ParseUint(strings.TrimSpace(f[1]), 10, 64)
		used, _ := strconv.ParseUint(strings.TrimSpace(f[2]), 10, 64)
		gpus = append(gpus, GPU{
			Vendor:    "NVIDIA",
			Name:      strings.TrimSpace(f[0]),
			VRAMTotal: total * MiB,
			VRAMUsed:  used * MiB,
		})
	}
	return gpus
}

// pciName asks lspci for a readable device name; empty if unavailable.
func pciName(ctx context.Context, dev string) string {
	slot := ""
	for _, line := range strings.Split(readString(filepath.Join(dev, "uevent")), "\n") {
		if v, ok := strings.CutPrefix(line, "PCI_SLOT_NAME="); ok {
			slot = v
		}
	}
	if slot == "" {
		return ""
	}
	if _, err := exec.LookPath("lspci"); err != nil {
		return ""
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "lspci", "-s", slot).Output()
	if err != nil {
		return ""
	}
	// "00:02.0 VGA compatible controller: Intel Corporation Raptor Lake-P [Intel Graphics] (rev 04)"
	_, name, ok := strings.Cut(strings.TrimSpace(string(out)), ": ")
	if !ok {
		return ""
	}
	if i := strings.LastIndex(name, " (rev "); i > 0 {
		name = name[:i]
	}
	return name
}
