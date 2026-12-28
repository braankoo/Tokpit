package sysinfo

import (
	"bufio"
	"regexp"
	"strconv"
	"strings"
)

// Parsers for OS-specific text formats. They have no build constraints so
// both platforms' formats are tested everywhere.

// parseMeminfo reads /proc/meminfo into a map of bytes.
func parseMeminfo(s string) map[string]uint64 {
	out := map[string]uint64{}
	sc := bufio.NewScanner(strings.NewReader(s))
	for sc.Scan() {
		name, rest, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		v, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			continue
		}
		if len(fields) > 1 && fields[1] == "kB" {
			v *= KiB
		}
		out[name] = v
	}
	return out
}

func memoryFromMeminfo(mi map[string]uint64) Memory {
	m := Memory{
		Total:        mi["MemTotal"],
		Free:         mi["MemFree"],
		Cached:       mi["Cached"],
		SwapTotal:    mi["SwapTotal"],
		SwapUsed:     sub(mi["SwapTotal"], mi["SwapFree"]),
		PressureFree: -1,
	}
	if v, ok := mi["MemAvailable"]; ok {
		m.Available = v
	} else {
		// Kernels before 3.14 lack MemAvailable.
		m.Available = mi["MemFree"] + mi["Cached"] + mi["Buffers"]
	}
	return m
}

var vmStatPageSize = regexp.MustCompile(`page size of (\d+) bytes`)

// parseVMStat reads macOS vm_stat output into page counts and the page size.
func parseVMStat(s string) (pages map[string]uint64, pageSize uint64) {
	pages = map[string]uint64{}
	pageSize = 4096
	if m := vmStatPageSize.FindStringSubmatch(s); m != nil {
		if v, err := strconv.ParseUint(m[1], 10, 64); err == nil {
			pageSize = v
		}
	}
	sc := bufio.NewScanner(strings.NewReader(s))
	for sc.Scan() {
		name, rest, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		v, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimSpace(rest), "."), 10, 64)
		if err != nil {
			continue
		}
		pages[strings.TrimSpace(name)] = v
	}
	return pages, pageSize
}

func memoryFromVMStat(total uint64, pages map[string]uint64, pageSize uint64) Memory {
	free := pages["Pages free"] * pageSize
	m := Memory{
		Total:        total,
		Free:         free,
		Cached:       pages["File-backed pages"] * pageSize,
		Available:    free + (pages["Pages speculative"]+pages["Pages inactive"])*pageSize,
		PressureFree: -1,
	}
	m.Available = min(m.Available, total)
	return m
}

// parseCPUInfo counts physical cores and finds the model name in
// /proc/cpuinfo. cores is 0 when the file has no topology (some ARM boards).
func parseCPUInfo(s string) (model string, cores int) {
	seen := map[string]bool{}
	var physical string
	sc := bufio.NewScanner(strings.NewReader(s))
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		switch k {
		case "model name", "Model":
			if model == "" {
				model = v
			}
		case "physical id":
			physical = v
		case "core id":
			seen[physical+"/"+v] = true
		}
	}
	return model, len(seen)
}

// parseCgroupV2Path returns the unified-hierarchy path from /proc/self/cgroup.
func parseCgroupV2Path(s string) (string, bool) {
	for _, line := range strings.Split(s, "\n") {
		if p, ok := strings.CutPrefix(line, "0::"); ok {
			return p, true
		}
	}
	return "", false
}

// parseCgroupV1MemoryPath returns the memory controller path for cgroup v1.
func parseCgroupV1MemoryPath(s string) (string, bool) {
	for _, line := range strings.Split(s, "\n") {
		parts := strings.SplitN(line, ":", 3)
		if len(parts) != 3 {
			continue
		}
		for _, c := range strings.Split(parts[1], ",") {
			if c == "memory" {
				return parts[2], true
			}
		}
	}
	return "", false
}

// parseLimit parses a cgroup limit file; "max" and absurd values mean none.
func parseLimit(s string) uint64 {
	s = strings.TrimSpace(s)
	if s == "" || s == "max" {
		return 0
	}
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil || v >= 1<<60 {
		return 0
	}
	return v
}
