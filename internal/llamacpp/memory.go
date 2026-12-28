package llamacpp

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// childMemory measures the model processes of the router pid, by model ID
// (the --alias argument): resident RAM plus the GPU memory the kernel
// accounts to them. A model is left out when the result is smaller than its
// own file, which means a driver keeps the weights somewhere unreported.
// Only Linux exposes this; elsewhere the map is empty.
func childMemory(pid int) map[string]uint64 {
	out := map[string]uint64{}
	if pid <= 0 {
		return out
	}
	tasks, _ := filepath.Glob(fmt.Sprintf("/proc/%d/task/*/children", pid))
	for _, t := range tasks {
		b, _ := os.ReadFile(t)
		for _, child := range strings.Fields(string(b)) {
			dir := "/proc/" + child
			cmd, err := os.ReadFile(dir + "/cmdline")
			if err != nil {
				continue
			}
			args := strings.Split(string(cmd), "\x00")
			alias, model := argAfter(args, "--alias"), argAfter(args, "--model")
			fi, err := os.Stat(model)
			if alias == "" || err != nil {
				continue
			}
			status, _ := os.ReadFile(dir + "/status")
			size := rss(string(status))
			fds, _ := filepath.Glob(dir + "/fdinfo/*")
			var infos []string
			for _, f := range fds {
				if b, err := os.ReadFile(f); err == nil && strings.Contains(string(b), "drm-") {
					infos = append(infos, string(b))
				}
			}
			size += drmResident(infos)
			if size >= uint64(fi.Size()) {
				out[alias] = size
			}
		}
	}
	return out
}

func argAfter(args []string, name string) string {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == name {
			return args[i+1]
		}
	}
	return ""
}

func rss(status string) uint64 {
	for _, l := range strings.Split(status, "\n") {
		if v, ok := strings.CutPrefix(l, "VmRSS:"); ok {
			return parseSize(v)
		}
	}
	return 0
}

// drmResident sums the resident GPU memory in fdinfo files. Several file
// descriptors can share one client, which must count once.
func drmResident(infos []string) uint64 {
	clients := map[string]uint64{}
	for i, info := range infos {
		id := "fd" + strconv.Itoa(i)
		var n uint64
		for _, l := range strings.Split(info, "\n") {
			k, v, _ := strings.Cut(l, ":")
			switch {
			case k == "drm-pdev":
				id += v
			case k == "drm-client-id":
				id = "client" + strings.TrimSpace(v)
			case strings.HasPrefix(k, "drm-resident-") && !strings.HasPrefix(k, "drm-resident-stolen-"):
				n += parseSize(v)
			}
		}
		clients[id] = max(clients[id], n)
	}
	var sum uint64
	for _, n := range clients {
		sum += n
	}
	return sum
}

// parseSize reads "123 kB", "123 KiB", "5 MiB" or plain bytes.
func parseSize(s string) uint64 {
	f := strings.Fields(s)
	if len(f) == 0 {
		return 0
	}
	n, err := strconv.ParseUint(f[0], 10, 64)
	if err != nil {
		return 0
	}
	if len(f) > 1 {
		switch f[1] {
		case "kB", "KiB":
			n <<= 10
		case "MiB":
			n <<= 20
		case "GiB":
			n <<= 30
		}
	}
	return n
}
