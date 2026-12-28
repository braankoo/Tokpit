package backend

import "os"

func listensOnAll(port int) bool {
	for _, f := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		if b, err := os.ReadFile(f); err == nil && parseProcNetTCP(string(b), port) {
			return true
		}
	}
	return false
}
