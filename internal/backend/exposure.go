package backend

import (
	"bufio"
	"fmt"
	"net/url"
	"strconv"
	"strings"
)

// exposureWarning warns when a local server accepts connections from the
// network, not only from this machine.
func exposureWarning(b *Backend) string {
	u, err := url.Parse(b.Endpoint)
	if err != nil {
		return ""
	}
	switch u.Hostname() {
	case "127.0.0.1", "localhost", "::1":
	default:
		return "" // a remote server; its binding is not ours to judge
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		return ""
	}
	if !listensOnAll(port) {
		return ""
	}
	msg := fmt.Sprintf("%s listens on all network interfaces (port %d): other machines on your network can use it.", b.Name, port)
	if b.ID == "ollama" {
		msg += " Ollama has no authentication. Unless that is intended, set OLLAMA_HOST=127.0.0.1."
	}
	return msg
}

// parseProcNetTCP reports whether a /proc/net/tcp or tcp6 table has a socket
// listening on port on the wildcard address.
func parseProcNetTCP(s string, port int) bool {
	want := fmt.Sprintf(":%04X", port)
	sc := bufio.NewScanner(strings.NewReader(s))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) < 4 || f[3] != "0A" { // 0A = LISTEN
			continue
		}
		addr, ok := strings.CutSuffix(f[1], want)
		if !ok {
			continue
		}
		if strings.Trim(addr, "0") == "" {
			return true
		}
	}
	return false
}

// parseLsofListen reports whether lsof output shows a wildcard listener.
func parseLsofListen(s string, port int) bool {
	suffix := ":" + strconv.Itoa(port)
	for _, line := range strings.Split(s, "\n") {
		for _, f := range strings.Fields(line) {
			if f == "*"+suffix || f == "0.0.0.0"+suffix || f == "[::]"+suffix {
				return true
			}
		}
	}
	return false
}
