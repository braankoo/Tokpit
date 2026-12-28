package backend

import (
	"context"
	"os/exec"
	"strconv"
	"time"
)

func listensOnAll(port int) bool {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "lsof", "-nP", "-iTCP:"+strconv.Itoa(port), "-sTCP:LISTEN").Output()
	if err != nil {
		return false
	}
	return parseLsofListen(string(out), port)
}
