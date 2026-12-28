//go:build linux || darwin

package sysinfo

import (
	"path/filepath"

	"golang.org/x/sys/unix"
)

// FreeDisk returns the free space available to unprivileged users on the
// filesystem holding path. If path is missing or unreadable (model folders
// often belong to a service user) the nearest readable ancestor is used, and
// returned as checked.
func FreeDisk(path string) (free uint64, checked string, err error) {
	p := filepath.Clean(path)
	for {
		var st unix.Statfs_t
		if err = unix.Statfs(p, &st); err == nil {
			return uint64(st.Bavail) * uint64(st.Bsize), p, nil
		}
		parent := filepath.Dir(p)
		if parent == p {
			return 0, p, err
		}
		p = parent
	}
}
