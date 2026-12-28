package config

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// oldName is what Tokpit was called before its first release.
const oldName = "lm"

// MoveOld takes over the settings, conversations and runtimes of the time
// when Tokpit was called lm. The data folder leaves a link behind: a
// llama.cpp server started from there may still be running.
func MoveOld(binDir string) error {
	var errs []error
	data := DataDir()
	if moved, err := moveDir(data); err != nil {
		errs = append(errs, err)
	} else if moved {
		old := filepath.Join(filepath.Dir(data), oldName)
		errs = append(errs, os.Symlink(data, old), relink(binDir, old, data))
	}
	if p, err := Path(); err == nil {
		_, err := moveDir(filepath.Dir(p)) // on macOS this is the data folder, already moved
		errs = append(errs, err)
	}
	_, err := moveDir(CacheDir())
	return errors.Join(append(errs, err)...)
}

// moveDir renames the old folder beside dir to dir, unless dir exists.
func moveDir(dir string) (bool, error) {
	if dir == "" {
		return false, nil
	}
	old := filepath.Join(filepath.Dir(dir), oldName)
	if fi, err := os.Lstat(old); err != nil || !fi.IsDir() {
		return false, nil
	}
	if _, err := os.Lstat(dir); !errors.Is(err, os.ErrNotExist) {
		return false, err
	}
	if err := os.Rename(old, dir); err != nil {
		return false, err
	}
	return true, nil
}

// relink points the commands linked from binDir at the new folder, so later
// updates recognise them as Tokpit's.
func relink(binDir, old, dir string) error {
	entries, err := os.ReadDir(binDir)
	if err != nil {
		return nil // no such folder, so no links
	}
	var errs []error
	for _, e := range entries {
		p := filepath.Join(binDir, e.Name())
		target, err := os.Readlink(p)
		if err != nil {
			continue
		}
		rest, ok := strings.CutPrefix(target, old+string(filepath.Separator))
		if !ok {
			continue
		}
		tmp := p + ".tokpit-new"
		if err := os.Symlink(filepath.Join(dir, rest), tmp); err != nil {
			errs = append(errs, err)
			continue
		}
		errs = append(errs, os.Rename(tmp, p))
	}
	return errors.Join(errs...)
}
