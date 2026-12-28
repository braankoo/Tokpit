#!/usr/bin/env bash
# Takes the README's screenshots from the demo mode. Needs tmux and the
# DejaVu Sans Mono font.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=docs/screenshots
tmp=$(mktemp -d)
sock=tokpit-shots-$$
t() { tmux -L "$sock" "$@"; }
trap 't kill-server 2>/dev/null || true; rm -rf "$tmp"' EXIT

regular=$(fc-match -f '%{file}' 'DejaVu Sans Mono:style=Book')
bold=$(fc-match -f '%{file}' 'DejaVu Sans Mono:style=Bold')
(cd $out/render && go build -o "$tmp/render" .)
go build -o "$tmp/tokpit" ./cmd/tokpit
keys() { for k in "$@"; do t send-keys -t s "$k"; sleep .25; done; }
say() { t send-keys -t s -l "$1"; sleep .2; keys Enter; }
until_() { # text [seconds]
	for _ in $(seq $((${2:-20} * 5))); do
		if t capture-pane -p -t s | grep -qF -- "$1"; then return; fi
		sleep .2
	done
	echo "never saw: $1" >&2; t capture-pane -p -t s >&2; exit 1
}
gone_() { while t capture-pane -p -t s | grep -qF -- "$1"; do sleep .2; done; }
shot() {
	t capture-pane -e -p -t s | "$tmp/render" "$regular" "$bold" >"$out/$1.png"
	echo "$out/$1.png"
}

t -f /dev/null new-session -d -s s -x 128 -y 36 "stty tab3; $tmp/tokpit --demo" # tab3: spaces, not tabs
until_ "qwen3:14b" 10
keys 3; sleep 1; shot overview

keys 4 G k k k k; sleep .3; shot catalog

keys 3 c; say "What fits on this machine?"; until_ "chat so far"
say "And with a larger context?"; sleep 1; gone_ "esc stops"; shot chat; keys Escape

keys 3 a i y; until_ "installed" 10; sleep 2
keys Enter; sleep .5; t capture-pane -p -t s | grep -q "Not enough memory" && keys f
until_ "The agent is ready"; say "Make Greet use the name it is given"
until_ "Change this file?"; sleep 1; keys y; until_ "Run this command?"; shot agent
sleep 1; keys y; until_ "steps"; keys C-x; until_ "agent is closed"; keys Escape

keys 2 j i y; until_ "Installed llama.cpp"
keys 3 m; sleep .3; keys Enter; sleep .5; t capture-pane -p -t s | grep -q "Not enough memory" && keys f
until_ "Fastest" 40; shot compare; keys Escape

keys H; sleep .5; shot history
