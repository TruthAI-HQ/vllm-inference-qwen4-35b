#!/bin/bash
# Stops the vLLM engine listening on backend port $1 (18001 = main, 18002 = unc): TERM, wait up to 120 s, then KILL.
port=${1:?usage: stop.sh BACKEND_PORT}
pids=$(pgrep -f "[v]llm serve .* --port $port( |$)")
[ -z "$pids" ] && { echo "no engine on :$port"; exit 0; }
echo "TERM :$port: $pids"; kill -TERM $pids 2>/dev/null
# An exited server stays a zombie until hotplug.py (its parent) reaps it, and kill -0 succeeds on a zombie:
# count only processes that are not in state Z.
alive() { local st; st=$(ps -o stat= -p "$1" 2>/dev/null) || return 1; [[ $st != Z* ]]; }
for _ in $(seq 1 60); do a=""; for q in $pids; do alive $q && a="$a $q"; done; [ -z "$a" ] && break; sleep 2; done
[ -n "$a" ] && { echo "KILL:$a"; kill -KILL $a; sleep 3; }
exit 0
