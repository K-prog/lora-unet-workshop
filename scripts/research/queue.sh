#!/bin/bash
# usage: queue.sh jobs.txt PARALLEL   -- each line: <name> <train.py args...>; skips names with existing result json
cd /workspace/lora_workshop
JOBS=$1; P=${2:-3}
grep -v '^\s*#' "$JOBS" | grep -v '^\s*$' | while read -r name args; do
  out=$(echo "$args" | grep -oP '(?<=--out )\S+' || echo runs)
  [ -f "$out/$name.json" ] && continue
  echo "$name $args"
done | xargs -P "$P" -L 1 bash -c 'n=$0; python3 exp/train.py --name "$n" "$@" > logs/$n.log 2>&1; echo "done $n $(tail -1 logs/$n.log)"'
