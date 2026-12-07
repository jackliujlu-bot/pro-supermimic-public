#!/bin/bash
# Stop the background controller: it damps for 1 s, then disables the motors (the robot goes limp:
# hold it, have it on the gantry, or let it lie on the floor first).
cd "$(dirname "$(readlink -f "$0")")"
[ -f show.pid ] || { echo "no show.pid: controller not running"; exit 0; }
P=$(cat show.pid)
if kill -0 $P 2>/dev/null; then
  kill -TERM $P
  for i in $(seq 50); do kill -0 $P 2>/dev/null || break; sleep 0.1; done
  kill -0 $P 2>/dev/null && { echo "still running after 5 s -> kill -9 (motors keep their last command until the drivers time out)"; kill -9 $P; }
fi
rm -f show.pid; echo "controller stopped"
