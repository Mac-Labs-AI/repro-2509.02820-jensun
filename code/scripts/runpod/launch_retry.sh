#!/usr/bin/env bash
# Retry wrapper: launch.py exits 5 when the community host has no public IP (no direct SSH); the pod is
# terminated and billed to the same ledger, and we try again (max 4 attempts). Any other exit ends the loop.
for i in 1 2 3 4; do python3 "$(dirname "$0")/launch.py" "$@"; rc=$?; echo "attempt $i rc=$rc"; [ $rc = 5 ] || exit $rc; sleep 20; done
