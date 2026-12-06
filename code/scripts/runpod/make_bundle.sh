#!/usr/bin/env bash
# Builds job.tgz for launch.py / local runs: job/{upstream.tgz,patches/,gen_only.py,overrides.txt,requirements.lock.txt,pod_job.sh}
set -euo pipefail
S=$(cd "$(dirname "$0")/../.." && pwd); OUT=${1:-$PWD/job.tgz}; T=$(mktemp -d); J=$T/job; mkdir -p $J
git clone -q https://github.com/nmndeep/JensUn-Unlearning $T/upstream && git -C $T/upstream checkout -q e080b01
tar czf $J/upstream.tgz -C $T --exclude=.git upstream
cp -r $S/scripts/patches $S/scripts/gen_only.py $S/scripts/runpod/overrides.txt $S/scripts/runpod/pod_job.sh $S/env/requirements.lock.txt $J/
tar czf "$OUT" -C $T job; rm -rf $T; echo "bundle: $OUT"
