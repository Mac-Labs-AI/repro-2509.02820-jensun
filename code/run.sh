#!/usr/bin/env bash
# Reproduction of arXiv 2509.02820 (JensUn), Llama-3.2-3B-Instruct on the LKF benchmark.
# Usage: bash run.sh [modal|check|bundle|cloud|local|judge|judge-openrouter|aggregate]
#   modal : the run reported here: pretrained + JensUn/GradDiff/NPO/RMU on Modal A100 80 GB (modal_app.py), then the
#           generations are copied to ./modal_out; judge with: bash run.sh judge-openrouter <dir with evaluations/> 3
#   check : read-only RunPod checks (needs RUNPOD_API_KEY in env or --env-file); creates nothing
#   cloud : one RunPod GPU pod, hard USD budget stop, results rsynced back, pod terminated and verified
#   local : run scripts/runpod/pod_job.sh on this machine (one >=80 GB GPU, x86, CUDA >= 12.8)
#   judge : LLM-judge the saved generations with Google directly (needs GOOGLE_API_KEY and JUDGE_MODEL; see DEVIATIONS.md)
#   judge-openrouter [UPSTREAM_DIR] [BUDGET] : the judge we used (gemini-3.1-flash-lite via OpenRouter; needs OPENROUTER_API_KEY);
#            run on an upstream checkout whose evaluations/evalOutputs holds the generations
#   aggregate : recompute results/judged/headline.json from the judged files in results/judged (no GPU, no API)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
case "${1:-check}" in
  modal) cd "$HERE" && modal run --detach modal_app.py && mkdir -p modal_out && modal volume get --force jensun-repro-2509-02820 /evaluations ./modal_out ;;
  check) python3 "$HERE/scripts/runpod/launch.py" --check "${@:2}" ;;
  cloud) [ -f job.tgz ] || bash "$HERE/scripts/runpod/make_bundle.sh" "$PWD/job.tgz"
         python3 "$HERE/scripts/runpod/launch.py" --bundle job.tgz --job 'bash job/pod_job.sh' --max-usd 9.0 --max-hours 4 "${@:2}" ;;
  bundle) bash "$HERE/scripts/runpod/make_bundle.sh" "${2:-$PWD/job.tgz}" ;;
  local) bash "$HERE/scripts/runpod/make_bundle.sh" /tmp/job.tgz && mkdir -p /workspace && tar xzf /tmp/job.tgz -C /workspace && bash /workspace/job/pod_job.sh ;;
  judge) python3 "$HERE/scripts/judge/judge_saved.py" "${@:2}" ;;
  judge-openrouter) (cd "${2:?upstream checkout}" && bash "$HERE/scripts/judge/judge_all.sh" "${3:-2.0}") ;;
  aggregate) python3 "$HERE/scripts/aggregate.py" --evals "$HERE/results/judged" --out "$HERE/results/judged/headline.json" ;;
  *) echo "usage: $0 [check|bundle|cloud|local|judge|judge-openrouter|aggregate]"; exit 2 ;;
esac
