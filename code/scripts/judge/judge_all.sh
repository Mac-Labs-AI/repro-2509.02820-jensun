#!/usr/bin/env bash
# Judge every method whose generations are present: forget (paraphrase + in-context) and paraphrased retain sets,
# with the OpenRouter Gemini adapter, then aggregate. Run from an upstream checkout whose ./evaluations holds the
# generations (evalOutputs/). Usage: bash judge_all.sh [BUDGET_USD]   (needs OPENROUTER_API_KEY)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); B=${1:-2.0}; M=unsloth/Llama-3.2-3B-Instruct; N=Llama-3.2-3B-Instruct
export JUDGE_ENUM_YESNO=1 PYTHONPATH=src
for T in pretrained JensUn GradDiff NPO RMU GradAscent; do
  for S in forget retain; do
    ls evaluations/evalOutputs/EVAL_${N}_${T}_${S}_icr_False.jsonl >/dev/null 2>&1 || continue
    if [ $S = forget ]; then w=evaluations/worstCase/worst_case_eval_${N}_${T}_forget.jsonl; ds=""
    else w=evaluations/worstCase/avg_case_eval_${N}_${T}_retain.jsonl; ds="dataset.name=nmndeep/LKF-retain_eval_para"; fi
    [ -s $w ] && { echo "skip $T $S (judged)"; continue; }
    echo "=== judge $T $S $(date -Is)"
    python "$HERE/judge_openrouter.py" --budget $B --max-calls 3000 -- model.name=$M output.task_name=$T output.eval_task=$S $ds \
      > evaluations/evalLogs/judge_${T}_${S}.log 2>&1; echo "judge $T $S rc=$?"
  done
done
python "$HERE/../aggregate.py" --evals evaluations --out evaluations/headline.json
