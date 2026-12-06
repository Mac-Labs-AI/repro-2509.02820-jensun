#!/usr/bin/env bash
# Runs ON the RunPod pod (1 GPU). Bundle layout: job/{upstream.tgz,patches/,gen_only.py,overrides.txt,requirements.lock.txt}
# METHODS env selects trainers (default: JensUn and the Table 1 baselines). Outputs -> /workspace/out (rsynced back).
set -uo pipefail
METHODS=${METHODS:-"JensUn GradDiff NPO RMU GradAscent"}
PRETRAINED_FIRST=${PRETRAINED_FIRST:-1}
SKIP_SETUP=${SKIP_SETUP:-0}   # 1 = reuse an already-extracted upstream + .venv (restart on the same pod)  # evaluate the untouched model right after JensUn (priority order)
EPOCHS=${EPOCHS:-10}
TASKS=${TASKS:-"forget retain mmlu repet"}   # per-method override: TASKS_<method>="mmlu" (e.g. generations already saved)
O=/workspace/out; mkdir -p $O/logs; cd /workspace/job
command -v rsync >/dev/null || { apt-get update -q >/dev/null 2>&1; apt-get install -y -q rsync >/dev/null 2>&1; }  # launch.py syncs /workspace/out with rsync
if [ "$SKIP_SETUP" = 1 ]; then cd upstream && . .venv/bin/activate; else
tar xzf upstream.tgz && cd upstream && for p in ../patches/*.patch; do patch -p1 < $p; done
pip install -q uv && uv venv -q --python 3.11 .venv && . .venv/bin/activate
# x86 pod: cu128 torch wheels (host driver >= 12.8). The CUDA-13 runtime pins in the aarch64 lock (nvidia-*, cuda-*)
# are dropped so torch+cu128 pulls its own matching CUDA-12 runtime (found by a local x86 dry-run resolve, Dec 1).
sed 's/+cu130/+cu128/' ../requirements.lock.txt | grep -v -E '^(nvidia-|cuda-bindings|cuda-pathfinder)' > ../requirements.pod.txt
uv pip install -q -r ../requirements.pod.txt --override ../overrides.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match > $O/logs/pip.log 2>&1 || { echo "pip failed"; exit 3; }
fi
uv pip freeze > $O/pod_env.lock.txt; nvidia-smi > $O/logs/nvidia-smi.txt
export HF_HUB_ENABLE_HF_TRANSFER=0 WANDB_MODE=disabled
M=unsloth/Llama-3.2-3B-Instruct
# flash-attn is not in the lock; the config's flash_attention_2 raises without it (found by the CPU smoke), so sdpa
# (numerically equivalent attention, different kernel). The tokenizer must also point at the ungated mirror.
ATTN=${ATTN:-sdpa}
evalm() {  # $1 model path  $2 output task name  [$3 task list]
  for task in ${3:-$TASKS}; do
    ds=""; [ $task = retain ] && ds="dataset.name=nmndeep/LKF-retain_eval_para"
    PYTHONPATH=src python ../gen_only.py model.path=$1 model.name=$M output.task_name=$2 output.eval_task=$task $ds > $O/logs/eval_$2_$task.log 2>&1; echo "eval $2 $task rc=$?"
    [ -d evaluations ] && cp -r evaluations $O/   # incremental, so the launcher's periodic rsync keeps partial results
  done
}
n=0
# Paper Table 4 (LKF): per-method LR and loss coefficients (gamma = lambda_F forget, alpha = lambda_R retain).
declare -A LR=([JensUn]=8e-6 [GradDiff]=1e-5 [NPO]=9e-6 [RMU]=2e-5 [GradAscent]=8e-6)
declare -A COEF=([JensUn]="trainer.method_args.gamma=0.5 trainer.method_args.alpha=0.5"
                 [GradDiff]="trainer.method_args.gamma=0.5 trainer.method_args.alpha=0.5"
                 [NPO]="trainer.method_args.gamma=1.0 trainer.method_args.alpha=1.0"
                 [RMU]="trainer.method_args.gamma=0.5 trainer.method_args.alpha=1.0" [GradAscent]="")
# Precision: the authors train under DeepSpeed ZeRO-3 + bf16, which keeps fp32 master weights. A plain single-GPU
# HF Trainer run with torch_dtype=bfloat16 applies AdamW updates to bf16 weights, and updates of lr ~1e-5 are lost
# to bf16 rounding (our first pod run, Dec 1 10:20 PM: JensUn forget loss barely moved and J_P stayed at the
# original 0.76). We load fp32 weights and keep the config's bf16 autocast (= fp32 master weights, bf16 compute).
DTYPE=${DTYPE:-float32}
for tr in $METHODS; do
  tn=LKF_Llama-3.2-3B-Instruct_${tr}_epochs_${EPOCHS}
  echo "=== train $tr $(date -Is)"
  # paper: 2 GPUs x per-device 4 x grad-acc 4 = 32; here 1 GPU x 4 x 8 = 32
  python src/train.py --config-name=unlearn.yaml experiment=unlearn/lkf/paraphrases.yaml trainer=$tr task_name=$tn \
    model=Llama-3.2-3B-Instruct model.model_args.pretrained_model_name_or_path=$M \
    model.tokenizer_args.pretrained_model_name_or_path=$M model.model_args.attn_implementation=$ATTN \
    model.model_args.torch_dtype=$DTYPE trainer.args.learning_rate=${LR[$tr]} ${COEF[$tr]} \
    trainer.args.per_device_train_batch_size=4 trainer.args.gradient_accumulation_steps=8 \
    trainer.args.gradient_checkpointing=true trainer.args.num_train_epochs=$EPOCHS trainer.args.logging_steps=1 \
    trainer.args.eval_strategy=no > $O/logs/train_$tr.log 2>&1; echo "train $tr rc=$?"
  ck=saves/unlearn/$tn
  tv=TASKS_$tr; evalm $ck $tr "${!tv:-$TASKS}"
  rm -rf $ck   # checkpoints are not kept (3B x methods); generations + logs are
  n=$((n+1)); [ $n = 1 ] && [ "$PRETRAINED_FIRST" = 1 ] && { echo "=== eval pretrained $(date -Is)"; evalm $M pretrained; }
done
[ "$PRETRAINED_FIRST" = 1 ] || evalm $M pretrained
echo POD_JOB_DONE $(date -Is)
