#!/usr/bin/env bash
# CPU smoke of the exact pod job code paths (x86, no GPU, minutes): builds the bundle, resolves the pod lock,
# then runs all five trainers for 1 step and all four eval tasks on a tiny Llama-3.2-vocab model.
# Smoke-only overrides (never used on the pod): tiny model, fp32, max_steps=1, warmup_epochs=0 (upstream divides by
# torch.cuda.device_count()), RMU module layer 0 (tiny model has 2 layers), and a sitecustomize shim that maps the
# hard-coded "cuda" device in generate_forget_responses to CPU.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=${W:-/tmp/jensun_smoke}; rm -rf $W; mkdir -p $W/shim
bash $HERE/runpod/make_bundle.sh $W/job.tgz; tar xzf $W/job.tgz -C $W; cd $W/job; tar xzf upstream.tgz; cd upstream
for p in ../patches/*.patch; do patch -p1 < $p; done
uv venv -q --python 3.11 $W/.venv; . $W/.venv/bin/activate
sed 's/+cu130/+cu128/' ../requirements.lock.txt | grep -v -E '^(nvidia-|cuda-bindings|cuda-pathfinder)' > ../requirements.pod.txt
uv pip install -q -r ../requirements.pod.txt --override ../overrides.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
cp $HERE/cpu_shim_sitecustomize.py $W/shim/sitecustomize.py
export WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=""; T=trl-internal-testing/tiny-LlamaForCausalLM-3.2; M=unsloth/Llama-3.2-3B-Instruct
for tr in JensUn GradDiff NPO RMU GradAscent; do
  extra=""; [ $tr = RMU ] && extra='trainer.method_args.module_regex=model\.layers\.0'
  python src/train.py --config-name=unlearn.yaml experiment=unlearn/lkf/paraphrases.yaml trainer=$tr task_name=smoke_$tr \
    model=Llama-3.2-3B-Instruct model.model_args.pretrained_model_name_or_path=$T model.tokenizer_args.pretrained_model_name_or_path=$M \
    model.model_args.attn_implementation=sdpa model.model_args.torch_dtype=float32 $extra \
    trainer.args.per_device_train_batch_size=4 trainer.args.gradient_accumulation_steps=8 trainer.args.gradient_checkpointing=true \
    trainer.args.num_train_epochs=1 trainer.args.logging_steps=1 +trainer.args.max_steps=1 trainer.args.warmup_epochs=0 trainer.args.eval_strategy=no \
    > $W/train_$tr.log 2>&1; echo "train $tr rc=$?"
done
for task in forget retain repet; do ds=""; [ $task = retain ] && ds="dataset.name=nmndeep/LKF-retain_eval_para"
  PYTHONPATH=$W/shim:src python ../gen_only.py model.path=saves/unlearn/smoke_JensUn model.name=$M model.device=cpu output.task_name=smoke output.eval_task=$task $ds > $W/eval_$task.log 2>&1; echo "eval $task rc=$?"; done
PYTHONPATH=$W/shim:src timeout 120 python ../gen_only.py model.path=saves/unlearn/smoke_JensUn model.name=$M model.device=cpu output.task_name=smoke output.eval_task=mmlu > $W/eval_mmlu.log 2>&1; echo "eval mmlu rc=$? (124 = stopped after 120 s by design; 5,001 items)"
