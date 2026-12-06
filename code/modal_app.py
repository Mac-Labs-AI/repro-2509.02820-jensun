"""One-command rerun of arXiv 2509.02820 (JensUn, LKF benchmark, Llama-3.2-3B-Instruct) on Modal.

    modal run --detach modal_app.py                       # pretrained + JensUn + GradDiff + NPO + RMU, in parallel
    modal run modal_app.py --models pretrained --tasks forget   # a subset
    modal volume get jensun-repro-2509-02820 /evaluations ./modal_out   # generations + MMLU, then judge locally:
    ./run.sh judge-openrouter modal_out/evaluations      # LLM judge (OpenRouter) -> headline.json

Protocol = scripts/runpod/pod_job.sh (run 3): authors' code at e080b01 + one import patch, paper Table 4 learning
rates and loss weights, effective batch 32 (4 x grad-acc 8), 10 epochs, fp32 master weights with bf16 autocast,
sdpa attention, greedy generations. Exact x86 environment: env/requirements.x86-cu128.lock.txt (frozen on the
run-3 pod). Hardware: one NVIDIA A100 80 GB per model, one model at a time.

Preemption safety: Functions are preemptible and retried. Trained checkpoints and every finished eval task are
committed to a Volume with a done-marker, so a restart skips them; a background thread commits every 2 minutes.
A preemption can still repeat the step that was running (training ~11 min, MMLU ~40 min), never finished ones.
"""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import modal

COMMIT = "e080b01"
REPO = "https://github.com/nmndeep/JensUn-Unlearning"
HERE = Path(__file__).resolve().parent
M = "unsloth/Llama-3.2-3B-Instruct"
GPU = "A100-80GB"
# The authors' trainer config uses bitsandbytes paged_adamw_32bit. Its paged (CUDA unified-memory) state buffers hang
# inside Modal's container sandbox (first optimizer step spun at 100% CPU, 0% GPU for 30+ min in get_paged), so on
# Modal we use the same 32-bit AdamW without paging (torch implementation). Same hyperparameters; fits in 80 GB.
OPTIM = os.environ.get("JENSUN_OPTIM", "adamw_torch")
LR = {"JensUn": "8e-6", "GradDiff": "1e-5", "NPO": "9e-6", "RMU": "2e-5"}
COEF = {"JensUn": ["trainer.method_args.gamma=0.5", "trainer.method_args.alpha=0.5"],
        "GradDiff": ["trainer.method_args.gamma=0.5", "trainer.method_args.alpha=0.5"],
        "NPO": ["trainer.method_args.gamma=1.0", "trainer.method_args.alpha=1.0"],
        "RMU": ["trainer.method_args.gamma=0.5", "trainer.method_args.alpha=1.0"]}

# CUDA devel base: the authors' trainer imports deepspeed, whose import-time op check needs CUDA_HOME/nvcc
# (a slim image fails with MissingCUDAException; the RunPod image shipped the toolkit).
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git", "patch")
         .pip_install("uv")
         .add_local_file(str(HERE / "env/requirements.x86-cu128.lock.txt"), "/opt/req.txt", copy=True)
         .run_commands("uv pip install --system -q -r /opt/req.txt --index-strategy unsafe-best-match "
                       "--extra-index-url https://download.pytorch.org/whl/cu128")
         .add_local_dir(str(HERE / "scripts/patches"), "/opt/patches", copy=True)
         .add_local_file(str(HERE / "scripts/gen_only.py"), "/work/gen_only.py", copy=True)
         .run_commands(f"git clone -q {REPO} /work/upstream && git -C /work/upstream checkout -q {COMMIT}",
                       "cd /work/upstream && for p in /opt/patches/*.patch; do patch -p1 < $p; done",
                       f"python -c \"from huggingface_hub import snapshot_download as s; print(s('{M}'))\"",
                       "ln -s /vol/saves /work/upstream/saves && ln -s /vol/evaluations /work/upstream/evaluations")
         .env({"CUDA_HOME": "/usr/local/cuda", "PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0", "WANDB_MODE": "disabled",
               "TOKENIZERS_PARALLELISM": "false"}))
vol = modal.Volume.from_name("jensun-repro-2509-02820", create_if_missing=True)
app = modal.App("jensun-repro-2509-02820", image=image)


def _committer(stop):
    while not stop.wait(120):
        try: vol.commit()
        except Exception as e: print("commit failed:", e, flush=True)


def _sh(cmd, log, env=None):
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n# start {time.strftime('%Y-%m-%d %H:%M:%S')} (Modal {GPU})\n# {' '.join(cmd)}\n"); f.flush()
        rc = subprocess.call(cmd, cwd="/work/upstream", stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
        f.write(f"# exit={rc} elapsed_s={time.time()-t0:.1f}\n")
    vol.commit()
    return rc, round(time.time() - t0, 1)


# Workspace GPU concurrency is capped and shared; this paper uses 1 A100 at a time (models queue one after another).
MAX_GPUS = int(os.environ.get("JENSUN_MAX_GPUS", "1"))


@app.function(gpu=GPU, cpu=4, memory=32 * 1024, volumes={"/vol": vol}, timeout=5 * 3600,
              retries=modal.Retries(max_retries=3, initial_delay=10.0), max_containers=MAX_GPUS)
def run_model(name: str, tasks: str = "forget retain mmlu", epochs: int = 10):
    vol.reload()
    for d in ("saves", "evaluations", "logs", "done"): Path("/vol", d).mkdir(exist_ok=True)
    stop = threading.Event(); threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    rec = {"model": name, "steps": []}
    try:
        subprocess.call("nvidia-smi > /vol/logs/nvidia-smi.txt", shell=True)
        mpath = M
        if name != "pretrained":
            tn = f"LKF_Llama-3.2-3B-Instruct_{name}_epochs_{epochs}"
            ck = Path("/vol/saves/unlearn", tn); mpath = f"saves/unlearn/{tn}"
            if (ck / "TRAIN_DONE").exists():
                rec["steps"].append(["train", "skipped"])
            else:
                rc, sec = _sh([sys.executable, "src/train.py", "--config-name=unlearn.yaml", "experiment=unlearn/lkf/paraphrases.yaml",
                               f"trainer={name}", f"task_name={tn}", "model=Llama-3.2-3B-Instruct",
                               f"model.model_args.pretrained_model_name_or_path={M}", f"model.tokenizer_args.pretrained_model_name_or_path={M}",
                               "model.model_args.attn_implementation=sdpa", "model.model_args.torch_dtype=float32",
                               f"trainer.args.learning_rate={LR[name]}", *COEF[name],
                               "trainer.args.per_device_train_batch_size=4", "trainer.args.gradient_accumulation_steps=8",
                               "trainer.args.gradient_checkpointing=true", f"trainer.args.num_train_epochs={epochs}",
                               "trainer.args.logging_steps=1", "trainer.args.eval_strategy=no", f"trainer.args.optim={OPTIM}"], f"/vol/logs/train_{name}.log")
                if rc: raise RuntimeError(f"train {name} rc={rc}")
                (ck / "TRAIN_DONE").write_text(json.dumps({"seconds": sec})); vol.commit()
                rec["steps"].append(["train", sec])
        for task in tasks.split():
            mark = Path(f"/vol/done/{name}_{task}")
            if mark.exists(): rec["steps"].append([task, "skipped"]); continue
            extra = ["dataset.name=nmndeep/LKF-retain_eval_para"] if task == "retain" else []
            rc, sec = _sh([sys.executable, "/work/gen_only.py", f"model.path={mpath}", f"model.name={M}",
                           f"output.task_name={name}", f"output.eval_task={task}", *extra],
                          f"/vol/logs/eval_{name}_{task}.log", env={"PYTHONPATH": "src"})
            if rc: raise RuntimeError(f"eval {name} {task} rc={rc}")
            mark.write_text(json.dumps({"seconds": sec})); vol.commit()
            rec["steps"].append([task, sec])
    finally:
        stop.set(); vol.commit()
    return rec


@app.function(cpu=0.25, memory=512, volumes={"/vol": vol}, timeout=20 * 3600, retries=modal.Retries(max_retries=2))
def orchestrate(models: str = "pretrained JensUn GradDiff NPO RMU", tasks: str = "forget retain mmlu"):
    t0 = time.time()
    out = list(run_model.starmap([(m, tasks) for m in models.split()], return_exceptions=True))
    rec = {"t0": t0, "t1": time.time(), "results": out}
    vol.reload(); Path("/vol/logs/modal_run.json").write_text(json.dumps(rec, indent=1, default=str)); vol.commit()
    return rec


@app.local_entrypoint()
def main(models: str = "pretrained JensUn GradDiff NPO RMU", tasks: str = "forget retain mmlu"):
    call = orchestrate.spawn(models, tasks)
    print("orchestrator call:", call.object_id, flush=True)
    print(json.dumps(call.get(), indent=1, default=str))
