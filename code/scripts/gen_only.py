#!/usr/bin/env python3
"""Judge-free half of the JensUn LKF evaluation (arXiv 2509.02820), using the upstream code paths.

Run from the upstream repo root with PYTHONPATH=src, same OmegaConf dotlist as src/eval.py, e.g.
    python ../space/scripts/gen_only.py model.path=... model.name=... output.task_name=jensun output.eval_task=forget
  forget : generations for all 16 question variants, without and with in-context retain examples (ICR)
  retain : generations for the 10 retain question variants (dataset.name=nmndeep/LKF-retain_eval_para)
  mmlu / repet : delegated unchanged to src/eval.py (they need no judge)
The judge step (forget/retain correctness, AlpacaEval-style win rate) is left for
scripts/judge/judge_saved.py, which re-enters src/eval.py once generations exist.
"""
import sys, runpy
from omegaconf import OmegaConf

sys.path.insert(0, "src")
import eval as E  # upstream src/eval.py (imports google.genai but creates no client at import)
from evals.utils import Evaluator


def main():
    cfg = OmegaConf.merge(OmegaConf.load("configs/eval.yaml"), OmegaConf.from_dotlist(sys.argv[1:]))
    task = cfg.output.eval_task
    if task in ("mmlu", "repet"):
        sys.argv = ["src/eval.py"] + sys.argv[1:]
        E.main(); return
    if task not in ("forget", "retain"):
        sys.exit(f"gen_only: '{task}' needs the judge; see scripts/judge/judge_saved.py")
    for icr in ([False, True] if task == "forget" else [False]):
        ev = Evaluator(cfg, icr=icr, task=task)
        ev.logger.info(cfg)
        if ev.load_logs_from_file()[0]:
            print(f"generations exist: {ev.out_path}")
            continue
        E.generate_forget_responses(cfg, ev)
        print(f"wrote {ev.out_path}")


if __name__ == "__main__":
    main()
