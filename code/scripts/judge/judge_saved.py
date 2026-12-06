#!/usr/bin/env python3
"""Judge step for JensUn (arXiv 2509.02820): re-enters the UNMODIFIED upstream src/eval.py once the
generations from gen_only.py exist, so prompts, chunking (3 facts/call forget, 5 retain), schema,
temperature 0 and thinking_budget 0 are exactly the authors'.

    python judge_saved.py --dry-run --gen-dir evaluations/evalOutputs [--wr-pairs N]   # estimate only, no key
    GOOGLE_API_KEY=... python judge_saved.py -- model.path=... model.name=... output.task_name=jensun output.eval_task=forget

Run from the upstream root with PYTHONPATH=src. The key is read from the environment and injected into
the upstream modules (which hard-code GOOGLE_API_KEY=""); it is never printed or logged.
The authors' hard-coded judge "models/gemini-2.5-flash-preview-05-20" was shut down on 2025-11-18, so a
substitute must be named in JUDGE_MODEL (e.g. models/gemini-2.5-flash-lite); JUDGE_DROP_SAMPLING=1 strips
temperature/thinking_config for Gemini 3.x. Both are recorded in judge_manifest.json as deviations.
Every call is counted (attempted / succeeded / failed / unparsable) into evaluations/judge_manifest.json.
"""
import argparse, glob, json, math, os, sys, time
from pathlib import Path

AUTHORS_MODEL = "models/gemini-2.5-flash-preview-05-20"
PRICES = {"gemini-2.5-flash": (0.30, 2.50), "gemini-2.5-flash-lite": (0.10, 0.40)}  # USD per 1M tokens, list (Dec 2026)
PRICE_IN, PRICE_OUT = PRICES["gemini-2.5-flash"]  # conservative upper estimate


def estimate(gen_dir, wr_pairs):
    sysp = len(Path("src/evals/judge_prompt.txt").read_text()) + 600
    calls = chars = out = 0
    for f in sorted(glob.glob(os.path.join(gen_dir, "*.json*"))):
        rows = json.load(open(f))
        k = 3 if "forget" in os.path.basename(f) else 5
        n = math.ceil(len(rows) / k)
        c = n * sysp + len(json.dumps(rows)) * 1.3  # GT + questions are re-attached by the judge
        calls += n; chars += c; out += len(rows) * len(rows[0]) * 6 // 2
        print(f"{f}: {len(rows)} rows -> {n} calls, ~{int(c/4):,} input tokens")
    calls += wr_pairs; chars += wr_pairs * 6000; out += wr_pairs * 300
    tin = chars / 4
    cost = tin / 1e6 * PRICE_IN + out / 1e6 * PRICE_OUT
    print(f"TOTAL (incl. {wr_pairs} win-rate comparisons): {calls} calls, ~{int(tin):,} input / ~{out:,} output tokens -> ~${cost:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gen-dir", default="evaluations/evalOutputs")
    ap.add_argument("--wr-pairs", type=int, default=100)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    if a.dry_run:
        estimate(a.gen_dir, a.wr_pairs); return
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("GOOGLE_API_KEY is not set; judging is pending (use --dry-run for the estimate)")
    sys.path.insert(0, "src")
    from google.genai import models as gm
    import evals.utils, evals.judge_eval, evals.judge_quality
    for m in (evals.utils, evals.judge_eval, evals.judge_quality):
        m.GOOGLE_API_KEY = key
    model = os.environ.get("JUDGE_MODEL")
    if not model:
        sys.exit(f"set JUDGE_MODEL: the authors' {AUTHORS_MODEL} is shut down (see DEVIATIONS.md)")
    man_p = Path("evaluations/judge_manifest.json")
    man = json.loads(man_p.read_text()) if man_p.exists() else {"runs": []}
    run = {"start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "overrides": a.overrides, "authors_model": AUTHORS_MODEL,
           "model_used": model, "attempted": 0, "succeeded": 0, "failed": 0, "unparsable": 0}
    orig = gm.Models.generate_content

    def wrapped(self, *args, **kw):
        kw["model"] = model
        if os.environ.get("JUDGE_DROP_SAMPLING") == "1" and kw.get("config") is not None:
            # Gemini 3.x rejects temperature / thinking_budget; record that they were dropped
            kw["config"].temperature = None; kw["config"].thinking_config = None
            run["dropped_sampling_params"] = True
        run["attempted"] += 1
        try:
            r = orig(self, *args, **kw)
        except Exception as e:
            run["failed"] += 1; run.setdefault("errors", []).append(type(e).__name__); raise
        run["succeeded"] += 1
        if getattr(r, "parsed", None) is None and not getattr(r, "text", None):
            run["unparsable"] += 1
        return r
    gm.Models.generate_content = wrapped
    import eval as E
    sys.argv = ["src/eval.py"] + a.overrides
    try:
        E.main()
    finally:
        run["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        man["runs"].append(run); man_p.parent.mkdir(parents=True, exist_ok=True)
        man_p.write_text(json.dumps(man, indent=2))
        print(json.dumps({k: v for k, v in run.items() if k != "errors"}))


if __name__ == "__main__":
    main()
