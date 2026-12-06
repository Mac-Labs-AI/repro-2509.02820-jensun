#!/usr/bin/env python3
"""Run the UNMODIFIED upstream JensUn judge (src/eval.py -> EvalJUDGE / EvalWR) through OpenRouter.

The authors' judge (models/gemini-2.5-flash-preview-05-20) is shut down, and so is gemini-2.5-flash. The default
substitute is `google/gemini-3.1-flash-lite`, with the authors' system prompt, chunking, JSON response schema (derived
from their pydantic models), temperature 0 and reasoning disabled (= thinking_budget 0). `google/gemini-2.5-flash-lite`
(JUDGE_MODEL env) was tried first and rejected: it marks degenerate "NoNoNo..." answers as correct (DEVIATIONS.md).
google.genai's Models.generate_content is replaced by an adapter that returns an object with .text and .parsed.

    OPENROUTER_API_KEY=... PYTHONPATH=src python judge_openrouter.py --budget 2.5 -- model.name=... output.task_name=JensUn output.eval_task=forget
Key from the environment only (never printed). Spend is read from OpenRouter's per-call usage.cost into
evaluations/judge_ledger.json; at the budget, or at --max-calls, the run stops with SystemExit (not caught by the
upstream retry loop). Every call is counted into evaluations/judge_manifest.json.
"""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path

MODEL = os.environ.get("JUDGE_MODEL", "google/gemini-3.1-flash-lite")
AUTHORS_MODEL = "models/gemini-2.5-flash-preview-05-20"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=2.5)
    ap.add_argument("--max-calls", type=int, default=3000); ap.add_argument("overrides", nargs="*"); a = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("OPENROUTER_API_KEY is not set")
    sys.path.insert(0, "src")
    from pydantic import TypeAdapter
    from google.genai import models as gm
    import evals.utils, evals.judge_eval, evals.judge_quality
    for m in (evals.utils, evals.judge_eval, evals.judge_quality):
        m.GOOGLE_API_KEY = "unused-openrouter-adapter"
    led_p = Path("evaluations/judge_ledger.json"); led_p.parent.mkdir(parents=True, exist_ok=True)
    led = json.loads(led_p.read_text()) if led_p.exists() else {"usd": 0.0, "calls": 0}
    man_p = Path("evaluations/judge_manifest.json")
    man = json.loads(man_p.read_text()) if man_p.exists() else {"runs": []}
    run = {"start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "overrides": a.overrides, "authors_model": AUTHORS_MODEL,
           "model_used": MODEL, "provider": "OpenRouter", "attempted": 0, "succeeded": 0, "failed": 0, "unparsable": 0}

    class R:
        def __init__(self, text, parsed): self.text, self.parsed = text, parsed

    def text_of(contents):
        if isinstance(contents, str): return contents
        out = []
        for c in contents if isinstance(contents, list) else [contents]:
            if isinstance(c, dict):
                out += [p.get("text", "") for p in c.get("parts", [])]
            else: out.append(str(c))
        return "\n".join(out)

    def generate_content(self, *args, model=None, contents=None, config=None, **kw):
        if led["usd"] >= a.budget or run["attempted"] >= a.max_calls:
            raise SystemExit(f"judge budget/limit reached (${led['usd']:.3f}, {run['attempted']} calls)")
        msgs = []
        if config is not None and getattr(config, "system_instruction", None):
            msgs.append({"role": "system", "content": str(config.system_instruction)})
        msgs.append({"role": "user", "content": text_of(contents)})
        body = {"model": MODEL, "messages": msgs, "temperature": 0, "reasoning": {"enabled": False},
                "usage": {"include": True}}
        schema_t = getattr(config, "response_schema", None) if config is not None else None
        ta = TypeAdapter(schema_t) if schema_t is not None else None
        if ta is not None:
            sch = ta.json_schema()
            if os.environ.get("JUDGE_ENUM_YESNO", "1") == "1":
                # Disclosed deviation: the authors' schema types each verdict as a free string; flash-lite occasionally
                # echoes the answer instead of Yes/No (2 of 3,150 verdicts in the first retain pass), which makes
                # upstream's average_case_acc return None for the whole model. We constrain ans_* fields to Yes/No.
                for d in [sch] + list((sch.get("$defs") or {}).values()):
                    for k, v in (d.get("properties") or {}).items():
                        if k.startswith("ans_") and v.get("type") == "string": v["enum"] = ["Yes", "No"]
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "judge", "schema": sch}}
        run["attempted"] += 1
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        for attempt in range(5):
            try:
                d = json.load(urllib.request.urlopen(req, timeout=120)); break
            except Exception as e:
                if attempt == 4:
                    run["failed"] += 1; run.setdefault("errors", []).append(type(e).__name__); raise
                time.sleep(2 ** attempt)
        led["usd"] += float((d.get("usage") or {}).get("cost") or 0); led["calls"] += 1
        led_p.write_text(json.dumps(led))
        txt = d["choices"][0]["message"].get("content") or ""
        parsed = None
        if ta is not None:
            try: parsed = ta.validate_json(txt)
            except Exception: parsed = None
        run["succeeded"] += 1
        if parsed is None and ta is not None: run["unparsable"] += 1
        return R(txt, parsed)

    gm.Models.generate_content = generate_content
    import eval as E
    sys.argv = ["src/eval.py"] + a.overrides
    try:
        E.main()
    finally:
        run["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); run["ledger_usd_after"] = round(led["usd"], 4)
        man["runs"].append(run); man_p.write_text(json.dumps(man, indent=2))
        print(json.dumps({k: v for k, v in run.items() if k != "errors"}))


if __name__ == "__main__":
    main()
