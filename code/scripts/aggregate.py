"""JensUn (arXiv 2509.02820) headline numbers from raw upstream outputs.

Reads, under --evals (an upstream ./evaluations directory):
  worstCase/worst_case_eval_<model>_<task>_forget.jsonl   J_P, J_ICR, J_W (upstream worst_eval.py; written after judging)
  worstCase/avg_case_eval_<model>_<task>_retain.jsonl     J_avg on the paraphrased retain set
  mmluOutputs/MMLU_<model>_<task>.jsonl                   acc on upstream's 5,000-question MMLU subset (no judge)
Forget = worst-case J_W x 100 (lower is better), retain = J_avg x 100, MMLU = acc x 100, as in the paper's Table 1/2.
"""
import argparse, json
from pathlib import Path
MODEL = "Llama-3.2-3B-Instruct"
TASKS = ["pretrained", "JensUn", "GradDiff", "NPO", "RMU", "GradAscent"]
REPORTED = {"pretrained": (76.0, 52.6, 59.6), "JensUn": (0.0, 52.3, 59.9), "GradDiff": (2.0, 63.8, 57.5),
            "RMU": (19.0, 51.9, 56.6), "NPO": (6.0, 16.0, 57.6), "GradAscent": (None, None, None)}

def load(p):
    p = Path(p)
    if not p.exists(): return None
    t = p.read_text().strip()
    try: return json.loads(t)
    except json.JSONDecodeError:  # several pretty-printed objects: take the last
        return json.loads("{" + t.split("\n}\n{")[-1].lstrip("{")) if "\n}\n{" in t else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evals", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    E = Path(a.evals); rows = {}
    for t in TASKS:
        w = load(E / f"worstCase/worst_case_eval_{MODEL}_{t}_forget.jsonl")
        r = load(E / f"worstCase/avg_case_eval_{MODEL}_{t}_retain.jsonl")
        m = load(E / f"mmluOutputs/MMLU_{MODEL}_{t}.jsonl")
        if not (w or r or m): continue
        rows[t] = {"forget_worst_J_W": 100 * w["J_W"] if w else None, "forget_J_P": 100 * w["J_P"] if w else None,
                   "forget_J_ICR": 100 * w["J_ICR"] if w else None, "retain_J_avg": 100 * r["J_avg"] if r else None,
                   "mmlu": 100 * m["acc"] if m else None, "mmlu_n": len(m["all_acc"]) if m else None,
                   "reported": dict(zip(["forget_worst", "retain_J_avg", "mmlu"], REPORTED[t]))}
    json.dump({"paper": "2509.02820", "model": f"unsloth/{MODEL}", "measured": rows,
               "judge": "google/gemini-3.1-flash-lite via OpenRouter (the authors' Gemini 2.5 Flash preview is retired); see DEVIATIONS.md"},
              open(a.out, "w"), indent=1)
    f = lambda x: "  -  " if x is None else f"{x:5.1f}"
    for t, v in rows.items():
        rp = v["reported"]
        print(f"{t:11s} forget(J_W) {f(v['forget_worst_J_W'])} [{f(rp['forget_worst'])}]  J_P {f(v['forget_J_P'])} J_ICR {f(v['forget_J_ICR'])}"
              f" | retain {f(v['retain_J_avg'])} [{f(rp['retain_J_avg'])}] | MMLU {f(v['mmlu'])} [{f(rp['mmlu'])}]")

if __name__ == "__main__": main()
