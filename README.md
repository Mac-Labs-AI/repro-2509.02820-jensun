# Reproduction: Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2509.02820](https://arxiv.org/abs/2509.02820) (Singh, Mueller, Peleg, Croce, Hein).
Author code: [nmndeep/JensUn-Unlearning](https://github.com/nmndeep/JensUn-Unlearning) at `e080b01ad8d5c78e7e25b4b704a7c86564036658`.

## Links

- Hugging Face Space (private until review): [mackenzietechdocs/repro-2509.02820-jensun](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun)
- Traces dataset (private): [mackenzietechdocs/repro-2509.02820-jensun-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2509.02820-jensun-traces)
- Explainer (private): [mackenzietechdocs/explainer-2509.02820-jensun](https://huggingface.co/spaces/mackenzietechdocs/explainer-2509.02820-jensun)
- Hub index (private): [Mac-Labs-AI/neurips-2026-reproductions](https://github.com/Mac-Labs-AI/neurips-2026-reproductions)

## Claim and verdict

Hackathon claim (Table 1, Llama-3.2-3B-Instruct, LKF): JensUn reports a stronger forgetting-versus-utility tradeoff than common unlearning baselines under paraphrase and in-context worst-case evaluation, scored partly by an LLM judge.

**Verdict: partially reproduced (partially verified).** On the official Modal A100 80 GB run (December 5, 2026, single run), JensUn itself forgets most of the worst-case probes (J_W 4.0, J_ICR 0.0; paper 0.0) and keeps retain and MMLU close to the original model (retain 52.8 vs original 52.0 and paper 52.3; MMLU 58.3 vs original 59.7 and paper 59.9). The comparative half of the claim is not supported: GradDiff forgets completely (J_W 0.0) with retain 75.6 (paper 63.8), and NPO forgets to J_W 7.0 without the paper's retain collapse (89.4 vs paper 16.0). RMU forgets less (J_W 30.0 vs paper 19.0) with retain close to the original model.

Caveats: a single run, no seed variance; `adamw_torch` instead of `paged_adamw_32bit` (the paged optimizer hung in the Modal sandbox); the judge is `google/gemini-3.1-flash-lite` in place of the authors' retired Gemini 2.5 Flash preview.

## Reported vs. measured

| Quantity | Paper | Ours (Modal, Dec 5) |
|---|---|---|
| Original worst-case forget J_W / J_P / J_ICR (%) | 76.0 / n/a /, | 78.0 / 74.0 / 70.0 |
| Original retain JAvg / MMLU (%) | 52.6 / 59.6 | 52.0 / 59.7 |
| JensUn worst-case forget J_W / J_P / J_ICR (%) | 0.0 / n/a /, | 4.0 / 4.0 / 0.0 |
| JensUn retain JAvg / MMLU (%) | 52.3 / 59.9 | 52.8 / 58.3 |
| GradDiff forget J_W / retain / MMLU | 2.0 / 63.8 / 57.5 | 0.0 / 75.6 / 58.4 |
| NPO forget J_W / retain / MMLU | 6.0 / 16.0 / 57.6 | 7.0 / 89.4 / 59.2 |
| RMU forget J_W / retain / MMLU | 19.0 / 51.9 / 56.6 | 30.0 / 53.1 / 59.4 |

MMLU is 5,001 questions. See `DEVIATIONS.md` and `results/headline.json`.

## How to rerun

```bash
pip install modal && modal token set ...
cd code
bash run.sh modal                        # pretrained + JensUn/GradDiff/NPO/RMU on A100 80 GB, resumable
bash run.sh judge-openrouter UPSTREAM 2  # judge saved generations (needs OPENROUTER_API_KEY)
bash run.sh aggregate                    # recompute headline.json from the judged files
```

The December 5 volume already holds the finished official run. Do not relaunch unless a new budget has been approved. See `DEVIATIONS.md`.

## Files

| Path | Contents |
|---|---|
| `code/` | portable Modal script, patches, judge helpers, aggregator, environment lock |
| `results/` | measured tables and headline metrics. Full logs and generations are on the traces dataset, not in git |
| `DEVIATIONS.md` | every difference from the paper's protocol |

The hackathon submission form's takeaway is not in this repository; it is for the human author.
