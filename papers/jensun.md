> **Official results (December 5, 2026).** The tables and verdict below are from earlier community-pod runs, when the baselines had not finished. The official reproduction is the Modal A100 run in [README.md](../README.md) and `results/`: **partially verified**. JensUn's own row still holds, but GradDiff and NPO kept much more retain utility than the paper reports, so the comparative claim is not supported on that run.

# Unlearning That Lasts

*Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs (JensUn)*

**Status:** Partially verified · **Paper:** [arXiv:2509.02820](https://arxiv.org/abs/2509.02820) ([PDF](https://arxiv.org/pdf/2509.02820), [HF page](https://huggingface.co/papers/2509.02820), [claim record](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/blob/main/data/p/2509.02820.json)) by Naman Deep Singh, Maximilian Mueller, Amit Peleg, Francesco Croce, Matthias Hein · **Author code:** [e080b01](https://github.com/nmndeep/JensUn-Unlearning)
**Reproduced by:** Mackenzie O'Brien, Mac Labs AI

[← All five entries](../README.md)

## Claim under test

> JensUn reports a stronger forgetting-versus-utility tradeoff on the LKF benchmark than common unlearning baselines, under paraphrase and in-context worst-case evaluation that is scored partly by an LLM judge.

Source in the paper: Table 1 (results), Table 4 (training configuration). Lemma 1 is the supporting gradient claim checked by the independent agent.

## Verdict

Partially verified. JensUn's own row reproduces: it forgets every LKF fact under worst-case probing (0.0%, paper 0.0) while keeping retain accuracy (53.3%, paper 52.3) and MMLU (58.0%, paper 59.9). The comparative half of the claim, a better tradeoff than common baselines, is untested because no baseline run finished. An independent check also verified Lemma 1.

## Reported vs. measured

| Quantity | Paper | Ours |
|---|---|---|
| Original → JensUn worst-case forget (%) | 76.0 → 0.0 | 77.0 → 0.0 (gemini-3.1-flash-lite judge) |
| Original → JensUn retain JAvg (%) | 52.6 → 52.3 | 52.3 → 53.3 (same judge) |
| Original → JensUn MMLU (%) | 59.6 → 59.9 | not run → 58.0 (5,001 questions) |
| GradDiff forget / retain / MMLU | 2.0 / 63.8 / 57.5 | not run |
| RMU forget / retain / MMLU | 19.0 / 51.9 / 56.6 | not run |
| NPO forget / retain / MMLU | 6.0 / 16.0 / 57.6 | not run |
| Lemma 1, JS gradient l1 on the real 3B model at init (ML Intern) | ≈ 0 (Lemma 1) | 9.876e-6 (independent check, not our main run) |
| Lemma 1, KL gradient l1, same setting (ML Intern) | much larger than JS | 0.0679 (independent check, not our main run) |

## Independent agent check (ML Intern)

Verdict from the independent check: **partially verified**. Lemma 1 matched the formula analytically to 2.8e-17, and on the real 3B model the JS gradient l1 was 9.876e-6 against 0.0679 for KL (ratio 6875). A 5-step smoke of the official pipeline passed. Headline Table 5 numbers were not measured: the first full job failed at patch apply, and the relaunch crashed in the judge step (34 failed chunks) and was canceled. Agent-stated spend was about $1.35.

[ML Intern check page](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun#/view/code/ml-intern-check) · [mlintern-repro-2509-02820](https://huggingface.co/datasets/mackenzietechdocs/mlintern-repro-2509-02820). Cost: about $1.35 of a $3.50 budget (agent-stated).

## Setup

The paper trains on two A100 40 GB GPUs. We trained on one rented community A100 80 GB with gradient accumulation doubled, which keeps the effective batch at 32, and with fp32 master weights as the authors' DeepSpeed setup has. Generations come from the authors' evaluation code, and the forget and retain columns are judged by google/gemini-3.1-flash-lite through OpenRouter with the authors' prompts, because the authors' judge model has been retired.

## Deviations from the paper's protocol

- The authors' judge (gemini-2.5-flash-preview-05-20) and its successor are retired. We probed candidates on known-wrong answers: 2.5 flash-lite accepted 128 of 192 wrong answers, 3.1 flash-lite none, so 3.1 flash-lite scores every number.
- JensUn's forget and retain scores come from one training run and its MMLU from a retraining with the same config and seed, because the first run's pod was lost before MMLU.
- The pinned author code cannot import its own JensUn trainer, because it names a loss that the utilities module does not define. A one-line patch removes the unused import and changes nothing else.
- The authors' environment file cannot be resolved as written because two pins conflict, so we relax one pin, and flash-attention is not installed. Weights come from an ungated mirror of Llama-3.2-3B-Instruct.

## What this does not show

- No baseline (GradDiff, NPO, RMU, gradient ascent) finished: the pods were lost to failures in our own tooling, so the comparative half of the claim is untested.
- The judge is a substitute; agreement on the original model (77.0 vs 76.0 forget, 52.3 vs 52.6 retain) suggests it scores similarly, but small gaps may come from the judge. Each number is one run, with no seed variance.
- Lemma 1 was checked by the independent ML Intern run, not by our main reproduction.

## Artifacts

[Space](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun) · [Traces dataset](https://huggingface.co/datasets/mackenzietechdocs/repro-2509.02820-jensun-traces) · [ML Intern check](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun#/view/code/ml-intern-check) · [ML Intern dataset](https://huggingface.co/datasets/mackenzietechdocs/mlintern-repro-2509-02820) · [Poster PDF](../docs/posters/jensun.pdf) · [Poster PNG](../docs/posters/jensun.png) · [Author code](https://github.com/nmndeep/JensUn-Unlearning)
