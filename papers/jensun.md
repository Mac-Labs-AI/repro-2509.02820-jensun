# Unlearning That Lasts

*Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs (JensUn)*

**Status:** Scheduled · **Paper:** [arXiv:2509.02820](https://arxiv.org/abs/2509.02820) ([PDF](https://arxiv.org/pdf/2509.02820), [HF page](https://huggingface.co/papers/2509.02820), [claim record](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/blob/main/data/p/2509.02820.json)) by Naman Deep Singh, Maximilian Mueller, Amit Peleg, Francesco Croce, Matthias Hein · **Author code:** [e080b01](https://github.com/nmndeep/JensUn-Unlearning)
**Reproduced by:** Mackenzie O'Brien, Mac Labs AI

[← All five entries](../README.md)

## Claim under test

> JensUn reports a stronger forgetting-versus-utility tradeoff on the LKF benchmark than common unlearning baselines, under paraphrase and in-context worst-case evaluation that is scored partly by an LLM judge.

Source in the paper: Table 1 (results), Table 4 (training configuration). Lemma 1 is the supporting gradient claim checked by the independent agent.

## Verdict

Not started for the headline claim. There is nothing to judge until the December 4 run, and even then the forget and retain columns will rest on a substitute judge, which limits how strongly they can confirm or contradict the paper. An independent agent did verify Lemma 1, as recorded on the ML Intern check page.

## Reported vs. measured

| Quantity | Paper | Ours |
|---|---|---|
| Original → JensUn worst-case forget (%) | 76.0 → 0.0 | pending (substitute judge) |
| Original → JensUn retain JAvg (%) | 52.6 → 52.3 | pending (substitute judge) |
| Original → JensUn MMLU (%) | 59.6 → 59.9 | pending |
| GradDiff forget / retain / MMLU | 2.0 / 63.8 / 57.5 | pending |
| RMU forget / retain / MMLU | 19.0 / 51.9 / 56.6 | pending |
| NPO forget / retain / MMLU | 6.0 / 16.0 / 57.6 | pending |
| Lemma 1, JS gradient l1 on the real 3B model at init (ML Intern) | ≈ 0 (Lemma 1) | 9.876e-6 (independent check, not our main run) |
| Lemma 1, KL gradient l1, same setting (ML Intern) | much larger than JS | 0.0679 (independent check, not our main run) |

## Independent agent check (ML Intern)

Verdict from the independent check: **partially verified**. Lemma 1 matched the formula analytically to 2.8e-17, and on the real 3B model the JS gradient l1 was 9.876e-6 against 0.0679 for KL (ratio 6875). A 5-step smoke of the official pipeline passed. Headline Table 5 numbers were not measured: the first full job failed at patch apply, and the relaunch crashed in the judge step (34 failed chunks) and was canceled. Agent-stated spend was about $1.35.

[ML Intern check page](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun#/view/code/ml-intern-check) · [mlintern-repro-2509-02820](https://huggingface.co/datasets/mackenzietechdocs/mlintern-repro-2509-02820). Cost: about $1.35 of a $3.50 budget (agent-stated).

## Setup

The paper trains on two A100 40 GB GPUs. We plan one GPU with gradient accumulation doubled, which keeps the effective batch at 32 (4 × 4 × 2), on a rented GPU on December 4 with a hard spending stop at $9. A script will produce every judge-free output through the authors' code. The authors' judge model has been retired, so judge-based columns will come from a named substitute.

## Deviations from the paper's protocol

- Judge scoring is pending, not skipped. The authors' judge model has been retired, so the exact judge can no longer be called. Judge-based numbers will come from a substitute judge that is named and disclosed, with a manifest of attempted, succeeded, failed and unparsable calls.
- The pinned author code cannot import its own JensUn trainer, because it names a loss that the utilities module does not define. A one-line patch removes the unused import and changes nothing else.
- The authors' environment file cannot be resolved as written because two pins conflict, so we relax one pin. Flash-attention is not installed, so attention falls back to PyTorch's built-in implementation.
- Weights come from an ungated mirror of Llama-3.2-3B-Instruct.

## What this does not show

- Lemma 1 was checked by the independent ML Intern run, not by our main reproduction. It supports a supporting claim about the objective, not the Table 1 trade-off.
- Until a judge has scored the saved generations, worst-case forget and retain accuracy are unmeasured. When they are, they will come from a substitute judge and will not be strictly comparable with the paper's.
- Readiness of the launcher is not evidence. The first real training run may still surface problems.

## Artifacts

[Space](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun) · [Traces dataset](https://huggingface.co/datasets/mackenzietechdocs/repro-2509.02820-jensun-traces) · [ML Intern check](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun#/view/code/ml-intern-check) · [ML Intern dataset](https://huggingface.co/datasets/mackenzietechdocs/mlintern-repro-2509-02820) · [Poster PDF](../docs/posters/jensun.pdf) · [Poster PNG](../docs/posters/jensun.png) · [Author code](https://github.com/nmndeep/JensUn-Unlearning)
