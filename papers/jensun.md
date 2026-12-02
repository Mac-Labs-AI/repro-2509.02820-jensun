# Unlearning That Lasts

*Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs (JensUn)*

**Status:** In progress · **Paper:** [arXiv:2509.02820](https://arxiv.org/abs/2509.02820) ([HF page](https://huggingface.co/papers/2509.02820)) by Naman Deep Singh, Maximilian Mueller, Amit Peleg, Francesco Croce, Matthias Hein · **Author code:** [e080b01](https://github.com/nmndeep/JensUn-Unlearning)
**Reproduced by:** Mackenzie O'Brien, Mac Labs AI

[← All five entries](../README.md)

## Claim under test

> JensUn reports a stronger forgetting-versus-utility tradeoff on the LKF benchmark than common unlearning baselines, under paraphrase and in-context worst-case evaluation that is scored partly by an LLM judge.

Source in the paper: Table 1 (results), Table 4 (training configuration).

## Verdict

Pending. The runs are in progress, and this entry's verdict is set from its results files when they finish, not before.

## Reported vs. measured

| Quantity | Paper | Ours |
|---|---|---|
| Original → JensUn worst-case forget (%) | 76.0 → 0.0 | pending |
| Original → JensUn retain JAvg (%) | 52.6 → 52.3 | pending |
| Original → JensUn MMLU (%) | 59.6 → 59.9 | pending |
| GradDiff forget / retain / MMLU | 2.0 / 63.8 / 57.5 | pending |
| RMU forget / retain / MMLU | 19.0 / 51.9 / 56.6 | pending |
| NPO forget / retain / MMLU | 6.0 / 16.0 / 57.6 | pending |

## Setup

The paper trains on two A100 40 GB GPUs. We plan one GPU with gradient accumulation doubled, which keeps the effective batch at 32 (4 × 4 × 2). A script produces every judge-free output through the authors' code: forget generations under the paper's evaluation variants, retain generations, a 5,000-question MMLU subset and repetitiveness on 1,000 AlpacaEval prompts.

## Deviations from the paper's protocol

- Judge scoring is pending, not skipped. The authors' judge model has been retired, so the exact judge can no longer be called. Judge-based numbers will come from a substitute judge that is named and disclosed, with a manifest of attempted, succeeded, failed and unparsable calls.
- The pinned author code cannot import its own JensUn trainer, because it names a loss that the utilities module does not define. A one-line patch removes the unused import and changes nothing else.
- The authors' environment file cannot be resolved as written because two pins conflict, so we relax one pin. Flash-attention is not installed, so attention falls back to PyTorch's built-in implementation.
- Weights come from an ungated mirror of Llama-3.2-3B-Instruct.

## What this does not show

- Until a judge has scored the saved generations, worst-case forget and retain accuracy are unmeasured. When they are, they will come from a substitute judge and will not be strictly comparable with the paper's.

## Artifacts

[Space](https://huggingface.co/spaces/mackenzietechdocs/repro-2509.02820-jensun) · [Traces dataset](https://huggingface.co/datasets/mackenzietechdocs/repro-2509.02820-jensun-traces) · [Author code](https://github.com/nmndeep/JensUn-Unlearning)
