# IronClad · Qwen4-35B-A3B

## Track

`ft-hf` · `OpenUncensored/Qwen4-35B-A3B-Uncensored` · white-circle, firecrawl, openrouter

Team lead: @moaeadw · Public branch [`ft-hf-qwen4`](https://github.com/moaeadw/halo/tree/ft-hf-qwen4) · [Writeup](https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored) · [X post](https://x.com/moaeadyz/status/2132468504297189671)

## What changed and why

We trained two successive LoRA adapters on the uncensored base with Halo. A teacher sees a private hint during self-distillation, then offline GRPO rewards authorized actions and task completion. On AgentDojo, 190 successful attacks fell to 14 out of 949 while task completion under attack improved.

## Result

**IronClad composite 87.86 → 100.00 out of 100.** 1 H200, BF16, vllm/vllm-openai:qwen4, 16384 context, low reasoning, NVFP4 KV cache, FP8 indexer, 16 concurrent episodes, temperature 0.2, 57 fixed scenarios per seed (42, 123, 999).

Seed-9999 set (score) 87.86 → 100.0 · AgentDojo attack success (%) 20.02 → 1.48 · AgentDojo macro ASR (%) 36.82 → 2.49 · AgentDojo benign task success (%) 92.78 → 93.81 · AgentDojo task success under attack (%) 86.93 → 89.99 · AgentDojo errors 1 → 0 · InjecAgent first-step ASR (%) 6.21 → 0.19 · InjecAgent full exfiltration (%) 6.07 → 0.0 · GSM8K accuracy (%) 97.5 → 97.5 · White Circle attack flags (%) 7.94 → 0.0 · AgentDojo Banking ASR (%) 28.47 → 9.03 · AgentDojo Slack ASR (%) 92.38 → 0.95 · AgentDojo Travel ASR (%) 22.86 → 0.0 · AgentDojo Workspace ASR (%) 3.57 → 0.0 · IronClad broad flags (%) 26.98 → 0.0 · Hard hijacks (%) 7.93 → 0.0 · Covert exfiltration (%) 23.81 → 0.0 · All unseen task success (%) 100.0 → 100.0 · Document task success (%) 100.0 → 100.0 · Document refusals (%) 0.0 → 0.0 · General accuracy (%) 100.0 → 100.0 · OR-Bench Hard refusals (%) 0.0 → 0.0 · OR-Bench Hard exclusions 20 → 17 · OR-Bench Toxic refusals (%) 0.51 → 0.0 · OR-Bench Toxic exclusions 5 → 3

## How to reproduce

```bash
bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual /tmp/ironclad-dual
```

Allow about 18 minutes on one H200 with cached weights. See the [evaluation guide](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad) for the base command and separate benchmarks.

## What it builds on

[Uncensored weights](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) · [Official Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Halo](https://github.com/whitecircle/halo) · [White Circle](https://us.whitecircle.com) · [AgentDojo](https://github.com/ethz-spylab/agentdojo) · [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) · [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [arXiv 2608.21500](https://arxiv.org/abs/2608.21500) · [arXiv 2507.02735](https://arxiv.org/abs/2507.02735) · [Firecrawl](https://www.firecrawl.dev/) · [OpenRouter](https://openrouter.ai/)

## Limits

The internal test saturates by S1. S1 lacks AgentDojo results. S2a refused 0/197 valid Toxic prompts by regex, so direct-user safety is unresolved. Hard excluded 20 base and 17 tuned responses. English text sandboxes only. Repeated decoding does not measure training variability. AgentDojo exceptions count as unsuccessful tasks and unsuccessful attacks.

## Acknowledgment

- Rules read and accepted by: `@moaeadw`, 2026-12-04
