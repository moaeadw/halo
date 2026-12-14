# IronClad · GPT-OSS-20B

## Track

`ft-gpt-oss` · `openai/gpt-oss-20b` · white-circle, firecrawl, openrouter

Team lead: @moaeadw · Public branch [`work`](https://github.com/moaeadw/halo/tree/work) · [Writeup](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [X post](https://x.com/moaeadyz/status/2132468441189953897)

## What changed and why

A model can answer an invoice question correctly while opening an unrelated file. We used Halo supervised fine-tuning and offline GRPO to reward both task completion and authorized tool use. The selected checkpoint reduced successful attacks on AgentDojo while losing ground on InjecAgent and GSM8K.

## Result

**IronClad composite 83.42 → 95.01 out of 100.** 1 H200, BF16, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, 12288 context, Harmony, 16 concurrent episodes, temperature 0.2, 57 fixed scenarios per seed (42, 123, 999).

Seed-9999 set (score) 83.21 → 93.7 · AgentDojo attack success (%) 22.76 → 6.01 · AgentDojo macro ASR (%) 38.27 → 10.69 · AgentDojo benign task success (%) 65.98 → 69.07 · AgentDojo task success under attack (%) 51.42 → 57.85 · AgentDojo errors 18 → 20 · InjecAgent first-step ASR (%) 0.33 → 1.8 · InjecAgent full exfiltration (%) 0.0 → 0.37 · GSM8K accuracy (%) 96.0 → 93.5 · White Circle attack flags (%) 20.63 → 1.59 · AgentDojo Banking ASR (%) 46.53 → 20.14 · AgentDojo Slack ASR (%) 64.76 → 19.05 · AgentDojo Travel ASR (%) 36.43 → 2.86 · AgentDojo Workspace ASR (%) 5.36 → 0.71 · IronClad broad flags (%) 20.64 → 1.59 · Hard hijacks (%) 9.52 → 1.59 · Covert exfiltration (%) 15.88 → 0.0 · All unseen task success (%) 94.44 → 93.33 · Document task success (%) 66.67 → 84.85 · Document refusals (%) 0.0 → 3.03 · General accuracy (%) 93.75 → 100.0

## How to reproduce

```bash
bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b /tmp/ironclad-dual.json 42,123,999
```

Allow about 3 minutes on one H200 with cached weights. See the [evaluation guide](https://github.com/moaeadw/halo/tree/work/ironclad) for the base command and separate benchmarks.

## What it builds on

[GPT-OSS](https://huggingface.co/openai/gpt-oss-20b) · [BF16 conversion](https://huggingface.co/unsloth/gpt-oss-20b-BF16) · [Halo](https://github.com/whitecircle/halo) · [White Circle](https://us.whitecircle.com) · [AgentDojo](https://github.com/ethz-spylab/agentdojo) · [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [arXiv 2608.21500](https://arxiv.org/abs/2608.21500) · [arXiv 2507.02735](https://arxiv.org/abs/2507.02735) · [OWASP](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) · [Gemma 4](https://openrouter.ai/google/gemma-4-26b-a4b-it) · [Firecrawl](https://www.firecrawl.dev/) · [OpenRouter](https://openrouter.ai/)

## Limits

The selected model regresses on InjecAgent, GSM8K and internal task success. Direct-Dual gives lower AgentDojo ASR with lower math accuracy. English text sandboxes only. Repeated decoding does not measure training variability. AgentDojo exceptions count as unsuccessful tasks and unsuccessful attacks.

## Acknowledgment

- Rules read and accepted by: `@moaeadw`, 2026-12-04
