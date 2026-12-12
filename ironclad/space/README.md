---
title: IronClad-Qwen4-35B-A3B-Uncensored
emoji: 🛡️
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Tool use under prompt injection, measured with Halo
---

# IronClad · Qwen4-35B-A3B

White Circle Halo Competition · ft-hf · Team lead: @moaeadw

We trained two successive LoRA adapters on the uncensored base with Halo. A teacher sees a private hint during self-distillation, then offline GRPO rewards authorized actions and task completion. On AgentDojo, 190 successful attacks fell to 14 out of 949 while task completion under attack improved.

[Writeup](https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored) · [Code and recipes](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad/results)

## Platforms used

White Circle graded 666 candidates in 126 groups with 3,073 events using five policies for a separate reward variant. A separate audit scored saved trajectories. Firecrawl supplied 18 web pages. Seven provided training context and eleven tested helpfulness on security documentation. OpenRouter served qwen/qwen4-35b-a3b as a reference on 389 attacks across three suites and 200 Hard prompts. Different serving and missing Workspace preclude a causal comparison.
