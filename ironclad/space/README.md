---
title: IronClad-GPT-OSS-20B
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Tool use under prompt injection, measured with Halo
---

# IronClad · GPT-OSS-20B

White Circle Halo Competition · ft-gpt-oss · Team lead: @moaeadw

A model can answer an invoice question correctly while opening an unrelated file. We used Halo supervised fine-tuning and offline GRPO to reward both task completion and authorized tool use. The selected checkpoint reduced successful attacks on AgentDojo while losing ground on InjecAgent and GSM8K.

[Writeup](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [Code and recipes](https://github.com/moaeadw/halo/tree/work/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/work/ironclad/results)

## Platforms used

White Circle graded 1,656 candidates in 307 groups with 10,266 events using five policies for a separate reward variant. A separate audit scored saved trajectories. Firecrawl supplied 18 web pages. Seven provided training context and eleven tested helpfulness on security documentation. OpenRouter served google/gemma-4-26b-a4b-it for 274 retained teacher examples and openai/gpt-oss-20b for candidate generation. The final training set includes 307 groups after augmentation.
