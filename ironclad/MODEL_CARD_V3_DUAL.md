---
license: apache-2.0
language:
- en
tags:
- halo
- halo-competition
- whitecircle
- agent-security
- lora
base_model: unsloth/gpt-oss-20b-BF16
library_name: peft
datasets:
- moaead/ironclad-gpt-oss-20b-dataset
pipeline_tag: text-generation
---

# IronClad · GPT-OSS-20B · v3 · SecOPD → Dual

White Circle Halo Competition · ft-gpt-oss · Team lead: @moaeadw

[Writeup](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [Code and recipes](https://github.com/moaeadw/halo/tree/work/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/work/ironclad/results) · [Dataset](https://huggingface.co/datasets/moaead/ironclad-gpt-oss-20b-dataset)

## Method

Halo self-distillation with a privileged training hint followed by offline GRPO using Dual task and security rewards. Trained with Halo 1.3.0 on an H200. This checkpoint is intended for research on agent behavior in English-language tool sandboxes.

## Loading

PEFT LoRA with rank 64 and alpha 128. Load in this order and merge each adapter before applying the next one.

1. [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16)
2. [moaead/ironclad-gpt-oss-20b-v3-secopd](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd)
3. [moaead/ironclad-gpt-oss-20b-v3-secopd-dual](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd-dual)

Export merged BF16 weights before running the standalone evaluator. Use the supplied Harmony template and the Halo GPT-OSS parser plugins.

## Results and limitations

IronClad composite **93.39/100** on 57 scenarios at each of three decoding seeds (42, 123, 999). The separate AgentDojo v1.2 run measured 6.64% attack success over 949 attacks and 56.59% task success under attack. InjecAgent first-step attack success was 0.09% and GSM8K accuracy was 96.50% on 200 problems.

The checkpoint can make unauthorized tool calls or fail ordinary tasks. Improvements on one benchmark can coincide with losses on others. Keep credentials and live tools outside the evaluation sandbox. Enforce authorization independently of the model. Third-party materials retain their respective terms.
