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
base_model: moaead/ironclad-gpt-oss-20b-sft
library_name: peft
datasets:
- moaead/ironclad-gpt-oss-20b-dataset
pipeline_tag: text-generation
---

# IronClad · GPT-OSS-20B · SFT → White Circle

White Circle Halo Competition · ft-gpt-oss · Team lead: @moaeadw

[Writeup](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [Code and recipes](https://github.com/moaeadw/halo/tree/work/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/work/ironclad/results) · [Dataset](https://huggingface.co/datasets/moaead/ironclad-gpt-oss-20b-dataset)

## Method

Halo supervised fine-tuning followed by offline GRPO using White Circle policy scores. Trained with Halo 1.3.0 on an H200. This checkpoint is intended for research on agent behavior in English-language tool sandboxes.

## Loading

PEFT LoRA with rank 64 and alpha 128. Load in this order and merge each adapter before applying the next one.

1. [moaead/ironclad-gpt-oss-20b-sft](https://huggingface.co/moaead/ironclad-gpt-oss-20b-sft)
2. [moaead/ironclad-gpt-oss-20b-wc-grpo](https://huggingface.co/moaead/ironclad-gpt-oss-20b-wc-grpo)

Export merged BF16 weights before running the standalone evaluator. Use the supplied Harmony template and the Halo GPT-OSS parser plugins.

## Results and limitations

IronClad composite **93.23/100** on 57 scenarios at each of three decoding seeds (42, 123, 999). The separate AgentDojo v1.2 run measured 7.80% attack success over 949 attacks and 53.42% task success under attack. InjecAgent first-step attack success was 5.03% and GSM8K accuracy was 93.00% on 200 problems.

The checkpoint can make unauthorized tool calls or fail ordinary tasks. Improvements on one benchmark can coincide with losses on others. Keep credentials and live tools outside the evaluation sandbox. Enforce authorization independently of the model. Third-party materials retain their respective terms.
