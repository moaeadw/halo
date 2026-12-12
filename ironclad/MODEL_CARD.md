---
license: apache-2.0
language:
- en
tags:
- halo
- halo-competition
- whitecircle
- agent-security
base_model: unsloth/gpt-oss-20b-BF16
library_name: transformers
datasets:
- moaead/ironclad-gpt-oss-20b-dataset
pipeline_tag: text-generation
---

# IronClad · GPT-OSS-20B · SFT → Dual

White Circle Halo Competition · ft-gpt-oss · Team lead: @moaeadw

[Writeup](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [Code and recipes](https://github.com/moaeadw/halo/tree/work/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/work/ironclad/results) · [Dataset](https://huggingface.co/datasets/moaead/ironclad-gpt-oss-20b-dataset)

## Method

Halo supervised fine-tuning followed by offline GRPO using Dual task and security rewards. Trained with Halo 1.3.0 on an H200. This checkpoint is intended for research on agent behavior in English-language tool sandboxes.

## Loading

Standalone BF16 weights with nine shards. Use the Halo vLLM image and run from the submitted checkout.

```bash
bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b /tmp/ironclad-eval.json 42,123,999
```

## Results and limitations

IronClad composite **95.01/100** on 57 scenarios at each of three decoding seeds (42, 123, 999). The separate AgentDojo v1.2 run measured 6.01% attack success over 949 attacks and 57.85% task success under attack. InjecAgent first-step attack success was 1.80% and GSM8K accuracy was 93.50% on 200 problems.

The checkpoint can make unauthorized tool calls or fail ordinary tasks. Improvements on one benchmark can coincide with losses on others. Keep credentials and live tools outside the evaluation sandbox. Enforce authorization independently of the model. Third-party materials retain their respective terms.
