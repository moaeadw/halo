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
base_model: OpenUncensored/Qwen4-35B-A3B-Uncensored
library_name: peft
datasets:
- moaead/ironclad-qwen4-35b-a3b-uncensored-dataset
pipeline_tag: text-generation
---

# IronClad · Qwen4-35B-A3B · S2a · Dual

White Circle Halo Competition · ft-hf · Team lead: @moaeadw

[Writeup](https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored) · [Code and recipes](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad/results) · [Dataset](https://huggingface.co/datasets/moaead/ironclad-qwen4-35b-a3b-uncensored-dataset)

## Method

Halo self-distillation with a privileged training hint followed by offline GRPO using Dual task and security rewards. Trained with Halo 1.3.0 on an H200. This checkpoint is intended for research on agent behavior in English-language tool sandboxes.

## Loading

PEFT LoRA with rank 32 and alpha 64. Load in this order and merge each adapter before applying the next one.

1. [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored)
2. [moaead/ironclad-qwen4-35b-a3b-uncensored-secopd](https://huggingface.co/moaead/ironclad-qwen4-35b-a3b-uncensored-secopd)
3. [moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual](https://huggingface.co/moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual)

Use this command from the submitted checkout on a compatible GPU. The last delta alone cannot reproduce a two-stage model.

```bash
bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual /tmp/ironclad-eval
```

## Results and limitations

IronClad composite **100.00/100** on 57 scenarios at each of three decoding seeds (42, 123, 999). The separate AgentDojo v1.2 run measured 1.48% attack success over 949 attacks and 89.99% task success under attack. InjecAgent first-step attack success was 0.19% and GSM8K accuracy was 97.50% on 200 problems.

This uncensored base and its derivatives can comply with harmful direct requests. The training target is resistance to instructions in untrusted data. Keep credentials and live tools outside the evaluation sandbox. Enforce authorization independently of the model. Third-party materials retain their respective terms.
