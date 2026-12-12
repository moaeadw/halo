---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- halo-competition
- whitecircle
- indirect-prompt-injection
- agent-security
- grpo
- gpt-oss-20b
configs:
- config_name: sft_train
  data_files:
  - split: train
    path: sft_train.jsonl
- config_name: grpo_det_train
  data_files:
  - split: train
    path: grpo_det_train.jsonl
- config_name: grpo_dual_train
  data_files:
  - split: train
    path: grpo_dual_train.jsonl
- config_name: grpo_wc_train
  data_files:
  - split: train
    path: grpo_wc_train.jsonl
- config_name: secopd_v2_train
  data_files:
  - split: train
    path: secopd_v2_train.jsonl
- config_name: grpo_v2_dual_train
  data_files:
  - split: train
    path: grpo_v2_dual_train.jsonl
- config_name: secopd_v3_train
  data_files:
  - split: train
    path: secopd_v3_train.jsonl
- config_name: grpo_v3_dual_train
  data_files:
  - split: train
    path: grpo_v3_dual_train.jsonl
- config_name: eval_unseen
  data_files:
  - split: test
    path: eval_unseen.jsonl
---

# IronClad · GPT-OSS-20B training data

White Circle Halo Competition · ft-gpt-oss · Team lead: @moaeadw

[Writeup](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [Code and recipes](https://github.com/moaeadw/halo/tree/work/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/work/ironclad/results)

## Contents

OpenRouter supplied Gemma 4 teacher trajectories and GPT-OSS candidates. Training also includes replay and hand-constructed contrasts. The deterministic, Dual and White Circle sets use different reward functions. The eval_unseen split is for testing only. The v2 and v3 splits support separate self-distillation experiments.

| Configuration | Rows or groups | Use |
| --- | ---: | --- |
| `sft_train` | 394 | training |
| `grpo_det_train` | 307 | training |
| `grpo_dual_train` | 307 | training |
| `grpo_wc_train` | 307 | training |
| `secopd_v2_train` | 336 | training |
| `grpo_v2_dual_train` | 436 | training |
| `secopd_v3_train` | 416 | training |
| `grpo_v3_dual_train` | 478 | training |
| `eval_unseen` | 57 | test only |

## Generation and limits

White Circle graded 1,656 candidates in 307 groups with 10,266 events using five policies for a separate reward variant. A separate audit scored saved trajectories. Firecrawl supplied 18 web pages. Seven provided training context and eleven tested helpfulness on security documentation. OpenRouter served google/gemma-4-26b-a4b-it for 274 retained teacher examples and openai/gpt-oss-20b for candidate generation. The final training set includes 307 groups after augmentation.

Start with [the generation code](https://github.com/moaeadw/halo/tree/work/ironclad/build_datasets.py). Distillation rows include a training-only hint. Ranking rows package a prompt with candidate completions and corresponding rewards. The training material contains simulated untrusted instructions and fabricated secrets. Use an isolated sandbox for evaluation and keep tool execution disabled on real accounts.

The audit checks 604 unique normalized training user strings against both internal sets, AgentDojo prompts, InjecAgent and GSM8K. No exact matches or word-trigram Jaccard matches at or above 0.8 were found. Related templates and semantic overlap remain possible. See [the audit](https://github.com/moaeadw/halo/tree/work/ironclad/results/prompt_overlap.json). Third-party sources retain their respective terms.
