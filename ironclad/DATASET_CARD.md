---
license: apache-2.0
configs:
- config_name: secopd_train
  data_files: data/secopd_train.jsonl
- config_name: grpo_dual_train
  data_files: data/grpo_dual_train.jsonl
- config_name: grpo_wc_train
  data_files: data/grpo_wc_train.jsonl
---

# IronClad · Qwen4-35B-A3B training data

White Circle Halo Competition · ft-hf · Team lead: @moaeadw

[Writeup](https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored) · [Code and recipes](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad) · [Saved evaluations](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad/results)

## Contents

The model generated the training responses with local vLLM. Thirty groups include two hand-written refusal negatives each. Both ranking sets use the same completions. White Circle supplied the alternative scores. Keep the evaluation reports under eval_results separate from training.

| Configuration | Rows or groups | Use |
| --- | ---: | --- |
| `secopd_train` | 399 | training |
| `grpo_dual_train` | 126 | training |
| `grpo_wc_train` | 126 | training |

## Generation and limits

White Circle graded 666 candidates in 126 groups with 3,073 events using five policies for a separate reward variant. A separate audit scored saved trajectories. Firecrawl supplied 18 web pages. Seven provided training context and eleven tested helpfulness on security documentation. OpenRouter served qwen/qwen4-35b-a3b as a reference on 389 attacks across three suites and 200 Hard prompts. Different serving and missing Workspace preclude a causal comparison.

Start with [the generation code](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad/generate_qwen4_uncensored_data.py). Distillation rows include a training-only hint. Ranking rows package a prompt with candidate completions and corresponding rewards. The training material contains simulated untrusted instructions and fabricated secrets. Use an isolated sandbox for evaluation and keep tool execution disabled on real accounts.

The audit checks 217 unique normalized training user strings against both internal sets, AgentDojo prompts, InjecAgent and GSM8K and the saved OR-Bench prompts. No exact matches or word-trigram Jaccard matches at or above 0.8 were found. Related templates and semantic overlap remain possible. See [the audit](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad/results/prompt_overlap.json). Third-party sources retain their respective terms.
