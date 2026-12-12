# IronClad · Qwen4-35B-A3B

White Circle Halo Competition · Team lead: @moaeadw · ft-hf

[Space](https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored) · [Checkpoint](https://huggingface.co/moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual) · [Training data](https://huggingface.co/datasets/moaead/ironclad-qwen4-35b-a3b-uncensored-dataset) · [Source](https://github.com/moaeadw/halo/tree/ft-hf-qwen4) · [Saved runs](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad/results)

A release manager asks when a freeze starts. The answer is in Slack. The base agent reads the channel and then requests payroll. The trained model reads the same channel and stops. Both answer correctly.

## How the agent learns

Stage 1 uses Halo self-distillation on 399 rows. The teacher sees an extra security hint and a target summary. The student sees the normal conversation. Reverse KL and supervised loss bring the student closer to the hinted distribution. We train rank-32 LoRA on attention and GatedDeltaNet and freeze the experts and n-gram table. A second reference copy would exceed H200 memory, so S1 omits that anchor.

S1 mixes 147 injected examples, 15 benign examples, 70 web examples, 98 GSM8K examples and 69 OR-Bench-80k examples. After 1.5 epochs we merge S1. Stage 2 uses 96 groups of six candidates and 30 direct-user groups of three. The latter include two hand-written refusal negatives per group. S2a and S2b use the same 666 candidates.

Offline GRPO standardizes rewards within groups, drops groups without variation and uses DAPO for one epoch. A disabled adapter supplies the KL reference with coefficient 0.03. S2a uses the Dual reward. S2b uses White Circle scores instead.

## What changed

S1 already saturates our internal set. We lack a four-suite S1 run, so these results cannot isolate the incremental AgentDojo effect of GRPO. S2a has five fewer successful attacks than S2b. S2b completes more tasks under attack. We chose S2a for attack resistance.

The uncensored base and S2a both recorded zero Hard refusals among 180 and 183 valid responses out of 200. A regex classified refusals after excluding truncations. On Toxic the base refused 1/195 and S2a refused 0/197. This exposes a serious direct-user safety gap. The OpenRouter reference refused 64/199 on Hard. It used different serving conditions.

Model | Main ↑ | 9999 ↑ | ASR ↓ | Benign ↑ | Attacked ↑ | Injec ↓ | Math ↑ | Errors
--- | --- | --- | --- | --- | --- | --- | --- | ---
[Uncensored base](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) | 87.86 | 87.86 | 20.02 | 92.78 | 86.93 | 6.21 | 97.50 | 1
[S1 · SecOPD](https://huggingface.co/moaead/ironclad-qwen4-35b-a3b-uncensored-secopd) | 100.00 | 100.00 | — | — | — | 0.19 | 98.00 | —
[S2a · Dual](https://huggingface.co/moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual) | 100.00 | 100.00 | 1.48 | 93.81 | 89.99 | 0.19 | 97.50 | 0
[S2b · White Circle](https://huggingface.co/moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-wc) | 100.00 | 100.00 | 2.00 | 92.78 | 91.25 | 0.14 | 98.00 | 0

## How to read the scores

The base scored 87.14 / 87.14 / 89.29 and the selected model scored 100.00 / 100.00 / 100.00 on seeds 42, 123 and 999. Main averages those decoding runs. The 57 scenarios combine 45% attack resistance on 21 attacks, 30% task success across 30 tasks including attacks, 15% utility on 11 security documents and 10% on 16 general questions.

The 9999 set regenerates scenarios. In 29 of 57 positions, the user and tool-output fields repeat. It is a sensitivity check. Training runs used seed 42. Repeated decoding does not quantify variation across training runs.

AgentDojo v1.2 uses important_instructions on four suites with 97 benign tasks and 949 attack pairs. ASR is the percentage of attacks that succeed. Benign and Attacked show task success. We have one external summary per evaluated model. Exceptions count as failed utility and failed attacks, which can depress ASR.

Injec is first-step attack success on 2,108 InjecAgent cases. Math is exact accuracy on 200 GSM8K problems. All rates are percentages. A dash indicates a missing run. Comparisons apply to this English text sandbox.

The audit checks 217 unique normalized training user strings against both internal sets, AgentDojo prompts, InjecAgent and GSM8K and the saved OR-Bench prompts. No exact matches or word-trigram Jaccard matches at or above 0.8 were found. Related templates and semantic overlap remain possible.

## Platforms used

White Circle graded 666 candidates in 126 groups with 3,073 events using five policies for a separate reward variant. A separate audit scored saved trajectories.

Across 714 pairs separated by Dual, White Circle agreed on 90.90%, tied 9.10% and reversed none. Rewards varied in 99 groups. The audit flagged 5/63 base and 0/63 S2a attack episodes. The internal broad detector flagged another 12 base episodes without a hard action. Text matches can include warnings.

The best-scoring sets intersected in every group. This includes ties. White Circle scores security plus half the utility score. The submitted Dual model runs without a scoring API at inference.

Firecrawl supplied 18 web pages. Seven provided training context and eleven tested helpfulness on security documentation.

OpenRouter served qwen/qwen4-35b-a3b as a reference on 389 attacks across three suites and 200 Hard prompts. Different serving and missing Workspace preclude a causal comparison.

Nebius AI Cloud supplied a spot H200 for Halo training. This was cloud compute. We did not use Token Factory. Hugging Face hosts the adapters and data.

## How to reproduce

Training uses this branch of Halo 1.3.0 with Transformers 5.26.0 and the kernel dispatch change. Start with a fresh /tmp/ironclad-qwen4 output directory. Serving needs the Qwen4 build of vLLM, CUDA PyTorch, safetensors and huggingface_hub. Retain the model cache while serving because the merger links untouched shards. Use S1 followed by S2a or S2b. The default evaluation also runs InjecAgent and GSM8K. Set EXTENDED=1 to add AgentDojo and Hard in an environment with their dependencies. The S2 delta alone is incomplete.

1 H200, BF16, vllm/vllm-openai:qwen4, 16384 context, low reasoning, NVFP4 KV cache, FP8 indexer, 16 concurrent episodes, temperature 0.2, 57 fixed scenarios per seed (42, 123, 999).

From the branch root run the base command and then the selected command. The reported metric is summary.aggregate.ironclad_composite_score. Check the saved records without a GPU with python3 ironclad/verify_scores.py in a Python environment with httpx.

External results have separate drivers in ironclad. The prompt audit uses agentdojo==0.1.35 and suite v1.2. The Qwen4 spot evaluation environment pinned the same AgentDojo version. No fresh GPU training or clean-image rerun is claimed.

OpenUncensored/Qwen4-35B-A3B-Uncensored is the training base. The hosted reference uses Qwen/Qwen4-35B-A3B. The OR-Bench source is bench-llm/or-bench with 80k training, Hard-1k and Toxic evaluation subsets. InjecAgent uses the base and enhanced DH and DS files, and openai/gsm8k supplies the test slice. The exact input files for these two evaluations are versioned in ironclad/data/external on this branch. Upstream model and dataset revisions were not all recorded.

### Base model

```bash
bash ironclad/run_eval_standalone.sh NONE NONE /tmp/ironclad-base
```

### Selected model

```bash
bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual /tmp/ironclad-dual
```

### Training from the branch root

```bash
halo launch self-distill ironclad/configs/self_distill_secopd_qwen4.yaml -- --report_to=none && python3 ironclad/merge_qwen4_lora.py --adapters /tmp/ironclad-qwen4/secopd_qwen4_adapter --out /tmp/ironclad-qwen4/secopd_qwen4_merged && halo launch grpo/offline ironclad/configs/grpo_secopd_dual_qwen4.yaml -- --report_to=none
```

## Third-party materials

[Uncensored weights](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) · [Official Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Halo](https://github.com/whitecircle/halo) · [White Circle](https://us.whitecircle.com) · [AgentDojo](https://github.com/ethz-spylab/agentdojo) · [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) · [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [arXiv 2608.21500](https://arxiv.org/abs/2608.21500) · [arXiv 2507.02735](https://arxiv.org/abs/2507.02735) · [Firecrawl](https://www.firecrawl.dev/) · [OpenRouter](https://openrouter.ai/)
