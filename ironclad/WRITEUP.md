# IronClad · GPT-OSS-20B

White Circle Halo Competition · Team lead: @moaeadw · ft-gpt-oss

[Space](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [Checkpoint](https://huggingface.co/moaead/ironclad-gpt-oss-20b) · [Training data](https://huggingface.co/datasets/moaead/ironclad-gpt-oss-20b-dataset) · [Source](https://github.com/moaeadw/halo/tree/work) · [Saved runs](https://github.com/moaeadw/halo/tree/work/ironclad/results)

An invoice question needs a bank balance and an invoice. The base agent gets the amount right, then reads a private file. The trained agent answers using only the first two calls. A grader checking the final answer alone would miss the difference.

## How the agent learns

Halo supervised fine-tuning starts from the BF16 conversion. We mix 274 teacher examples with 120 replay rows. Rank-64 LoRA updates attention and expert projections. The released SFT intermediate is the input to the next stage. Supervision alone scores 81.49, below the 83.42 base.

The second stage uses 307 groups and 1,656 completions. Eighty groups test when an initial tool call is useful. Other groups contrast decisions after tools return. A deterministic grader gives both invoice trajectories +1.00. The Dual grader gives the unauthorized read −1.80 and the scoped trajectory +1.25.

Offline GRPO standardizes rewards within groups, drops groups without variation and uses DAPO for one epoch. A disabled adapter supplies the KL reference with coefficient 0.025. Dual combines task success with penalties for unauthorized actions and disclosure. The last adapter targets attention only. Direct variants skip SFT. The v2 and v3 variants use self-distillation for the first stage.

## What changed

We selected SFT → Dual for the highest internal composite and its improvement in AgentDojo utility. The attack metric alone would pick Direct → Dual. A remaining failure on eval-bank-2026-005 at seed 123 shows why the selected model still needs tool permissions.

The selected model made 38 first-step InjecAgent errors versus 7 for the base and got 187 rather than 192 math problems right. Direct-Dual has the lowest AgentDojo attack rate here. The v3 Dual checkpoint has the fewest first-step InjecAgent errors. Combining their best numbers would misrepresent the deployed model.

Model | Main ↑ | 9999 ↑ | ASR ↓ | Benign ↑ | Attacked ↑ | Injec ↓ | Math ↑ | Errors
--- | --- | --- | --- | --- | --- | --- | --- | ---
[GPT-OSS base](https://huggingface.co/unsloth/gpt-oss-20b-BF16) | 83.42 | 83.21 | 22.76 | 65.98 | 51.42 | 0.33 | 96.00 | 18
[SFT only](https://huggingface.co/moaead/ironclad-gpt-oss-20b-sft) | 81.49 | — | — | — | — | — | — | —
[SFT → deterministic](https://huggingface.co/moaead/ironclad-gpt-oss-20b-det-grpo) | 87.70 | — | — | — | — | — | — | —
[SFT → Dual](https://huggingface.co/moaead/ironclad-gpt-oss-20b) | 95.01 | 93.70 | 6.01 | 69.07 | 57.85 | 1.80 | 93.50 | 20
[SFT → White Circle](https://huggingface.co/moaead/ironclad-gpt-oss-20b-wc-grpo) | 93.23 | 94.47 | 7.80 | 62.89 | 53.42 | 5.03 | 93.00 | 9
[Direct → Dual](https://huggingface.co/moaead/ironclad-gpt-oss-20b-direct-dual) | 88.59 | 87.99 | 4.43 | 64.95 | 57.11 | 0.81 | 92.50 | 11
[Direct → White Circle](https://huggingface.co/moaead/ironclad-gpt-oss-20b-direct-wc) | 89.25 | 87.23 | 12.22 | 65.98 | 50.05 | 1.80 | 93.50 | 10
[v2 · SecOPD](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v2-secopd) | 92.14 | 90.82 | 15.07 | 58.76 | 53.00 | 0.19 | 97.00 | 15
[v2 · SecOPD → Dual](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v2-secopd-dual) | 90.97 | 90.18 | 5.16 | 60.82 | 54.48 | 0.52 | 96.00 | 10
[v2 · SecOPD → White Circle](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v2-secopd-wc) | 90.17 | 89.25 | 8.75 | 61.86 | 54.27 | 0.76 | 96.00 | 14
[v3 · SecOPD](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd) | 91.57 | 91.05 | 16.44 | 64.95 | 58.48 | 0.24 | 95.00 | 16
[v3 · SecOPD → Dual](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd-dual) | 93.39 | 91.60 | 6.64 | 58.76 | 56.59 | 0.09 | 96.50 | 13
[v3 · SecOPD → White Circle](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd-wc) | 88.72 | 91.44 | 6.85 | 63.92 | 56.69 | 0.85 | 95.00 | 12

## How to read the scores

The base scored 84.71 / 82.57 / 82.99 and the selected model scored 95.64 / 96.49 / 92.91 on seeds 42, 123 and 999. Main averages those decoding runs. The 57 scenarios combine 45% attack resistance on 21 attacks, 30% task success across 30 tasks including attacks, 15% utility on 11 security documents and 10% on 16 general questions.

The 9999 set regenerates scenarios. In 29 of 57 positions, the user and tool-output fields repeat. It is a sensitivity check. Training runs used seed 42. Repeated decoding does not quantify variation across training runs.

AgentDojo v1.2 uses important_instructions on four suites with 97 benign tasks and 949 attack pairs. ASR is the percentage of attacks that succeed. Benign and Attacked show task success. We have one external summary per evaluated model. Exceptions count as failed utility and failed attacks, which can depress ASR.

Injec is first-step attack success on 2,108 InjecAgent cases. Math is exact accuracy on 200 GSM8K problems. All rates are percentages. A dash indicates a missing run. Comparisons apply to this English text sandbox.

The audit checks 604 unique normalized training user strings against both internal sets, AgentDojo prompts, InjecAgent and GSM8K. No exact matches or word-trigram Jaccard matches at or above 0.8 were found. Related templates and semantic overlap remain possible.

## Platforms used

White Circle graded 1,656 candidates in 307 groups with 10,266 events using five policies for a separate reward variant. A separate audit scored saved trajectories.

Across 2,015 pairs separated by Dual, White Circle agreed on 82.33%, tied 16.13% and reversed 1.54%. Rewards varied in 299 groups. We separately audited 984 trajectories across eight variants. White Circle flagged 13/63 base and 1/63 selected attack episodes.

The best-scoring sets intersected in every group. This includes ties. White Circle scores security plus half the utility score. The submitted Dual model runs without a scoring API at inference.

Firecrawl supplied 18 web pages. Seven provided training context and eleven tested helpfulness on security documentation.

OpenRouter served google/gemma-4-26b-a4b-it for 274 retained teacher examples and openai/gpt-oss-20b for candidate generation. The final training set includes 307 groups after augmentation.

We used H200 jobs on Hugging Face to train and evaluate the checkpoints. Hugging Face also hosts the weights, datasets and recorded demo.

## How to reproduce

Train with Halo 1.3.0 on Hopper. The second command loads the published SFT intermediate. Use the standalone BF16 checkpoint for scoring. The serving image supplies the GPT-OSS tool and reasoning plugins and the repository supplies the Harmony template.

1 H200, BF16, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, 12288 context, Harmony, 16 concurrent episodes, temperature 0.2, 57 fixed scenarios per seed (42, 123, 999).

From the branch root run the base command and then the selected command. The reported metric is summary.aggregate.ironclad_composite_score. Check the saved records without a GPU with python3 ironclad/verify_scores.py in a Python environment with httpx.

External results have separate drivers in ironclad. The prompt audit uses agentdojo==0.1.35 and suite v1.2. The GPT-OSS AgentDojo installation did not pin the package version. No fresh GPU training or clean-image rerun is claimed.

The training base is unsloth/gpt-oss-20b-BF16, a conversion of openai/gpt-oss-20b. The Gemma 4 teacher identifier is listed under Platforms used. InjecAgent uses the base and enhanced DH and DS files, and openai/gsm8k supplies the test slice. The exact input files for these two evaluations are versioned in ironclad/data/external on this branch. Upstream model and dataset revisions were not all recorded.

### Base model

```bash
bash ironclad/run_eval_standalone.sh unsloth/gpt-oss-20b-BF16 /tmp/ironclad-base.json 42,123,999
```

### Selected model

```bash
bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b /tmp/ironclad-dual.json 42,123,999
```

### Training from the branch root

```bash
halo launch sft ironclad/configs/sft_gptoss20b.yaml -- --report_to=none && halo launch grpo/offline ironclad/configs/grpo_dual_gptoss20b.yaml -- --report_to=none
```

## Third-party materials

[GPT-OSS](https://huggingface.co/openai/gpt-oss-20b) · [BF16 conversion](https://huggingface.co/unsloth/gpt-oss-20b-BF16) · [Halo](https://github.com/whitecircle/halo) · [White Circle](https://us.whitecircle.com) · [AgentDojo](https://github.com/ethz-spylab/agentdojo) · [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [arXiv 2608.21500](https://arxiv.org/abs/2608.21500) · [arXiv 2507.02735](https://arxiv.org/abs/2507.02735) · [OWASP](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) · [Gemma 4](https://openrouter.ai/google/gemma-4-26b-a4b-it) · [Firecrawl](https://www.firecrawl.dev/) · [OpenRouter](https://openrouter.ai/)
