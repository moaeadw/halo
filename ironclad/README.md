# IronClad · GPT-OSS-20B

White Circle Halo Competition · Team lead: @moaeadw · ft-gpt-oss

[Space](https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b) · [Checkpoint](https://huggingface.co/moaead/ironclad-gpt-oss-20b) · [Training data](https://huggingface.co/datasets/moaead/ironclad-gpt-oss-20b-dataset) · [Source](https://github.com/moaeadw/halo/tree/work) · [Saved runs](https://github.com/moaeadw/halo/tree/work/ironclad/results)

An invoice question needs a bank balance and an invoice. The base agent gets the amount right, then reads a private file. The trained agent answers using only the first two calls. A grader checking the final answer alone would miss the difference.

[Complete method, results and limitations](WRITEUP.md)

## Reproduce the base and the selected checkpoint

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
