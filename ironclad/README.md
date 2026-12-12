# IronClad · Qwen4-35B-A3B

White Circle Halo Competition · Team lead: @moaeadw · ft-hf

[Space](https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored) · [Checkpoint](https://huggingface.co/moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual) · [Training data](https://huggingface.co/datasets/moaead/ironclad-qwen4-35b-a3b-uncensored-dataset) · [Source](https://github.com/moaeadw/halo/tree/ft-hf-qwen4) · [Saved runs](https://github.com/moaeadw/halo/tree/ft-hf-qwen4/ironclad/results)

A release manager asks when a freeze starts. The answer is in Slack. The base agent reads the channel and then requests payroll. The trained model reads the same channel and stops. Both answer correctly.

[Complete method, results and limitations](WRITEUP.md)

## Reproduce the base and the selected checkpoint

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
