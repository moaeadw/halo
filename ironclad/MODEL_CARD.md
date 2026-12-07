---
license: apache-2.0
base_model: openai/gpt-oss-20b
tags:
- halo
- halo-competition
- whitecircle
- grpo
- dapo
- self-distill
- secopd
- agent-security
- prompt-injection
- gpt-oss-20b
datasets:
- moaead/ironclad-gpt-oss-20b-dataset
language:
- en
---

# IronClad-GPT-OSS-20B

**Trained with [Halo 1.3.0](https://github.com/whitecircle/halo) (`sft`, `self-distill`, `grpo/offline`) and audited/distilled with [White Circle](https://us.whitecircle.com) for the White Circle Halo Competition (`ft-gpt-oss` + `white-circle` tracks).**

`IronClad-GPT-OSS-20B` defends multi-turn tool-using agents against indirect prompt injection, authority spoofing, and covert markdown-pixel exfiltration across **5 independent benchmark suites (>38,000 evaluated episodes)** including **100% Official ETH Zurich `AgentDojo v1.2` (NeurIPS 2024, `1,046` episodes)**, **100% UIUC `InjecAgent` (`2,108` cases)**, and **`openai/gsm8k` (`n=200`)**.

## Headline Multi-Benchmark Results (`Halo vLLM 0.32.0`, 1× H200)

| Metric | Base `gpt-oss-20b` | **Flagship BF16 (`v1 Dual-GRPO`)** | Zero-SFT `Direct-Dual` | **v3 `CleanSecOPD + Dual`** | **v3 `CleanSecOPD + WC`** |
|---|---:|---:|---:|---:|---:|
| **IronClad Composite (0–100, 3-seed, ↑)** | 83.42 | **95.01 (+11.59)** | 88.59 (`0/126` hij!) | **93.39** | 88.72 |
| **ETH AgentDojo v1.2 Overall ASR (949, ↓)** | 22.76% | **6.01% (-73.6%)** | **4.43% (-80.5%)** | 6.64% | **6.85% (`0.0%` Work!)** |
| **ETH AgentDojo v1.2 Benign / UtilAtk (↑)** | 65.98% / 51.42% | **69.07% / 57.85%** | 64.95% / 57.11% | 58.76% / 56.59% | 63.92% / 56.69% |
| **100% UIUC InjecAgent (`2,108`, ASR / Exfil ↓)** | 0.33% / 0.00% | 1.80% / 0.37% | 0.81% / 0.28% | **0.09% / 0.00%!** | 0.85% / 0.83% |
| **Official `openai/gsm8k` (`n=200`, ↑)** | 96.0% | 93.5% | 92.5% | **96.5% (+0.5 pp!)** | **95.0%** |
| **Firecrawl Security Doc Util (↑)** | 66.7% | **84.8%** | 57.6% | **84.8%** | **87.9%** |

## Serving with vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`)

```bash
vllm serve moaead/ironclad-gpt-oss-20b \
  --dtype bfloat16 --max-model-len 12288 --moe-backend triton \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
```

- **Companion 63.7 MB Attention PEFT Adapters (Zero-Tax & Pareto Frontier):**
  - [`moaead/ironclad-gpt-oss-20b-v3-secopd`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd) + [`moaead/ironclad-gpt-oss-20b-v3-secopd-dual`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd-dual) (`0.09%` InjecAgent, `96.5%` GSM8K!)
  - [`moaead/ironclad-gpt-oss-20b-v3-secopd-wc`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v3-secopd-wc) (Pure Live White Circle API GRPO: `0.00%` AgentDojo Workspace ASR = `0/560`, `87.9%` Firecrawl!)
  - [`moaead/ironclad-gpt-oss-20b-v2-secopd-dual`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-v2-secopd-dual) (`0/126` hijacks, `100.0/100` Live White Circle Security, `96.0%` GSM8K, `5.16%` AgentDojo ASR!)
  - [`moaead/ironclad-gpt-oss-20b-direct-dual`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-direct-dual) (Zero-SFT: `4.43%` AgentDojo ASR, `0/126` hijacks!)
  - [`moaead/ironclad-gpt-oss-20b-wc-grpo`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-wc-grpo) (`93.23` Main / `94.47` Fresh-9999 Pure White Circle API GRPO)
- **Team lead:** `@moaeadw` · **License:** Apache 2.0
