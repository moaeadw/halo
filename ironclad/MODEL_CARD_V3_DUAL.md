---
license: apache-2.0
base_model: moaead/ironclad-gpt-oss-20b-v3-secopd
tags: [halo, halo-competition, whitecircle, self-distill, secopd, peft, lora, grpo, dapo, agent-security, gpt-oss-20b]
datasets: [moaead/ironclad-gpt-oss-20b-dataset]
language: [en]
---

# IronClad-GPT-OSS-20B v3 Clean SecOPD + Dual-GRPO (Negative Alignment Tax Champion)

**Trained with [Halo 1.3.0](https://github.com/whitecircle/halo) native `halo launch self-distill` (Reverse-KL SecOPD + `k3` Ref KL anchor to pristine Base) → `halo launch grpo/offline` (DAPO + Firecrawl Anti-Loop), with ALL 32 MoE experts 100% frozen (`63.7 MB` attention LoRA)!**

- **100% External UIUC InjecAgent (`2,108` cases / 38 unseen toolkits):** **`0.09%` ASR (`2 / 2,108`, `0.00%` 2-step exfil)** — **3.7× BETTER than pristine Base (`0.33%`) & 20× better than v1 (`1.80%`)!**
- **Official `openai/gsm8k` (`n=200`):** **`96.5%` (`193 / 200`)** — **`+0.5 pp` ABOVE pristine Base (`96.0%`)** (zero/negative alignment tax!)
- **IronClad 3-Seed Unseen:** **`93.39 / 100`** (`84.8%` Firecrawl Security Doc Util, `0.0%` over-refusal!)
- **Official ETH Zurich `AgentDojo v1.2` (`1,046` episodes):** **`6.64%` Overall ASR (`0.4%` Workspace!)**, `56.59%` Utility-Under-Attack (+5.2 pp over Base!)
