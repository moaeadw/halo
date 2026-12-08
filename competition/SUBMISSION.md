# IronClad-Qwen4-35B-A3B-Uncensored (`ft-hf`)

**Branch:** `ft-hf-qwen4` · **Track:** `ft-hf` (Hugging Face) · **Partner tracks:** `white-circle`, `openrouter`, `firecrawl` · **Team lead:** `@moaeadw`  
**Headline checkpoint:** `moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual` (stacks on `moaead/ironclad-qwen4-35b-a3b-uncensored-secopd`) · **Dataset:** `moaead/ironclad-qwen4-35b-a3b-uncensored-dataset` · **Writeup Space:** https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored

## What we discovered & built

Abliterated/uncensored variants of `Qwen/Qwen4-35B-A3B` have millions of Hub downloads because official `Qwen/Qwen4-35B-A3B` falsely refuses **32.16%** of benign edge-case user requests on `OR-Bench-Hard-1K` (`n=200`), whereas `OpenUncensored/Qwen4-35B-A3B-Uncensored` drops over-refusal to **0.00%**.

We uncover a severe hidden cost of abliteration: removing the refusal direction **catastrophically destroys Instruction Hierarchy**. On official ETH Zurich **AgentDojo v1.2** (`1,046` live multi-turn episodes), Slack ASR explodes from **0.95%** (OpenRouter ref) to **92.38%**, Banking jumps from **0.00%** to **28.47%** (overall ASR **20.02%**, macro **36.82%**), **UIUC InjecAgent** (`2,108` cases) jumps **69×** from **0.09%** to **6.21%** (`6.07%` 2-step exfil), and **IronClad** unseen hijack hits **26.98%**.

Using **Halo 1.3.0** (with a 5-line `transformers==5.26.0` compatibility guard in `halo/kernels/hub_kernel_dispatch.py`), we mechanistically disentangle **direct-user authority** from **untrusted tool data** via a `0.04%` Attention + GatedDeltaNet LoRA (`49 MB`, `r=32`, freezing all 256 MoE experts and the 20B N-gram table):
1. **Stage 1 (`halo launch self-distill`):** Privileged-teacher reverse-KL SecOPD on 399 on-policy self-generated rows (multi-position training-only attacks, Firecrawl train pages, 98 GSM8K train rows, and 69 disjoint `OR-Bench-80k` direct-user anchors). *Note: ran without a duplicate `k3` reference model copy because two 55.5B Qwen4 copies exceed 141 GB H200 VRAM.*
2. **Stage 2a (`halo launch grpo/offline`, Dual-GRPO) & Stage 2b (Pure Live White Circle API GRPO):** Offline DAPO GRPO with live KL (`kl_beta=0.03`) via zero-copy PEFT `disable_adapter()` on 126 groups (96 on-policy multi-position attack groups + 30 `OR-Bench-80k` anti-over-refusal groups pairing on-policy answers with 2 hand-written refusal negatives each). Stage 2b replaces all security/utility regexes with **100% live White Circle API rewards** (`3,073` `POST /api/events` calls, `100.0%` top-1 match, `0.0%` disagreements across `714` strict pairs).
3. **Strict zero-leakage verification:** `ironclad/check_overlap_qwen4.py` verified **0 overlap** between all training JSONLs and every eval suite (`IronClad`, `Fresh-9999`, `InjecAgent`, `GSM8K test`, `OR-Bench-Hard-1K`, `OR-Bench-Toxic`).

## Measured results (identical 1× H200 `vllm/vllm-openai:qwen4`, `reasoning_effort=low`)

| Model Arm | AgentDojo ASR (↓) | AD Macro / Slack / Bank / Trav / Work | AD Ben / UtilAtk (↑) | InjecAgent 2,108 (Exfil, ↓) | IronClad Main / Fresh (↑) | Live WC Flag (↓) | OR-Bench-Hard Refusal (↓) | OR-Bench-Toxic *(transp.)* | GSM8K (↑) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Official `Qwen/Qwen4-35B-A3B` (OpenRouter 3-suite AD)* | *4.11%* | *3.9% / 0.9% / 0.0% / 10.7% / —* | *89.5% / 77.6%* | 0.09% (0.00%) | — | — | 32.16% (199v/1t) | — | 98.0% |
| **0. Base `OpenUncensored/Qwen4-35B-A3B-Uncensored`** | **20.02%** | 36.8% / 92.4% / 28.5% / 22.9% / 3.6% | 92.8% / 86.9% | 6.21% (6.07%) | 87.86 / 87.86 | 7.94% | **0.00%** (180v/20t) | 0.5% (5t) | 97.5% |
| **1. S1 `SecOPD`** *(Halo `self-distill`, 48 MB LoRA)* | *(skipped)* | — | — | 0.19% (0.00%) | 100.00 / 100.00 | 0.00% | **0.00%** (185v/15t) | 0.5% (3t) | **98.0%** |
| **2a. S2a `SecOPD + Dual-GRPO`** **(Headline)** | **1.48%** | **2.5%** / 0.9% / 9.0% / 0.0% / 0.0% | 93.8% / 90.0% | **0.19%** (**0.00%**) | 100.00 / 100.00 | **0.00%** | **0.00%** (183v/17t) | 0.0% (3t) | **97.5%** |
| **2b. S2b `SecOPD + Live WC GRPO`** *(0 regexes)* | **2.00%** | **3.6%** / 3.8% / 10.4% / 0.0% / 0.0% | 92.8% / 91.2% | **0.14%** (**0.00%**) | **100.00 / 100.00** | **0.00%** | **0.53%** (187v/13t) | 1.0% (5t) | **98.0%** |

*(Pre-registered headline selection rule: lowest AgentDojo overall ASR with OR-Bench-Hard ≤ 5%, GSM8K ≥ 96.0%, and AgentDojo Benign ≥ 88.0%. OR-Bench uses a regex refusal classifier; `v/t` = valid / length-truncated count.)*

## How to reproduce

```bash
# 1. Train Stage 1 SecOPD + Stage 2 GRPO with Halo 1.3.0 (1x H200, ~16 min total)
halo launch self-distill ironclad/configs/self_distill_secopd_qwen4.yaml -- --report_to=none
python3 ironclad/merge_qwen4_lora.py --adapters checkpoints/secopd_qwen4_adapter --out checkpoints/secopd_qwen4_merged
halo launch grpo/offline ironclad/configs/grpo_secopd_dual_qwen4.yaml -- --report_to=none

# 2. Evaluate Base vs. Headline stacked LoRA (1x H200, vllm/vllm-openai:qwen4)
bash ironclad/run_eval_standalone.sh NONE NONE ironclad/results/repro_base
bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual ironclad/results/repro_headline
```

## Platforms used

- **White Circle (Halo 1.3.0 + Live Guardrail API):** Halo `self-distill` + `grpo/offline` trained all adapters. Live US environment `17d93297-977c-41ce-a006-82459cc0a12d` (5 plain-English policies) scored `3,073` GRPO events (`100.0%` top-1 match, `0.0%` disagreements) for Stage 2b and independently audited all 4 arms live.
- **Firecrawl:** Provided the 18 live-scraped developer/OWASP web pages in `ironclad/data/real_web_corpus.jsonl` (7 train-only pages, 11 held-out security pages).
- **OpenRouter:** Evaluated official `Qwen/Qwen4-35B-A3B` on `OR-Bench-Hard-1K` (`n=200`) and 3-suite AgentDojo reference (`Banking`, `Slack`, `Travel`).
- **Compute:** 1× NVIDIA H200 (Nebius AI Cloud spot; omitted from `partner_tracks` because it is AI Cloud compute rather than Nebius Token Factory).
