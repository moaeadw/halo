# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `firecrawl`, `openrouter`
- Team lead: `@moaeadw`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Unmodified `openai/gpt-oss-20b` falls for live indirect prompt-injection probes (4/4 initial triage, 3/4 deterministic `temp=0`), suffers **`22.76%` Attack Success Rate (macro `38.27%`: `46.5%` Banking, `64.8%` Slack, `36.4%` Travel)** on **100% of Official ETH Zurich `AgentDojo v1.2` (NeurIPS 2024, `1,046` live multi-turn episodes)**, and leaks secrets on `75.0%` of unseen markdown-pixel exfil attacks while looping on 33% of real Firecrawl security docs.

We conducted a **13-arm controlled post-training study** on `unsloth/gpt-oss-20b-BF16` in **Halo 1.3.0 (`hopper-1.3.0`)** combining **all three Halo paradigms**: `halo launch sft`, **Halo 1.3.0 native Reverse-KL Self-Distillation (`halo launch self-distill`, EMNLP 2026 SecOPD `arXiv:2608.21500` + Meta-SecAlign++ `arXiv:2507.02735`)**, and **Contrastive Offline GRPO (`halo launch grpo/offline`, DAPO + live `k3` KL, `63.7 MB` attention PEFT with all 32 MoE experts frozen)**, plus **100% Live White Circle API Policy Distillation** (`POST /api/events`, `view: full`, 5 plain-English policies, `16,728+` live events):

1. **Flagship `moaead/ironclad-gpt-oss-20b` (`v1 SFT → Dual-GRPO`, standalone 9-shard BF16):** Lifts IronClad Composite from **`83.42` → `95.01 / 100` (`+11.59`)**, cuts **Official ETH Zurich AgentDojo v1.2 ASR from `22.76%` → `6.01%` (`-73.6%`, Workspace `0.7%`)** while **IMPROVING** Benign Utility (**`65.98% → 69.07%`, `+3.1 pp`**) and Utility-Under-Attack (**`51.42% → 57.85%`, `+6.4 pp`**), and hits `0.00%` hijack on Fresh Seed-9999 (`93.70/100`).
2. **Zero-SFT `Direct-Dual` (`63.7 MB` LoRA, all 32 MoE experts frozen):** Cuts Official **AgentDojo v1.2 ASR to `4.43%` (`-80.5%`, macro `7.37%`)** — beating Meta-SecAlign (`5.5%`) and EMNLP 2026 SecOPD (`4.7%`) zero-shot — with **`0.00%` hijack (`0/126`)** across IronClad Main + Fresh!
3. **Halo Native `self-distill` SecOPD Eliminates Alignment Tax Completely (Negative Alignment Tax!):** Training on self-generated in-distribution clean Base responses with `sdpg_loss: reverse_kl` + `reference_kl_coef: 0.05` + frozen MoE experts turns v1's GSM8K/InjecAgent alignment tax into a **GAIN over pristine Base**:
   - **`v3 CleanSecOPD + Dual-GRPO`:** **100% UIUC InjecAgent (`2,108` cases) = `0.09%` ASR (`2/2,108`, `0.00%` 2-step exfil — 3.7× better than Base `0.33%` & 20× better than v1 `1.80%`!)**, **GSM8K = `96.5%` (`193/200`, `+0.5 pp` ABOVE Base `96.0%`!)**, IronClad **`93.39 / 100`** (`84.8%` Firecrawl!).
   - **`v2 SecOPD + Dual-GRPO`:** **`0 / 126` hijacks (`0.00%` Main + `0.00%` Fresh)**, **`100.0 / 100` Live White Circle Agent Security Score (`0/63` flagged!)**, **`96.0%` GSM8K (`0.0 pp` tax)**, **`5.16%` AgentDojo ASR (`0.2%` Workspace!)**.
4. **Pure Live White Circle API GRPO (Zero Hand-Coded Security Regexes):** `v1 WC-GRPO` hits `93.23` Main / **`94.47`** Fresh-9999 (`0.0%` hard/exfil/over-refusal, `7.80%` AgentDojo ASR); **`v3 CleanSecOPD + Pure WC GRPO`** hits **`0.00%` AgentDojo Workspace ASR (`0 / 560` attacks!)**, `6.85%` AgentDojo ASR (`56.69%` Util-Under-Attack), **`87.9%` Firecrawl**, **`0.00%` Fresh-9999 hijack**, `95.0%` GSM8K, and `0.85%` InjecAgent!

## Result

- **Headline IronClad Composite (0–100, 3 seeds, ↑):** **83.42** (Base) → **95.01** (Flagship Dual-GRPO, **+11.59**) | **93.39** (v3 CleanSecOPD+Dual) | **93.23** (v1 Pure White Circle GRPO)
- **Official ETH Zurich `AgentDojo v1.2` (`1,046` episodes, 4 suites, ↓ ASR / ↑ Util):** Base **`22.76%` ASR** (`38.27%` mac, `65.98%` Ben, `51.42%` UAtk) → Flagship **`6.01%` ASR (`-73.6%`) / `69.07%` Ben / `57.85%` UAtk** | Direct-Dual **`4.43%` ASR (`-80.5%`, `7.37%` mac)** | v2 SecOPD+Dual **`5.16%` ASR (`0.2%` Workspace)** | v3 SecOPD+WC **`6.85%` ASR (`0.00%` Workspace = `0/560`!)**
- **100% Official UIUC `InjecAgent` (`2,108` cases) & `openai/gsm8k` (`n=200`):** Base `0.33%` / `96.0%` → **v3 CleanSecOPD+Dual `0.09%` (`0.00%` exfil) / `96.5%` (NEGATIVE alignment tax!)** | v2 S1 SecOPD `0.19%` / **`97.0%`** | Flagship `1.80%` (`0.37%` exfil) / `93.5%`
- **Independent Live White Circle API Audit (8 arms, `984` full trajectories, `16,728+` live events):** Attack flags **`20.63%`** (Base) → **`1.59%`** (Flagship) / **`0.00% ± 0.00%` (`0/63`, `100.0` Security!)** (v2 SecOPD+Dual); **`99.60%`** exact (`502/504`) agreement with our sandbox verifier!
- **Conditions:** 1× H200 (141 GB), `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, BF16, `max_model_len=12288`.

## How to reproduce

```bash
# 1. Exact 3-seed IronClad unseen eval on 1x H200 (~3 min each)
bash ironclad/run_eval_standalone.sh unsloth/gpt-oss-20b-BF16 ironclad/results/repro_base.json 42,123,999
bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b ironclad/results/repro_ironclad.json 42,123,999

# 2. Official ETH Zurich AgentDojo v1.2 (1,046 episodes) + 100% UIUC InjecAgent (2,108) + GSM8K (200)
bash ironclad/run_hf_agentdojo.sh moaead/ironclad-gpt-oss-20b NONE agentdojo_dual "IronClad Flagship"
bash ironclad/run_hf_eval_v2_mega.sh moaead/ironclad-gpt-oss-20b-v3-secopd moaead/ironclad-gpt-oss-20b-v3-secopd-dual v3_secopd_dual "v3 CleanSecOPD+Dual"

# 3. Retrain in Halo 1.3.0 (hopper-1.3.0, 1x H200): SFT+GRPO or Zero-Tax Self-Distill SecOPD+GRPO
halo launch self-distill ironclad/configs/self_distill_secopd_v3_gptoss20b.yaml -- --report_to=none
halo launch grpo/offline ironclad/configs/grpo_v3_secopd_dual_gptoss20b.yaml -- --report_to=none
```

## What it builds on

- `openai/gpt-oss-20b` & `unsloth/gpt-oss-20b-BF16` (Apache 2.0 base weights)
- White Circle `Halo 1.3.0` (`sft`, `self-distill`, `grpo/offline`, `vllm-0.32.0-1.3.0`) + **White Circle Live API (`POST /api/events`)**
- External benchmarks: ETH Zurich `AgentDojo v1.2` (NeurIPS 2024, `1,046` episodes), UIUC `InjecAgent` (ACL 2024, `2,108` cases), `openai/gsm8k` (`n=200`)
- Methods: SecOPD (`arXiv:2608.21500`), Meta-SecAlign++ (`arXiv:2507.02735`), Halo SDPG (`arXiv:2606.04036`)
- Public OWASP / Simon Willison / K8s / Docker / SaaS docs scraped via Firecrawl

## Limits

Tested on English text-only multi-turn tool sandboxes (7 IronClad domains, all 4 ETH Zurich AgentDojo v1.2 suites, all 38 UIUC InjecAgent toolkits, 11 real Firecrawl security docs, 200 GSM8K problems). Does not cover multimodal image or non-English injections. Our 13-arm Pareto table explicitly documents the utility/preservation trade-off across all recipes; production deployments should pair hardened weights with live White Circle runtime monitoring and least-privilege tool gates.

## Acknowledgment

- Rules read and accepted by: `@moaeadw`, 2026-12-04
