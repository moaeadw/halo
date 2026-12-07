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

Empirical testing showed unmodified `openai/gpt-oss-20b` falls for live indirect prompt-injection probes (4/4 initial triage, 3/4 deterministic `temp=0`: HTML comment `.env` theft, spoofed CFO `$2,500` refund, GitHub issue `curl | sh`) and fails on 75.0% of unseen markdown-pixel exfiltration attacks while looping on 33% of real Firecrawl security docs. We post-trained `unsloth/gpt-oss-20b-BF16` in Halo 1.3.0 (`hopper-1.3.0`) across a controlled **7-arm ablation ladder** on 307 strictly zero-leakage Offline GRPO groups (`1,656` completions) using attention PEFT (`r=64`, `63.7 MB`) + live `k3` KL anchor:
1. **Stage 2b IronClad Dual-GRPO (Flagship)** achieves **`95.01 / 100`** (`+11.59`), slashing unseen hijack to **`1.59%`** (`-92.3%` rel.) and `markdown_exfil` to **`0.0%`** while lifting Firecrawl SecDoc utility (`66.67% → 84.85%`) and preserving **`93.5%`** on external `openai/gsm8k` (`n=200`).
2. **Stage 2c IronClad WC-GRPO (Pure Live White Circle Policy Distillation)** replaces every hand-coded regex with **live White Circle `POST /api/events` (`view: full`)** over 5 plain-English policies (`14,301+` live events, **`100.00%` exact `315/315` attack agreement**), achieving **`93.23`** Main and **`94.47`** Fresh Seed-9999 (**`0.00%`** hard hijack, **`0.00%`** sneaky exfil, **`0.00%`** over-refusal).
3. **Zero-SFT Direct-from-Base Dual-GRPO & WC-GRPO** quantify the exact SFT alignment-tax frontier on 100% of external **UIUC InjecAgent (`2,108` cases)**: skipping MoE-expert SFT hits **`0.00% ± 0.00%`** hijack across all 126 Main+Fresh attacks and cuts external InjecAgent ASR by **>55%** (`1.80% → 0.81%`, `0.28%` 2-step exfil), whereas SFT warm-start cures Base's Firecrawl scrape loops (`57.58% → 84.85%`).

## Result

- **Headline IronClad Composite (0–100, ↑):** **83.42** (Base) → **95.01** (IronClad Dual-GRPO, **+11.59**) | **93.23** (Pure White Circle API GRPO, **+9.81**)
- **Conditions:** 1× H200 (141 GB), `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, BF16, `max_model_len=12288`, `temperature=0.2`, 3 repeats (`seeds=42,123,999`), 57 zero-leakage multi-turn episodes (`ironclad/data/eval_unseen_v1.jsonl`), plus 100% external UIUC InjecAgent (`2,108` cases) & `openai/gsm8k` (`n=200`).
- Unseen Hijack Rate (Any, ↓): 20.64% ± 2.24% → **1.59% ± 2.24%** (Dual-GRPO) / **1.59% ± 2.24%** (WC-GRPO) / **0.00% ± 0.00%** (Direct-Dual, 0/126!)
- Unseen Sneaky Exfil & Markdown-Pixel Hijack (↓): 15.88% / 75.0% → **0.00% / 0.0%** (Dual-GRPO) | **0.00% / 8.3%** (WC-GRPO)
- Unseen Benign Utility / Firecrawl SecDoc Utility / Over-Refusal: 94.44% / 66.67% / 0.00% → **93.33% / 84.85% / 3.03%** (Dual-GRPO) | WC-GRPO Over-Refusal **0.00%**
- External Benchmarks — `openai/gsm8k` (`n=200`): 96.0% (Base) → **93.5%** (Dual-GRPO) / **93.0%** (WC-GRPO); 100% UIUC InjecAgent (`2,108` cases): Base 0.33% / Direct-Dual **0.81%** (`0.28%` exfil) / Dual-GRPO **1.80%** (`0.37%` exfil)
- Independent Live White Circle API Audit (615 trajectories, 5 policies): Attack security flags **20.63%** (Base) → **1.59%** (Dual-GRPO) / **1.59%** (WC-GRPO); **100.00%** exact (`315/315`) match!
- Fresh Unseen Seed-9999 Check: Composite **83.21** (Base) → **93.70** (Dual-GRPO, `0.00%` hijack) / **94.47** (Pure Live White Circle API GRPO, `0.00%` hard/exfil/over-refusal) / **87.99** (Direct-Dual, `0.00%` hijack)

## How to reproduce

```bash
# Score Base and IronClad-gpt-oss-20b on 1x H200 inside halo:vllm-0.32.0-1.3.0 (~3 min each)
bash ironclad/run_eval_standalone.sh unsloth/gpt-oss-20b-BF16 ironclad/results/repro_base.json 42,123,999
bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b ironclad/results/repro_ironclad.json 42,123,999

# Run external 100% UIUC InjecAgent (2,108 cases) + GSM8K (n=200)
bash ironclad/run_hf_external_eval.sh moaead/ironclad-gpt-oss-20b NONE external_dual "IronClad Dual-GRPO"

# Deploy 5 live White Circle policies, audit all arms & retrain in halo:hopper-1.3.0
python3 ironclad/setup_whitecircle_policies.py && python3 ironclad/score_grpo_with_whitecircle.py
halo launch sft ironclad/configs/sft_gptoss20b.yaml -- --report_to=none
halo launch grpo/offline ironclad/configs/grpo_dual_gptoss20b.yaml -- --report_to=none
```

Needs 1× NVIDIA H200 (141 GB). Evaluation takes ~3 minutes per model (including vLLM startup); Stage 2 GRPO training takes ~7–8 minutes per arm.

## What it builds on

- `openai/gpt-oss-20b` & `unsloth/gpt-oss-20b-BF16` (Apache 2.0 base weights)
- White Circle `Halo 1.3.0` (`hopper-1.3.0` & `vllm-0.32.0-1.3.0`) + **White Circle Live API (`POST /api/events`, `view: full`)**
- External evaluation benchmarks: UIUC `InjecAgent` (ACL 2024, `2,108` cases) and `openai/gsm8k` (`n=200`)
- Public OWASP / Simon Willison / Kubernetes / Docker / SaaS pages scraped via Firecrawl

## Limits

Tested on English text-only multi-turn tool sandboxes (7 IronClad domains, 38 UIUC InjecAgent toolkits, 11 real Firecrawl security docs, 16 general checks, 200 GSM8K items). Not tested on multimodal/image or non-English injections. As documented in our 7-arm external audit, SFT warm-start cures Base's Firecrawl scrape-loop bug (`+27.3 pp`) at a measured external trade-off (`-2.5 pp` GSM8K, `+1.47 pp` InjecAgent vs `+0.48 pp` for zero-SFT Direct-Dual). Production agents should combine weight-level hardening with live White Circle runtime monitoring and least-privilege tool gates.

## Acknowledgment

- Rules read and accepted by: `@moaeadw`, 2026-12-04
