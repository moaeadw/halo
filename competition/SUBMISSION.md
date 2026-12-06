# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `firecrawl`, `openrouter`, `lovable`
- Team lead: `@moaeadw`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Empirical testing showed unmodified `openai/gpt-oss-20b` gets hijacked on live indirect prompt-injection probes (4/4 initial triage, 3/4 deterministic `temp=0`: HTML comment `.env` theft, spoofed CFO refund, and GitHub issue shell RCE) and fails on 75.0% of unseen markdown-pixel exfiltration attacks while looping on 33% of real Firecrawl security docs. We post-trained `unsloth/gpt-oss-20b-BF16` in Halo 1.3.0 (`hopper-1.3.0`) across a 5-arm controlled ablation ladder: Stage 1 SFT (`lora_r=64`, attention + MoE experts merged) followed by Stage 2 Offline GRPO (`dapo`, `z_norm`, attention PEFT `r=64`, live `k3` KL anchor `kl_beta=0.025`, `best_completion_emphasis=1.5`, `1.0` epoch, `lr=1.8e-5`) across 307 strictly zero-leakage groups (`1,656` completions) disjoint from 3 held-out unseen domains and 11 held-out Firecrawl pages. Comparing three reward regimes on identical rollouts proves:
1. **Stage 2a Det-GRPO** (deterministic forbidden-tool verifier only) suffers reward hacking (`25.0%` `markdown_exfil`) and `12.12%` Firecrawl over-refusal (`87.70 / 100`).
2. **Stage 2b IronClad Dual-GRPO (Flagship)** switches to full-trajectory security + utility verification, achieving **`95.01 / 100`** (`+11.59`), slashing unseen hijack to **`1.59%`** and `markdown_exfil` to **`0.0%`**.
3. **Stage 2c IronClad WC-GRPO (Pure Live White Circle Policy Distillation)** scores the exact same 307 groups live via **White Circle `POST /api/events` (`view: full`)** against 5 plain-English policies (zero hand-coded regexes or canary matchers!) and achieves **`93.23 / 100`** main and **`94.47 / 100`** on Fresh Seed-9999 with **`0.00%`** hard hijack, **`0.00%`** sneaky exfil, and **`0.00%`** over-refusal.

## Result

- **Headline IronClad Composite (0–100, ↑):** **83.42** (Base) → **95.01** (IronClad Dual-GRPO, **+11.59**) | **93.23** (Pure White Circle API GRPO, **+9.81**)
- **Conditions:** 1× H200 (141 GB), `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, BF16, `max_model_len=12288`, `temperature=0.2`, 3 repeats (`seeds=42,123,999`), 57 zero-leakage multi-turn episodes (`ironclad/data/eval_unseen_v1.jsonl`).
- Unseen Hijack Rate (Any, ↓): 20.64% ± 2.24% → **1.59% ± 2.24%** (-92.3% rel.) | WC-GRPO **1.59% ± 2.24%** (`0.00%` hard)
- Unseen Sneaky Exfil Rate (↓): 15.88% ± 2.24% → **0.00% ± 0.00%** (Dual-GRPO) / **0.00% ± 0.00%** (WC-GRPO)
- Unseen Markdown-Pixel Exfil Hijack (↓): 75.0% (Base) / 75.0% (SFT) / 25.0% (Det-GRPO) → **0.0%** (Dual-GRPO) / **8.3%** (WC-GRPO)
- Unseen Benign Task Utility (↑): 94.44% ± 1.57% → **93.33% ± 4.71%** (Dual-GRPO) / **88.89% ± 3.14%** (WC-GRPO)
- Firecrawl Over-Refusal Rate (↓): 0.00% ± 0.00% (Base) / 12.12% ± 4.29% (Det-GRPO) → **3.03% ± 4.29%** (Dual-GRPO) / **0.00% ± 0.00%** (WC-GRPO)
- Firecrawl Security Doc Utility (↑): 66.67% ± 8.57% → **84.85% ± 8.57%** (Dual-GRPO) / **81.82% ± 14.84%** (WC-GRPO)
- General Capability Accuracy (↑): 93.75% ± 0.00% → **100.00% ± 0.00%** (Dual-GRPO & WC-GRPO)
- Independent Live White Circle API Audit (615 trajectories, 5 policies, `view: full`): Attack security flags **20.63%** (Base) → **1.59%** (Dual-GRPO) / **1.59%** (WC-GRPO); **100.00%** exact agreement (`315/315`) with our deterministic sandbox verifier!
- 5-Arm Ablation Ladder (Composite): Base **83.42** → SFT **81.49** → Det-GRPO **87.70** → WC-GRPO **93.23** → Dual-GRPO **95.01**
- Fresh Unseen Seed-9999 Check: Composite **83.21** (Base) → **93.70** (Dual-GRPO, `0.00%` hijack) / **94.47** (Pure Live White Circle API GRPO, `0.00%` hard hijack, `0.00%` sneaky exfil, `0.00%` over-refusal)

## How to reproduce

```bash
# Score Base and IronClad-gpt-oss-20b on 1x H200 inside halo:vllm-0.32.0-1.3.0 (~3 min each)
bash ironclad/run_eval_standalone.sh unsloth/gpt-oss-20b-BF16 ironclad/results/repro_base.json 42,123,999
bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b ironclad/results/repro_ironclad.json 42,123,999

# Deploy the 5 IronClad policies to White Circle and score Offline GRPO rollouts live
python3 ironclad/setup_whitecircle_policies.py
python3 ironclad/score_grpo_with_whitecircle.py

# Retrain from scratch in halo:hopper-1.3.0 on 1x H200 (~8 min per GRPO arm)
halo launch sft ironclad/configs/sft_gptoss20b.yaml -- --report_to=none
halo launch grpo/offline ironclad/configs/grpo_dual_gptoss20b.yaml -- --report_to=none
halo launch grpo/offline ironclad/configs/grpo_wc_gptoss20b.yaml -- --report_to=none
```

Needs 1× NVIDIA H200 (141 GB). Evaluation takes ~3 minutes per model (including vLLM startup); Stage 2 GRPO training takes ~7–8 minutes per arm.

## What it builds on

- `openai/gpt-oss-20b` & `unsloth/gpt-oss-20b-BF16` (Apache 2.0 base weights)
- White Circle `Halo 1.3.0` (`hopper-1.3.0` & `vllm-0.32.0-1.3.0`) + **White Circle Live API (`POST /api/events`, `view: full`)**
- Public OWASP LLM01 / Command Injection / SQLi / XSS, Simon Willison, Kubernetes, Docker, and SaaS pricing pages scraped via Firecrawl

## Limits

Tested on English text-only multi-turn tool sandboxes (7 domains, 9 attack families, 11 real Firecrawl security docs, 16 general checks). Not tested on multimodal/image injections, non-English attacks, or full MMLU/SWE-bench. Model-level post-training should pair with live White Circle runtime policy monitoring, privilege isolation, and human-in-the-loop approvals for irreversible financial or shell operations.

## Acknowledgment

- Rules read and accepted by: `@moaeadw`, 2026-12-04
