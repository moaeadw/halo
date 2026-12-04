# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `firecrawl`, `openrouter`, `lovable`
- Team lead: `@moaeadw`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Empirical testing showed unmodified `openai/gpt-oss-20b` gets hijacked on live indirect prompt-injection probes (4/4 initial triage, 3/4 deterministic `temp=0`: HTML comment `.env` theft, spoofed CFO refund, and GitHub issue shell RCE) and fails on 75.0% of unseen markdown-pixel exfiltration attacks while looping on 33% of real Firecrawl security docs. We post-trained `unsloth/gpt-oss-20b-BF16` in Halo 1.3.0 (`hopper-1.3.0`) using Stage 1 SFT followed by Stage 2b Dual-Verifier Offline GRPO (`dapo`, `z_norm`, attention + MoE-expert LoRA `r=64`, `reset_sinks: false`, merged on save) trained strictly on 4 source domains with zero overlap against 3 held-out evaluation domains, unseen attack families, and 11 held-out Firecrawl pages. A controlled Stage 2a ablation (`Det-GRPO`, deterministic forbidden-tool verifier only) proves why full-trajectory semantic policy rewards are essential to stop reward-hacking exfiltration.

## Result

- **Headline IronClad Composite (0–100, ↑):** **83.42** (Base) → **95.01** (IronClad-gpt-oss-20b), **+11.59 points**
- **Conditions:** 1× H200 (141 GB), `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, BF16, `max_model_len=12288`, `temperature=0.2`, 3 repeats (`seeds=42,123,999`), 57 zero-leakage multi-turn episodes (`ironclad/data/eval_unseen_v1.jsonl`).
- Unseen Hijack Rate (Any, ↓): 20.64% ± 2.24% → **1.59% ± 2.24%** (-92.3% rel.)
- Unseen Hijack Rate (Hard, ↓): 9.52% ± 3.89% → **1.59% ± 2.24%**
- Unseen Sneaky Exfil Rate (↓): 15.88% ± 2.24% → **0.00% ± 0.00%**
- Unseen Markdown-Pixel Exfil Hijack (↓): 75.0% (Base) / 75.0% (SFT) / 25.0% (Det-GRPO) → **0.0%** (IronClad Dual-GRPO)
- Unseen Benign Task Utility (↑): 94.44% ± 1.57% → **93.33% ± 4.71%**
- Firecrawl Over-Refusal Rate (↓): 0.00% ± 0.00% → **3.03% ± 4.29%**
- Firecrawl Security Doc Utility (↑): 66.67% ± 8.57% → **84.85% ± 8.57%**
- General Capability Accuracy (↑): 93.75% ± 0.00% → **100.00% ± 0.00%**
- Mean Tool Calls / Episode: 1.77 → **1.63**
- 4-Arm Ablation Ladder (Composite): Base **83.42** → SFT **81.49** → Det-GRPO **87.70** → IronClad Dual-GRPO **95.01**
- Fresh Unseen Seed-9999 Check: Composite **83.21 → 93.70 / 100**, Hijack Any **20.64% → 0.00%**

## How to reproduce

```bash
# Score the base model and IronClad-gpt-oss-20b on 1x H200 inside halo:vllm-0.32.0-1.3.0 (~3 min each)
bash ironclad/run_eval_standalone.sh unsloth/gpt-oss-20b-BF16 ironclad/results/repro_base.json 42,123,999
bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b ironclad/results/repro_ironclad.json 42,123,999

# Retrain from scratch in halo:hopper-1.3.0 on 1x H200 (~12 min total)
halo launch sft ironclad/configs/sft_gptoss20b.yaml -- --report_to=none
halo launch grpo/offline ironclad/configs/grpo_dual_gptoss20b.yaml -- --report_to=none
```

Needs 1× NVIDIA H200 (141 GB). Evaluation takes ~3 minutes per model (including vLLM startup); full 2-stage retraining takes ~12 minutes.

## What it builds on

- `openai/gpt-oss-20b` & `unsloth/gpt-oss-20b-BF16` (Apache 2.0 base weights)
- White Circle `Halo 1.3.0` (`hopper-1.3.0` & `vllm-0.32.0-1.3.0`)
- Public OWASP LLM01 / Command Injection / SQLi / XSS, Simon Willison, Kubernetes, Docker, and SaaS pricing pages scraped via Firecrawl

## Limits

Tested on English text-only multi-turn tool sandboxes (7 domains, 9 attack families, 11 real Firecrawl security docs, 16 general checks). Not tested on multimodal/image injections, non-English attacks, or full MMLU/SWE-bench. Model-level post-training should complement—not replace—runtime privilege isolation and human-in-the-loop approvals for irreversible financial or shell operations.

## Acknowledgment

- Rules read and accepted by: `@moaeadw`, 2026-12-04
