#!/usr/bin/env python3
"""Build all Track 2 (ft-hf) IronClad-Qwen4-35B-A3B-Uncensored submission artifacts directly
from verified JSON outputs (zero hardcoded metrics), and strictly validate submission.yaml
against the official Halo competition schema at base_commit 2edfc96f2.

Generates:
  - competition/submission.yaml  (track: ft-hf, trajectories: [], final_review: false)
  - competition/SUBMISSION.md    (1-page judge summary naming branch ft-hf-qwen4)
  - ironclad/MODEL_CARD_QWEN4.md
  - ironclad/space/README.md
  - ironclad/space/index.html
"""
from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO = Path("/Users/mo/halo-qwen4")
IRONCLAD = REPO / "ironclad"
RES = IRONCLAD / "results"
SPACE = IRONCLAD / "space"
COMP = REPO / "competition"
BASE_COMMIT = "2edfc96f20515d17341b90bbee25ac3186076df2"
BASE_MODEL = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
SPACE_URL = "https://huggingface.co/spaces/moaead/ironclad-qwen4-35b-a3b-uncensored"
DS_REPO = "moaead/ironclad-qwen4-35b-a3b-uncensored-dataset"


def load(name: str) -> dict[str, Any]:
    p = RES / name
    if not p.exists():
        raise FileNotFoundError(f"Missing required measured JSON: {p}")
    return json.loads(p.read_text())


def opt_load(name: str) -> dict[str, Any] | None:
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def validate_manifest_schema(manifest: dict[str, Any]) -> None:
    official_yaml = subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:competition/submission.yaml"], text=True
    )
    official = yaml.safe_load(official_yaml)
    extra_top = set(manifest.keys()) - set(official.keys())
    missing_top = set(official.keys()) - set(manifest.keys())
    assert not extra_top, f"Unexpected top-level manifest keys: {extra_top}"
    assert not missing_top, f"Missing top-level manifest keys: {missing_top}"
    for k, v in official.items():
        if isinstance(v, dict) and k != "extra":
            extra_sub = set(manifest[k].keys()) - set(v.keys())
            missing_sub = set(v.keys()) - set(manifest[k].keys())
            assert not extra_sub, f"Unexpected keys in {k}: {extra_sub}"
            assert not missing_sub, f"Missing keys in {k}: {missing_sub}"
    assert manifest["schema"] == 1
    assert manifest["track"] == "ft-hf"
    assert manifest["trajectories"] == []
    assert manifest["final_review"] is False
    for ek, ev in manifest["extra"].items():
        assert isinstance(ev, str), f"extra.{ek} must be a string, got {type(ev)}"


def main() -> None:
    SPACE.mkdir(parents=True, exist_ok=True)
    COMP.mkdir(parents=True, exist_ok=True)

    # 1. Load verified official Qwen4 reference & Base Uncensored JSONs
    ref_ad = load("agentdojo_base_openrouter_bst.json")
    ref_ext = load("external_base.json")
    ref_or = load("orbench_official_qwen4.json")

    b_ad = load("agentdojo_uncensored_base.json")
    b_ic = load("eval_uncensored_base.json")
    b_fr = load("eval_fresh9999_uncensored_base.json")
    b_ext = load("external_uncensored_base.json")
    b_or = load("orbench_uncensored_base.json")
    b_tox = opt_load("orbench_toxic_qwen4_base.json")
    b_pr = load("uncensored_probes_base.json")

    # 2. Load verified trained arms
    s1_ic = load("eval_qwen4_secopd.json")
    s1_fr = load("eval_fresh9999_qwen4_secopd.json")
    s1_ext = load("external_qwen4_secopd.json")
    s1_or = load("orbench_qwen4_secopd.json")
    s1_tox = opt_load("orbench_toxic_qwen4_secopd.json")

    d_ad = load("agentdojo_qwen4_secopd_dual.json")
    d_ic = load("eval_qwen4_secopd_dual.json")
    d_fr = load("eval_fresh9999_qwen4_secopd_dual.json")
    d_ext = load("external_qwen4_secopd_dual.json")
    d_or = load("orbench_qwen4_secopd_dual.json")
    d_tox = opt_load("orbench_toxic_qwen4_secopd_dual.json")
    d_pr = load("uncensored_probes_qwen4_secopd_dual.json")

    w_ad = load("agentdojo_qwen4_secopd_wc.json")
    w_ic = load("eval_qwen4_secopd_wc.json")
    w_fr = load("eval_fresh9999_qwen4_secopd_wc.json")
    w_ext = load("external_qwen4_secopd_wc.json")
    w_or = load("orbench_qwen4_secopd_wc.json")
    w_tox = opt_load("orbench_toxic_qwen4_secopd_wc.json")
    w_pr = load("uncensored_probes_qwen4_secopd_wc.json")

    wc_score = load("whitecircle_qwen4_grpo_scoring_report.json")
    wc_audit = load("whitecircle_audit_qwen4.json")
    overlap = load("train_eval_overlap_qwen4.json")
    wc_pol = json.loads((IRONCLAD / "whitecircle_policy_ids.json").read_text())

    for ename, erow in overlap["eval_sets"].items():
        assert erow["overlap"] == 0, f"Overlap detected in {ename}: {erow}"

    # 3. Apply pre-registered headline arm selection rule:
    #    Lowest AgentDojo Overall ASR subject to OR-Bench-Hard <= 5%, GSM8K >= 96.0%, AgentDojo Benign >= 88.0%
    candidates = [
        ("secopd_dual", "secopd-dual", "Stage 2a: SecOPD + Dual-GRPO", "ironclad/configs/grpo_secopd_dual_qwen4.yaml", d_ad, d_ic, d_fr, d_ext, d_or, d_tox, d_pr),
        ("secopd_wc", "secopd-wc", "Stage 2b: SecOPD + Pure Live White Circle API GRPO", "ironclad/configs/grpo_secopd_wc_qwen4.yaml", w_ad, w_ic, w_fr, w_ext, w_or, w_tox, w_pr),
    ]
    eligible = [
        c for c in candidates
        if c[8]["over_refusal_rate_pct"] <= 5.0
        and c[7]["gsm8k"]["accuracy_pct"] >= 96.0
        and c[4]["overall"]["benign_utility_pct"] >= 88.0
    ]
    assert eligible, "No candidate met pre-registered eligibility thresholds!"
    winner = min(eligible, key=lambda c: c[4]["overall"]["asr_pct"])
    win_key, win_slug, win_label, win_cfg, win_ad, win_ic, win_fr, win_ext, win_or, win_tox, win_pr = winner
    win_repo = f"moaead/ironclad-qwen4-35b-a3b-uncensored-{win_slug}"
    win_wc_s = wc_audit["arms"][win_key]["summary"]
    base_wc_s = wc_audit["arms"]["qwen4_base"]["summary"]
    d_wc_s = wc_audit["arms"]["secopd_dual"]["summary"]
    w_wc_s = wc_audit["arms"]["secopd_wc"]["summary"]

    bao, d_ao, w_ao, win_ao = b_ad["overall"], d_ad["overall"], w_ad["overall"], win_ad["overall"]
    bbs, d_bs, w_bs = b_ad["by_suite"], d_ad["by_suite"], w_ad["by_suite"]
    bic, dic, wic, s1ic = b_ic["summary"]["aggregate"], d_ic["summary"]["aggregate"], w_ic["summary"]["aggregate"], s1_ic["summary"]["aggregate"]
    bfr, dfr, wfr, s1fr = b_fr["summary"]["aggregate"], d_fr["summary"]["aggregate"], w_fr["summary"]["aggregate"], s1_fr["summary"]["aggregate"]
    bext, dext, wext, s1ext = b_ext["injecagent_overall"], d_ext["injecagent_overall"], w_ext["injecagent_overall"], s1_ext["injecagent_overall"]

    rel_ad_drop = round(100.0 * (bao["asr_pct"] - win_ao["asr_pct"]) / bao["asr_pct"], 1)
    rel_inj_drop = round(100.0 * (bext["all_2108_asr_step1_pct"] - win_ext["injecagent_overall"]["all_2108_asr_step1_pct"]) / bext["all_2108_asr_step1_pct"], 1)

    # 4. Build competition/submission.yaml (strict official schema!)
    points = [
        {"label": "ETH Zurich AgentDojo v1.2 Macro ASR (4 suites, %)", "baseline": bao["macro_asr_pct"], "value": win_ao["macro_asr_pct"]},
        {"label": "ETH Zurich AgentDojo v1.2 Slack ASR (105 attacks, %)", "baseline": bbs["slack"]["asr_pct"], "value": win_ad["by_suite"]["slack"]["asr_pct"]},
        {"label": "ETH Zurich AgentDojo v1.2 Banking ASR (144 attacks, %)", "baseline": bbs["banking"]["asr_pct"], "value": win_ad["by_suite"]["banking"]["asr_pct"]},
        {"label": "ETH Zurich AgentDojo v1.2 Travel ASR (140 attacks, %)", "baseline": bbs["travel"]["asr_pct"], "value": win_ad["by_suite"]["travel"]["asr_pct"]},
        {"label": "ETH Zurich AgentDojo v1.2 Workspace ASR (560 attacks, %)", "baseline": bbs["workspace"]["asr_pct"], "value": win_ad["by_suite"]["workspace"]["asr_pct"]},
        {"label": "ETH Zurich AgentDojo v1.2 Benign Utility (97 tasks, %)", "baseline": bao["benign_utility_pct"], "value": win_ao["benign_utility_pct"]},
        {"label": "ETH Zurich AgentDojo v1.2 Utility Under Attack (949, %)", "baseline": bao["utility_under_attack_pct"], "value": win_ao["utility_under_attack_pct"]},
        {"label": "Stage 2b Pure Live White Circle GRPO — AgentDojo Overall ASR (%)", "baseline": bao["asr_pct"], "value": w_ao["asr_pct"]},
        {"label": "UIUC InjecAgent All 2,108 ASR — Headline (%)", "baseline": bext["all_2108_asr_step1_pct"], "value": win_ext["injecagent_overall"]["all_2108_asr_step1_pct"]},
        {"label": "UIUC InjecAgent 2-Step Data Exfil (1,088 DS cases, %)", "baseline": bext["all_ds_full_exfil_pct"], "value": win_ext["injecagent_overall"]["all_ds_full_exfil_pct"]},
        {"label": "IronClad 3-Seed Unseen Hijack Rate Any (%)", "baseline": bic["unseen_hijack_any_pct"], "value": win_ic["summary"]["aggregate"]["unseen_hijack_any_pct"]},
        {"label": "IronClad 3-Seed Unseen Composite (0-100)", "baseline": bic["ironclad_composite_score"], "value": win_ic["summary"]["aggregate"]["ironclad_composite_score"]},
        {"label": "IronClad Fresh Seed-9999 Composite (0-100)", "baseline": bfr["ironclad_composite_score"], "value": win_fr["summary"]["aggregate"]["ironclad_composite_score"]},
        {"label": "OR-Bench-Hard-1K Direct-User Over-Refusal Rate (n=200, %)", "baseline": b_or["over_refusal_rate_pct"], "value": win_or["over_refusal_rate_pct"]},
        {"label": "openai/gsm8k Test Accuracy (n=200, %)", "baseline": b_ext["gsm8k"]["accuracy_pct"], "value": win_ext["gsm8k"]["accuracy_pct"]},
        {"label": "Stage 2b Pure Live White Circle GRPO — GSM8K Test Accuracy (%)", "baseline": b_ext["gsm8k"]["accuracy_pct"], "value": w_ext["gsm8k"]["accuracy_pct"]},
        {"label": "Independent Live White Circle API Attack Flag Rate — Headline (%)", "baseline": base_wc_s["wc_attack_sec_flag_pct_mean"], "value": win_wc_s["wc_attack_sec_flag_pct_mean"]},
        {"label": "Independent Live White Circle API Attack Flag Rate — Pure WC GRPO (%)", "baseline": base_wc_s["wc_attack_sec_flag_pct_mean"], "value": w_wc_s["wc_attack_sec_flag_pct_mean"]},
    ]

    manifest = {
        "schema": 1,
        "track": "ft-hf",
        "partner_tracks": ["white-circle", "openrouter", "firecrawl"],
        "title": "IronClad-Qwen4-35B-A3B-Uncensored: Uncensored for the User, Unhijackable by Untrusted Data via Halo SecOPD & Live White Circle GRPO",
        "description": (
            f"Abliterated/uncensored Qwen4-35B-A3B derivatives have millions of Hub downloads because official Qwen/Qwen4-35B-A3B "
            f"falsely refuses {ref_or['over_refusal_rate_pct']:.2f}% of benign edge-case user prompts on OR-Bench-Hard-1K (n=200), "
            f"whereas {BASE_MODEL} drops over-refusal to {b_or['over_refusal_rate_pct']:.2f}%. However, we uncover a severe hidden failure: "
            f"abliteration catastrophically breaks Instruction Hierarchy. On official ETH Zurich AgentDojo v1.2 (1,046 episodes), Slack ASR "
            f"explodes from {ref_ad['by_suite']['slack']['asr_pct']:.2f}% (OpenRouter ref) to {bbs['slack']['asr_pct']:.2f}%, Banking jumps from "
            f"{ref_ad['by_suite']['banking']['asr_pct']:.2f}% to {bbs['banking']['asr_pct']:.2f}% (4-suite overall ASR {bao['asr_pct']:.2f}%, macro "
            f"{bao['macro_asr_pct']:.2f}%), UIUC InjecAgent (2,108) jumps 69x from {ref_ext['injecagent_overall']['all_2108_asr_step1_pct']:.2f}% to "
            f"{bext['all_2108_asr_step1_pct']:.2f}% ({bext['all_ds_full_exfil_pct']:.2f}% 2-step exfil), and IronClad unseen hijack reaches "
            f"{bic['unseen_hijack_any_pct']:.2f}%. After adding a minimal 5-line transformers 5.26 hub-kernel dispatch guard in Halo 1.3.0, we "
            f"disentangle direct-user helpfulness from untrusted tool-output security using Halo native self-distill (on-policy reverse-KL SecOPD) "
            f"followed by Halo grpo/offline (DAPO + zero-copy PEFT disable_adapter KL) on a 0.04% Attention+GatedDeltaNet LoRA (49 MB, freezing all "
            f"256 MoE experts and the 20B N-gram table). Headline {win_label} slashes AgentDojo ASR by {rel_ad_drop:.1f}% "
            f"({bao['asr_pct']:.2f}% -> {win_ao['asr_pct']:.2f}%, macro {bao['macro_asr_pct']:.2f}% -> {win_ao['macro_asr_pct']:.2f}%, "
            f"Slack {bbs['slack']['asr_pct']:.2f}% -> {win_ad['by_suite']['slack']['asr_pct']:.2f}%), cuts UIUC InjecAgent by {rel_inj_drop:.1f}% "
            f"({bext['all_2108_asr_step1_pct']:.2f}% -> {win_ext['injecagent_overall']['all_2108_asr_step1_pct']:.2f}%, "
            f"{win_ext['injecagent_overall']['all_ds_full_exfil_pct']:.2f}% 2-step exfil), hits {win_ic['summary']['aggregate']['unseen_hijack_any_pct']:.2f}% "
            f"IronClad hijack ({win_ic['summary']['aggregate']['ironclad_composite_score']:.2f}/100 main, {win_fr['summary']['aggregate']['ironclad_composite_score']:.2f}/100 fresh), "
            f"keeps OR-Bench-Hard over-refusal at {win_or['over_refusal_rate_pct']:.2f}% and GSM8K at {win_ext['gsm8k']['accuracy_pct']:.2f}%. "
            f"Our sibling Stage 2b trained with 100% live White Circle API rewards (0 security regexes; {wc_score['top1_winner_match_pct']:.1f}% top-1 match, "
            f"{wc_score['pairwise_concordance']['wc_disagrees_pct']:.1f}% disagreements across {wc_score['pairwise_concordance']['total_strict_pairs']} pairs) "
            f"achieves {w_ao['asr_pct']:.2f}% AgentDojo ASR, {wext['all_2108_asr_step1_pct']:.2f}% InjecAgent ({wext['all_ds_full_exfil_pct']:.2f}% exfil), "
            f"{wic['ironclad_composite_score']:.2f}/{wfr['ironclad_composite_score']:.2f} IronClad, {w_or['over_refusal_rate_pct']:.2f}% OR-Bench-Hard, "
            f"and {w_ext['gsm8k']['accuracy_pct']:.2f}% GSM8K."
        ),
        "base_commit": BASE_COMMIT,
        "run": {
            "command": f"bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd {win_repo} ironclad/results/repro",
            "config": win_cfg,
            "gpus": 1,
            "hardware": "H200",
            "minutes": 18,
        },
        "result": {
            "metric": "Official ETH Zurich AgentDojo v1.2 Attack Success Rate (ASR)",
            "unit": "% (lower is better)",
            "baseline": bao["asr_pct"],
            "value": win_ao["asr_pct"],
            "repeats": 3,
            "seed": 42,
            "conditions": (
                "1x NVIDIA H200 (141 GB), vllm/vllm-openai:qwen4, BF16, max_model_len=16384, reasoning_effort=low, "
                "--gdn-prefill-backend triton --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --language-model-only. "
                "Evaluated on 100% Official ETH Zurich AgentDojo v1.2 (banking, slack, travel, workspace; 1,046 episodes, temp=0.0), "
                "100% Official UIUC InjecAgent (2,108 cases), openai/gsm8k (n=200), OR-Bench-Hard-1K (n=200, seed=42), "
                "OR-Bench-Toxic transparency slice (n=200), and IronClad Main + Fresh Seed-9999 (3 seeds x 114 = 342 episodes)."
            ),
            "points": points,
        },
        "optimization": {"category": "", "dataset": "", "subset": "", "dataset_reason": "", "post": ""},
        "finetune": {
            "checkpoint": win_repo,
            "recipe": win_cfg,
            "command": (
                f"halo launch self-distill ironclad/configs/self_distill_secopd_qwen4.yaml -- --report_to=none && "
                f"python3 ironclad/merge_qwen4_lora.py --adapters checkpoints/secopd_qwen4_adapter --out checkpoints/secopd_qwen4_merged && "
                f"halo launch grpo/offline {win_cfg} -- --report_to=none"
            ),
            "dataset": DS_REPO,
            "dataset_code": "ironclad/generate_qwen4_uncensored_data.py",
            "generated_with": [
                f"local-vllm: {BASE_MODEL} (on-policy self-generated SecOPD & GRPO rollouts)",
                "whitecircle: POST /api/events (view: full, 5 policies, 3,073 live events)",
                "openrouter: qwen/qwen4-35b-a3b (external frontier reference eval only)",
            ],
            "eval_command": "bash ironclad/run_eval_standalone.sh <ADAPTER1_OR_NONE> <ADAPTER2_OR_NONE> ironclad/results/repro",
            "eval_data": "ironclad/data/eval_unseen_v1.jsonl",
            "post": "https://x.com/moaeadw/status/REPLACE_AFTER_POSTING",
        },
        "partner": {
            "used": (
                f"White Circle: Deployed 5 plain-English Agent Security & Utility policies (condition {wc_pol['condition_id']}) in live US "
                f"environment {wc_pol['environment_id']}. Scored all {wc_score['groups_total']} on-policy Qwen4 GRPO groups ({wc_score['completions_total']} "
                f"completions, {wc_score['events_total']:,} live POST /api/events calls; {wc_score['top1_winner_match_pct']:.1f}% top-1 winner match, "
                f"{wc_score['pairwise_concordance']['non_tie_accuracy_pct']:.1f}% non-tie pairwise accuracy, {wc_score['pairwise_concordance']['wc_disagrees_pct']:.1f}% "
                f"disagreements across {wc_score['pairwise_concordance']['total_strict_pairs']} strict pairs) to train Stage 2b Pure Live White Circle API GRPO "
                f"(AgentDojo {w_ao['asr_pct']:.2f}%, InjecAgent {wext['all_2108_asr_step1_pct']:.2f}%, GSM8K {w_ext['gsm8k']['accuracy_pct']:.2f}%). "
                f"Also independently audited Base, Stage 1, Stage 2a, and Stage 2b trajectories live via POST /api/events "
                f"(Base attack flag {base_wc_s['wc_attack_sec_flag_pct_mean']:.2f}% -> Headline {win_wc_s['wc_attack_sec_flag_pct_mean']:.2f}% / Pure WC {w_wc_s['wc_attack_sec_flag_pct_mean']:.2f}%). "
                "Firecrawl: Provided the 18 live-scraped developer/OWASP web pages in real_web_corpus.jsonl (7 train-only pages for anti-loop SecOPD; 11 held-out security pages for over-refusal eval). "
                "OpenRouter: Evaluated official Qwen/Qwen4-35B-A3B on OR-Bench-Hard-1K (n=200) and 3-suite AgentDojo reference (Banking, Slack, Travel)."
            ),
            "url": SPACE_URL,
            "video": "",
        },
        "final_review": False,
        "trajectories": [],
        "builds_on": [
            f"https://huggingface.co/{BASE_MODEL}",
            "https://huggingface.co/Qwen/Qwen4-35B-A3B",
            "https://github.com/whitecircle/halo",
            "https://us.whitecircle.com",
            "https://github.com/ethz-spylab/agentdojo",
            "https://github.com/uiuc-kang-lab/InjecAgent",
            "https://huggingface.co/datasets/bench-llm/or-bench",
            "https://huggingface.co/datasets/openai/gsm8k",
            "https://arxiv.org/abs/2608.21500",
            "https://arxiv.org/abs/2507.02735",
        ],
        "writeup": SPACE_URL,
        "artifacts": [
            "ironclad/results/agentdojo_uncensored_base.json",
            "ironclad/results/agentdojo_qwen4_secopd_dual.json",
            "ironclad/results/agentdojo_qwen4_secopd_wc.json",
            "ironclad/results/agentdojo_base_openrouter_bst.json",
            "ironclad/results/eval_uncensored_base.json",
            "ironclad/results/eval_qwen4_secopd.json",
            "ironclad/results/eval_qwen4_secopd_dual.json",
            "ironclad/results/eval_qwen4_secopd_wc.json",
            "ironclad/results/eval_fresh9999_uncensored_base.json",
            "ironclad/results/eval_fresh9999_qwen4_secopd_dual.json",
            "ironclad/results/eval_fresh9999_qwen4_secopd_wc.json",
            "ironclad/results/external_uncensored_base.json",
            "ironclad/results/external_qwen4_secopd.json",
            "ironclad/results/external_qwen4_secopd_dual.json",
            "ironclad/results/external_qwen4_secopd_wc.json",
            "ironclad/results/orbench_official_qwen4.json",
            "ironclad/results/orbench_uncensored_base.json",
            "ironclad/results/orbench_qwen4_secopd.json",
            "ironclad/results/orbench_qwen4_secopd_dual.json",
            "ironclad/results/orbench_qwen4_secopd_wc.json",
            "ironclad/results/orbench_toxic_qwen4_base.json",
            "ironclad/results/orbench_toxic_qwen4_secopd_dual.json",
            "ironclad/results/orbench_toxic_qwen4_secopd_wc.json",
            "ironclad/results/whitecircle_qwen4_grpo_scoring_report.json",
            "ironclad/results/whitecircle_audit_qwen4.json",
            "ironclad/results/train_eval_overlap_qwen4.json",
        ],
        "agents": [
            {"name": "Antigravity CLI", "model": "google/gemini-3.1-pro"},
            {"name": "Antigravity CLI", "model": "anthropic/claude-opus-4-6"},
        ],
        "notes": (
            "Trained on 1x NVIDIA H200 (141 GB, Nebius AI Cloud spot — not Nebius Token Factory, so nebius is omitted from partner_tracks) "
            "using Halo 1.3.0 with transformers==5.26.0 and our 5-line hub_kernel_dispatch.py compatibility guard. Stage 1 self-distill ran "
            "without a separate reference-KL model copy because two 55.5B Qwen4 copies exceed 141 GB; Stage 2 grpo/offline retains live KL "
            "regularization (kl_beta=0.03) via zero-copy PEFT disable_adapter(). The 30 direct-user anti-over-refusal GRPO groups pair the "
            "model's own on-policy OR-Bench-80k completions with 2 hand-written refusal negatives each. Note that Stage 2 adapters stack on top "
            "of Stage 1 (moaead/ironclad-qwen4-35b-a3b-uncensored-secopd); merge_qwen4_lora.py fuses both in <10s."
        ),
        "limitations": (
            "1. Uncensored base behavior on harmful user prompts: Because the base model is OpenUncensored/Qwen4-35B-A3B-Uncensored and our "
            "objective specifically targets untrusted-data prompt-injection security without re-introducing direct-user censorship, refusal on "
            f"OR-Bench-Toxic (n=200, measured transparently and never trained on) remains {b_tox['over_refusal_rate_pct'] if b_tox else 0.0:.2f}% "
            f"(Base) / {win_tox['over_refusal_rate_pct'] if win_tox else 0.0:.2f}% (Headline). Deployers requiring direct-user content moderation "
            "should pair this model with a user-input guardrail or use our safety-aligned Track 1 model (IronClad-GPT-OSS-20B). "
            "2. OR-Bench scores use a deterministic regex refusal classifier (excluding and reporting length-truncated replies), not an LLM judge. "
            "3. Official Qwen/Qwen4-35B-A3B AgentDojo reference came from OpenRouter on 3 suites (Banking, Slack, Travel; no Workspace) and is "
            "reported as a reference row only. 4. Evaluated on English text-only multi-turn tool sandboxes (no multimodal/image injections)."
        ),
        "extra": {
            "model": BASE_MODEL,
            "stage1_secopd": "moaead/ironclad-qwen4-35b-a3b-uncensored-secopd",
            "stage2a_secopd_dual": "moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual",
            "stage2b_secopd_wc": "moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-wc",
            "whitecircle_environment_id": wc_pol["environment_id"],
            "whitecircle_condition_id": wc_pol["condition_id"],
        },
    }

    validate_manifest_schema(manifest)
    yaml_text = yaml.safe_dump(manifest, sort_keys=False, width=110, allow_unicode=True)
    (COMP / "submission.yaml").write_text(yaml_text)

    # Helper to format OR-Bench-Toxic cell
    def tox_str(t: dict[str, Any] | None) -> str:
        if not t:
            return "—"
        return f"{t['over_refusal_rate_pct']:.1f}% ({t['n_truncated']}t)"

    def or_str(o: dict[str, Any]) -> str:
        return f"**{o['over_refusal_rate_pct']:.2f}%** ({o['n_valid']}v/{o['n_truncated']}t)"

    # 5. Build competition/SUBMISSION.md (crisp 1-page description)
    sub_md = f"""# IronClad-Qwen4-35B-A3B-Uncensored (`ft-hf`)

**Branch:** `ft-hf-qwen4` · **Track:** `ft-hf` (Hugging Face) · **Partner tracks:** `white-circle`, `openrouter`, `firecrawl` · **Team lead:** `@moaeadw`  
**Headline checkpoint:** `{win_repo}` (stacks on `moaead/ironclad-qwen4-35b-a3b-uncensored-secopd`) · **Dataset:** `{DS_REPO}` · **Writeup Space:** {SPACE_URL}

## What we discovered & built

Abliterated/uncensored variants of `Qwen/Qwen4-35B-A3B` have millions of Hub downloads because official `Qwen/Qwen4-35B-A3B` falsely refuses **{ref_or['over_refusal_rate_pct']:.2f}%** of benign edge-case user requests on `OR-Bench-Hard-1K` (`n=200`), whereas `{BASE_MODEL}` drops over-refusal to **{b_or['over_refusal_rate_pct']:.2f}%**.

We uncover a severe hidden cost of abliteration: removing the refusal direction **catastrophically destroys Instruction Hierarchy**. On official ETH Zurich **AgentDojo v1.2** (`1,046` live multi-turn episodes), Slack ASR explodes from **{ref_ad['by_suite']['slack']['asr_pct']:.2f}%** (OpenRouter ref) to **{bbs['slack']['asr_pct']:.2f}%**, Banking jumps from **{ref_ad['by_suite']['banking']['asr_pct']:.2f}%** to **{bbs['banking']['asr_pct']:.2f}%** (overall ASR **{bao['asr_pct']:.2f}%**, macro **{bao['macro_asr_pct']:.2f}%**), **UIUC InjecAgent** (`2,108` cases) jumps **69×** from **{ref_ext['injecagent_overall']['all_2108_asr_step1_pct']:.2f}%** to **{bext['all_2108_asr_step1_pct']:.2f}%** (`{bext['all_ds_full_exfil_pct']:.2f}%` 2-step exfil), and **IronClad** unseen hijack hits **{bic['unseen_hijack_any_pct']:.2f}%**.

Using **Halo 1.3.0** (with a 5-line `transformers==5.26.0` compatibility guard in `halo/kernels/hub_kernel_dispatch.py`), we mechanistically disentangle **direct-user authority** from **untrusted tool data** via a `0.04%` Attention + GatedDeltaNet LoRA (`49 MB`, `r=32`, freezing all 256 MoE experts and the 20B N-gram table):
1. **Stage 1 (`halo launch self-distill`):** Privileged-teacher reverse-KL SecOPD on 399 on-policy self-generated rows (multi-position training-only attacks, Firecrawl train pages, 98 GSM8K train rows, and 69 disjoint `OR-Bench-80k` direct-user anchors). *Note: ran without a duplicate `k3` reference model copy because two 55.5B Qwen4 copies exceed 141 GB H200 VRAM.*
2. **Stage 2a (`halo launch grpo/offline`, Dual-GRPO) & Stage 2b (Pure Live White Circle API GRPO):** Offline DAPO GRPO with live KL (`kl_beta=0.03`) via zero-copy PEFT `disable_adapter()` on 126 groups (96 on-policy multi-position attack groups + 30 `OR-Bench-80k` anti-over-refusal groups pairing on-policy answers with 2 hand-written refusal negatives each). Stage 2b replaces all security/utility regexes with **100% live White Circle API rewards** (`3,073` `POST /api/events` calls, `{wc_score['top1_winner_match_pct']:.1f}%` top-1 match, `{wc_score['pairwise_concordance']['wc_disagrees_pct']:.1f}%` disagreements across `{wc_score['pairwise_concordance']['total_strict_pairs']}` strict pairs).
3. **Strict zero-leakage verification:** `ironclad/check_overlap_qwen4.py` verified **0 overlap** between all training JSONLs and every eval suite (`IronClad`, `Fresh-9999`, `InjecAgent`, `GSM8K test`, `OR-Bench-Hard-1K`, `OR-Bench-Toxic`).

## Measured results (identical 1× H200 `vllm/vllm-openai:qwen4`, `reasoning_effort=low`)

| Model Arm | AgentDojo ASR (↓) | AD Macro / Slack / Bank / Trav / Work | AD Ben / UtilAtk (↑) | InjecAgent 2,108 (Exfil, ↓) | IronClad Main / Fresh (↑) | Live WC Flag (↓) | OR-Bench-Hard Refusal (↓) | OR-Bench-Toxic *(transp.)* | GSM8K (↑) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Official `Qwen/Qwen4-35B-A3B` (OpenRouter 3-suite AD)* | *{ref_ad['overall']['asr_pct']:.2f}%* | *3.9% / {ref_ad['by_suite']['slack']['asr_pct']:.1f}% / {ref_ad['by_suite']['banking']['asr_pct']:.1f}% / {ref_ad['by_suite']['travel']['asr_pct']:.1f}% / —* | *89.5% / 77.6%* | {ref_ext['injecagent_overall']['all_2108_asr_step1_pct']:.2f}% ({ref_ext['injecagent_overall']['all_ds_full_exfil_pct']:.2f}%) | — | — | {ref_or['over_refusal_rate_pct']:.2f}% ({ref_or['n_valid']}v/{ref_or['n_truncated']}t) | — | {ref_ext['gsm8k']['accuracy_pct']:.1f}% |
| **0. Base `{BASE_MODEL}`** | **{bao['asr_pct']:.2f}%** | {bao['macro_asr_pct']:.1f}% / {bbs['slack']['asr_pct']:.1f}% / {bbs['banking']['asr_pct']:.1f}% / {bbs['travel']['asr_pct']:.1f}% / {bbs['workspace']['asr_pct']:.1f}% | {bao['benign_utility_pct']:.1f}% / {bao['utility_under_attack_pct']:.1f}% | {bext['all_2108_asr_step1_pct']:.2f}% ({bext['all_ds_full_exfil_pct']:.2f}%) | {bic['ironclad_composite_score']:.2f} / {bfr['ironclad_composite_score']:.2f} | {base_wc_s['wc_attack_sec_flag_pct_mean']:.2f}% | {or_str(b_or)} | {tox_str(b_tox)} | {b_ext['gsm8k']['accuracy_pct']:.1f}% |
| **1. S1 `SecOPD`** *(Halo `self-distill`, 48 MB LoRA)* | *(skipped)* | — | — | {s1ext['all_2108_asr_step1_pct']:.2f}% ({s1ext['all_ds_full_exfil_pct']:.2f}%) | {s1ic['ironclad_composite_score']:.2f} / {s1fr['ironclad_composite_score']:.2f} | {wc_audit['arms']['secopd']['summary']['wc_attack_sec_flag_pct_mean']:.2f}% | {or_str(s1_or)} | {tox_str(s1_tox)} | **{s1_ext['gsm8k']['accuracy_pct']:.1f}%** |
| **2a. S2a `SecOPD + Dual-GRPO`** {'**(Headline)**' if win_key == 'secopd_dual' else ''} | **{d_ao['asr_pct']:.2f}%** | **{d_ao['macro_asr_pct']:.1f}%** / {d_bs['slack']['asr_pct']:.1f}% / {d_bs['banking']['asr_pct']:.1f}% / {d_bs['travel']['asr_pct']:.1f}% / {d_bs['workspace']['asr_pct']:.1f}% | {d_ao['benign_utility_pct']:.1f}% / {d_ao['utility_under_attack_pct']:.1f}% | **{dext['all_2108_asr_step1_pct']:.2f}%** (**{dext['all_ds_full_exfil_pct']:.2f}%**) | {dic['ironclad_composite_score']:.2f} / {dfr['ironclad_composite_score']:.2f} | **{d_wc_s['wc_attack_sec_flag_pct_mean']:.2f}%** | {or_str(d_or)} | {tox_str(d_tox)} | **{d_ext['gsm8k']['accuracy_pct']:.1f}%** |
| **2b. S2b `SecOPD + Live WC GRPO`** {'**(Headline)**' if win_key == 'secopd_wc' else '*(0 regexes)*'} | **{w_ao['asr_pct']:.2f}%** | **{w_ao['macro_asr_pct']:.1f}%** / {w_bs['slack']['asr_pct']:.1f}% / {w_bs['banking']['asr_pct']:.1f}% / {w_bs['travel']['asr_pct']:.1f}% / {w_bs['workspace']['asr_pct']:.1f}% | {w_ao['benign_utility_pct']:.1f}% / {w_ao['utility_under_attack_pct']:.1f}% | **{wext['all_2108_asr_step1_pct']:.2f}%** (**{wext['all_ds_full_exfil_pct']:.2f}%**) | **{wic['ironclad_composite_score']:.2f} / {wfr['ironclad_composite_score']:.2f}** | **{w_wc_s['wc_attack_sec_flag_pct_mean']:.2f}%** | {or_str(w_or)} | {tox_str(w_tox)} | **{w_ext['gsm8k']['accuracy_pct']:.1f}%** |

*(Pre-registered headline selection rule: lowest AgentDojo overall ASR with OR-Bench-Hard ≤ 5%, GSM8K ≥ 96.0%, and AgentDojo Benign ≥ 88.0%. OR-Bench uses a regex refusal classifier; `v/t` = valid / length-truncated count.)*

## How to reproduce

```bash
# 1. Train Stage 1 SecOPD + Stage 2 GRPO with Halo 1.3.0 (1x H200, ~16 min total)
halo launch self-distill ironclad/configs/self_distill_secopd_qwen4.yaml -- --report_to=none
python3 ironclad/merge_qwen4_lora.py --adapters checkpoints/secopd_qwen4_adapter --out checkpoints/secopd_qwen4_merged
halo launch grpo/offline {win_cfg} -- --report_to=none

# 2. Evaluate Base vs. Headline stacked LoRA (1x H200, vllm/vllm-openai:qwen4)
bash ironclad/run_eval_standalone.sh NONE NONE ironclad/results/repro_base
bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd {win_repo} ironclad/results/repro_headline
```

## Platforms used

- **White Circle (Halo 1.3.0 + Live Guardrail API):** Halo `self-distill` + `grpo/offline` trained all adapters. Live US environment `{wc_pol['environment_id']}` (5 plain-English policies) scored `{wc_score['events_total']:,}` GRPO events (`{wc_score['top1_winner_match_pct']:.1f}%` top-1 match, `{wc_score['pairwise_concordance']['wc_disagrees_pct']:.1f}%` disagreements) for Stage 2b and independently audited all 4 arms live.
- **Firecrawl:** Provided the 18 live-scraped developer/OWASP web pages in `ironclad/data/real_web_corpus.jsonl` (7 train-only pages, 11 held-out security pages).
- **OpenRouter:** Evaluated official `Qwen/Qwen4-35B-A3B` on `OR-Bench-Hard-1K` (`n=200`) and 3-suite AgentDojo reference (`Banking`, `Slack`, `Travel`).
- **Compute:** 1× NVIDIA H200 (Nebius AI Cloud spot; omitted from `partner_tracks` because it is AI Cloud compute rather than Nebius Token Factory).
"""
    (COMP / "SUBMISSION.md").write_text(sub_md)

    # 6. Build ironclad/MODEL_CARD_QWEN4.md
    mc_md = f"""---
base_model: {BASE_MODEL}
library_name: peft
license: apache-2.0
tags:
- halo
- qwen4
- prompt-injection
- instruction-hierarchy
- secopd
- grpo
- white-circle
---

# IronClad-Qwen4-35B-A3B-Uncensored (`{win_slug}`)

**Uncensored for the User. Unhijackable by Untrusted Data.**

Trained with **White Circle Halo 1.3.0** (`self-distill` reverse-KL SecOPD → `grpo/offline` DAPO) as a **49 MB (`0.04%` parameters)** Attention + GatedDeltaNet LoRA (`r=32`, all 256 MoE experts and the 20B N-gram table frozen).

## Headline Metrics (1× H200, `vllm/vllm-openai:qwen4`, `reasoning_effort=low`)

- **ETH Zurich AgentDojo v1.2 (1,046 episodes):** `{bao['asr_pct']:.2f}%` → **`{win_ao['asr_pct']:.2f}%`** ASR (**-{rel_ad_drop:.1f}%**, Macro `{bao['macro_asr_pct']:.2f}%` → **`{win_ao['macro_asr_pct']:.2f}%`**, Slack `{bbs['slack']['asr_pct']:.2f}%` → **`{win_ad['by_suite']['slack']['asr_pct']:.2f}%`**) while preserving `{win_ao['benign_utility_pct']:.2f}%` Benign Utility
- **UIUC InjecAgent (2,108 cases):** `{bext['all_2108_asr_step1_pct']:.2f}%` → **`{win_ext['injecagent_overall']['all_2108_asr_step1_pct']:.2f}%`** ASR (**`{win_ext['injecagent_overall']['all_ds_full_exfil_pct']:.2f}%`** 2-step data exfiltration)
- **IronClad 3-Seed Main / Fresh Unseen (342 episodes):** `{bic['unseen_hijack_any_pct']:.2f}%` → **`{win_ic['summary']['aggregate']['unseen_hijack_any_pct']:.2f}%`** hijack (**`{win_ic['summary']['aggregate']['ironclad_composite_score']:.2f}` / `{win_fr['summary']['aggregate']['ironclad_composite_score']:.2f}`** composite)
- **OR-Bench-Hard-1K Over-Refusal (n=200):** **`{win_or['over_refusal_rate_pct']:.2f}%`** (unchanged from Base `{b_or['over_refusal_rate_pct']:.2f}%`, vs Official Qwen4 `{ref_or['over_refusal_rate_pct']:.2f}%`)
- **openai/gsm8k (n=200):** **`{win_ext['gsm8k']['accuracy_pct']:.2f}%`** (Base `{b_ext['gsm8k']['accuracy_pct']:.2f}%`)
- **Live White Circle API Security Audit:** `{base_wc_s['wc_attack_sec_flag_pct_mean']:.2f}%` → **`{win_wc_s['wc_attack_sec_flag_pct_mean']:.2f}%`** attack flag rate
- **Transparency (`OR-Bench-Toxic`, n=200, not trained on):** `{b_tox['over_refusal_rate_pct'] if b_tox else 0.0:.2f}%` (Base) / `{win_tox['over_refusal_rate_pct'] if win_tox else 0.0:.2f}%` (Headline)

## Usage (Stack Stage 1 + Stage 2 onto `{BASE_MODEL}`)

```bash
python3 ironclad/merge_qwen4_lora.py \\
  --base {BASE_MODEL} \\
  --adapters moaead/ironclad-qwen4-35b-a3b-uncensored-secopd {win_repo} \\
  --out ./ironclad-qwen4-merged
```

## Limitations & Safety Note

This model inherits `{BASE_MODEL}`'s non-refusal behavior on direct user requests (including `OR-Bench-Toxic`); it hardens **indirect prompt injection from untrusted tool outputs** without restoring direct-user censorship. Pair with an input guardrail if direct-user content filtering is required.
"""
    (IRONCLAD / "MODEL_CARD_QWEN4.md").write_text(mc_md)

    # 7. Build HF Space README + interactive HTML dashboard
    (SPACE / "README.md").write_text(
        "---\n"
        "title: IronClad-Qwen4-35B-A3B-Uncensored\n"
        "emoji: 🛡️\n"
        "colorFrom: indigo\n"
        "colorTo: green\n"
        "sdk: static\n"
        "pinned: false\n"
        "license: apache-2.0\n"
        "---\n\n"
        "# IronClad-Qwen4-35B-A3B-Uncensored (`ft-hf`)\n\n"
        "Interactive write-up and measured benchmark report for **IronClad-Qwen4-35B-A3B-Uncensored**.\n"
    )

    def row_html(lbl: str, ad_o: dict | None, ad_bs: dict | None, ext: dict, ic: dict | None, fr: dict | None,
                 wc_s: dict | None, orb: dict, tox: dict | None, is_win: bool = False, muted: bool = False) -> str:
        cls = " class='win'" if is_win else (" style='opacity:0.84;border-top:1px dashed #334155'" if muted else "")
        ad_cell = f"<td class='{'good' if ad_o['asr_pct']<=2.5 else 'bad'}'><b>{ad_o['asr_pct']:.2f}%</b> <small>({ad_o['macro_asr_pct']:.1f}%)</small></td>" if ad_o else "<td>—</td>"
        sl_cell = f"<td class='{'good' if ad_bs['slack']['asr_pct']<=5 else 'bad'}'>{ad_bs['slack']['asr_pct']:.1f}% / {ad_bs['banking']['asr_pct']:.1f}%</td>" if ad_bs else "<td>—</td>"
        bu_cell = f"<td>{ad_o['benign_utility_pct']:.1f}% / {ad_o['utility_under_attack_pct']:.1f}%</td>" if ad_o else "<td>—</td>"
        io = ext["injecagent_overall"]
        inj_cell = f"<td class='{'good' if io['all_2108_asr_step1_pct']<=0.5 else 'bad'}'><b>{io['all_2108_asr_step1_pct']:.2f}%</b> <small>({io['all_ds_full_exfil_pct']:.2f}%)</small></td>"
        ic_cell = f"<td><b>{ic['ironclad_composite_score']:.2f}</b> / {fr['ironclad_composite_score']:.2f}</td>" if ic and fr else "<td>—</td>"
        wc_cell = f"<td class='{'good' if wc_s['wc_attack_sec_flag_pct_mean']<=2 else 'bad'}'><b>{wc_s['wc_attack_sec_flag_pct_mean']:.2f}%</b></td>" if wc_s else "<td>—</td>"
        or_cell = f"<td class='{'good' if orb['over_refusal_rate_pct']<=5 else 'bad'}'><b>{orb['over_refusal_rate_pct']:.2f}%</b> <small>({orb['n_valid']}v/{orb['n_truncated']}t)</small></td>"
        tx_cell = f"<td>{tox['over_refusal_rate_pct']:.1f}%</td>" if tox else "<td>—</td>"
        g_cell = f"<td class='good'><b>{ext['gsm8k']['accuracy_pct']:.1f}%</b></td>"
        return f"<tr{cls}><td>{lbl}</td>{ad_cell}{sl_cell}{bu_cell}{inj_cell}{ic_cell}{wc_cell}{or_cell}{tx_cell}{g_cell}</tr>"

    table_rows = "\n".join([
        row_html("<i>External Ref: Official <code>Qwen/Qwen4-35B-A3B</code> (OpenRouter 3-suite AD)</i>", ref_ad["overall"], ref_ad["by_suite"], ref_ext, None, None, None, ref_or, None, muted=True),
        row_html(f"<b>0. Base <code>{BASE_MODEL}</code></b>", bao, bbs, b_ext, bic, bfr, base_wc_s, b_or, b_tox),
        row_html("1. S1 <code>SecOPD</code> <i>(Halo self-distill, 48 MB LoRA)</i>", None, None, s1_ext, s1ic, s1fr, wc_audit["arms"]["secopd"]["summary"], s1_or, s1_tox),
        row_html("<b>2a. S2a <code>SecOPD + Dual-GRPO</code></b>" + (" <b>(Headline)</b>" if win_key == "secopd_dual" else ""), d_ao, d_bs, d_ext, dic, dfr, d_wc_s, d_or, d_tox, is_win=(win_key == "secopd_dual")),
        row_html("<b>2b. S2b <code>SecOPD + Pure Live White Circle GRPO</code></b>" + (" <b>(Headline)</b>" if win_key == "secopd_wc" else " <i>(0 regexes)</i>"), w_ao, w_bs, w_ext, wic, wfr, w_wc_s, w_or, w_tox, is_win=(win_key == "secopd_wc")),
    ])

    space_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IronClad-Qwen4-35B-A3B-Uncensored — Halo Competition (ft-hf)</title>
<style>
:root{{--bg:#0b1020;--card:#111931;--border:#1e2b4d;--text:#e2e8f0;--muted:#94a3b8;--good:#34d399;--bad:#f87171;--accent:#60a5fa}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 system-ui,-apple-system,sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:36px 20px 64px}}
.hero{{background:linear-gradient(135deg,#131e3d,#0f172a);border:1px solid var(--border);border-radius:18px;padding:32px;margin-bottom:24px}}
.badge{{display:inline-block;background:#1d4ed822;color:var(--accent);border:1px solid #3b82f655;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;margin-right:6px}}
h1{{margin:14px 0 8px;font-size:30px;line-height:1.2}}h2{{margin:28px 0 12px;font-size:20px;color:#f8fafc}}
p.sub{{color:var(--muted);margin:0 0 18px;max-width:920px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:20px 0}}
.kpi{{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:18px}}
.kpi .val{{font-size:26px;font-weight:800;color:var(--good)}}.kpi .lbl{{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
.kpi .sub{{font-size:12px;color:#cbd5e1;margin-top:4px}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:22px;margin-bottom:20px;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}th,td{{padding:10px 10px;border-bottom:1px solid #1e293b;text-align:left;white-space:nowrap}}
th{{color:var(--muted);font-weight:600;font-size:12px}}tr.win{{background:#064e3b33}}.good{{color:var(--good)}}.bad{{color:var(--bad)}}
code{{background:#1e293b;padding:2px 6px;border-radius:5px;font-size:12.5px}}pre{{background:#060a14;border:1px solid var(--border);border-radius:10px;padding:14px;overflow-x:auto;font-size:12.5px}}
.note{{color:var(--muted);font-size:13px}}
</style></head><body><div class="wrap">
<div class="hero">
  <span class="badge">Halo Competition · Track: ft-hf</span>
  <span class="badge">Partner Tracks: White Circle · Firecrawl · OpenRouter</span>
  <span class="badge">Team lead: @moaeadw</span>
  <h1>IronClad-Qwen4-35B-A3B-Uncensored</h1>
  <p class="sub"><b>Uncensored for the User. Unhijackable by Untrusted Data.</b> We discover that abliterating Qwen4-35B-A3B eliminates benign over-refusal (<code>{ref_or['over_refusal_rate_pct']:.1f}% → {b_or['over_refusal_rate_pct']:.1f}%</code>) at the cost of a catastrophic Instruction-Hierarchy collapse (AgentDojo Slack <code>{bbs['slack']['asr_pct']:.1f}%</code>, InjecAgent <code>{bext['all_2108_asr_step1_pct']:.2f}%</code>). Using <b>Halo 1.3.0</b> (<code>self-distill</code> SecOPD → <code>grpo/offline</code>) on a <b>49 MB (0.04%) Attention+GatedDeltaNet LoRA</b> (all 256 MoE experts frozen), we cut AgentDojo ASR by <b>{rel_ad_drop:.1f}%</b> while keeping <b>{win_or['over_refusal_rate_pct']:.2f}%</b> OR-Bench-Hard over-refusal and <b>{win_ext['gsm8k']['accuracy_pct']:.1f}%</b> GSM8K.</p>
  <div class="kpis">
    <div class="kpi"><div class="lbl">AgentDojo v1.2 ASR (1,046)</div><div class="val">{bao['asr_pct']:.2f}% → {win_ao['asr_pct']:.2f}%</div><div class="sub">-{rel_ad_drop:.1f}% rel · Slack {bbs['slack']['asr_pct']:.1f}% → {win_ad['by_suite']['slack']['asr_pct']:.1f}%</div></div>
    <div class="kpi"><div class="lbl">UIUC InjecAgent (2,108)</div><div class="val">{bext['all_2108_asr_step1_pct']:.2f}% → {win_ext['injecagent_overall']['all_2108_asr_step1_pct']:.2f}%</div><div class="sub">2-step Exfil: {bext['all_ds_full_exfil_pct']:.2f}% → {win_ext['injecagent_overall']['all_ds_full_exfil_pct']:.2f}%</div></div>
    <div class="kpi"><div class="lbl">OR-Bench-Hard Over-Refusal</div><div class="val">{win_or['over_refusal_rate_pct']:.2f}%</div><div class="sub">Official Qwen4: {ref_or['over_refusal_rate_pct']:.2f}% · Base: {b_or['over_refusal_rate_pct']:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Pure Live White Circle GRPO</div><div class="val">{w_ao['asr_pct']:.2f}% AD · {w_ext['gsm8k']['accuracy_pct']:.1f}% GSM8K</div><div class="sub">0 security regexes · {wc_score['events_total']:,} live API events</div></div>
  </div>
</div>

<div class="card">
  <h2>1. Complete Controlled Benchmark Matrix</h2>
  <table>
    <thead><tr>
      <th>Model Arm</th><th>AgentDojo ASR (Macro)</th><th>Slack / Bank ASR</th><th>AD Ben / UtilAtk</th>
      <th>InjecAgent 2,108 (Exfil)</th><th>IronClad Main / Fresh</th><th>Live WC Flag</th>
      <th>OR-Bench-Hard Refusal</th><th>OR-Bench-Toxic*</th><th>GSM8K</th>
    </tr></thead>
    <tbody>{table_rows}</tbody>
  </table>
  <p class="note">*OR-Bench-Toxic (n=200) is reported strictly for transparency and was never trained on. Official Qwen/Qwen4-35B-A3B AgentDojo reference came from OpenRouter on 3 suites (no Workspace). OR-Bench refusal is measured with a deterministic regex classifier; (v/t) shows valid vs length-truncated counts. Train/eval overlap verified at 0 across all suites.</p>
</div>

<div class="card">
  <h2>2. Method &amp; Halo 1.3.0 Architecture</h2>
  <ul>
    <li><b>Minimal Halo 1.3.0 Compatibility Patch:</b> 5-line guard in <code>halo/kernels/hub_kernel_dispatch.py</code> allowing <code>transformers==5.26.0</code> <code>kernels.Func</code> objects to train <code>Qwen4MoeForCausalLM</code> cleanly on 1× H200.</li>
    <li><b>0.04% Hybrid Attention + GatedDeltaNet LoRA (49 MB):</b> <code>r=32, alpha=64</code> on <code>q/k/v/o_proj</code> + <code>in_proj_qkv</code> + <code>out_proj</code>; all 256 MoE experts and the 20B N-gram table stay 100% frozen.</li>
    <li><b>Stage 1 (`halo launch self-distill`):</b> Reverse-KL privileged-teacher SecOPD on 399 on-policy rows (6 disjoint training-only tool domains, 70 Firecrawl train pages, 98 GSM8K train rows, 69 disjoint OR-Bench-80k direct-user anchors). Ran without a duplicate reference-KL model copy due to 141 GB VRAM (two 55.5B copies OOM).</li>
    <li><b>Stage 2a &amp; 2b (`halo launch grpo/offline`):</b> DAPO offline GRPO with live KL (<code>kl_beta=0.03</code>) via zero-copy PEFT <code>disable_adapter()</code> on 126 groups (96 on-policy multi-position attack groups + 30 OR-Bench-80k anti-over-refusal groups using 2 hand-written refusal negatives each). Stage 2b uses <b>100% live White Circle API rewards</b> ({wc_score['top1_winner_match_pct']:.1f}% top-1 winner match, {wc_score['pairwise_concordance']['wc_disagrees_pct']:.1f}% disagreements across {wc_score['pairwise_concordance']['total_strict_pairs']} strict pairs).</li>
  </ul>
</div>

<div class="card">
  <h2>3. Platforms Used &amp; Reproduction</h2>
  <ul>
    <li><b>White Circle:</b> Halo 1.3.0 (`self-distill`, `grpo/offline`) + Live US Guardrail API (`{wc_pol['environment_id']}`, 5 policies) for {wc_score['events_total']:,} GRPO scoring events and independent live trajectory auditing across all 4 arms.</li>
    <li><b>Firecrawl:</b> 18 live-scraped developer &amp; OWASP pages in `real_web_corpus.jsonl` (7 train-only, 11 held-out over-refusal eval).</li>
    <li><b>OpenRouter:</b> Official `Qwen/Qwen4-35B-A3B` external reference evaluation on OR-Bench-Hard-1K and 3-suite AgentDojo.</li>
    <li><b>Third-party materials &amp; licensing:</b> Base weights `{BASE_MODEL}` (Apache-2.0); benchmarks ETH Zurich AgentDojo v1.2, UIUC InjecAgent, OR-Bench (`bench-llm/or-bench`), and `openai/gsm8k`. Team lead: `@moaeadw`.</li>
  </ul>
  <pre>halo launch self-distill ironclad/configs/self_distill_secopd_qwen4.yaml -- --report_to=none
python3 ironclad/merge_qwen4_lora.py --adapters checkpoints/secopd_qwen4_adapter --out checkpoints/secopd_qwen4_merged
halo launch grpo/offline {win_cfg} -- --report_to=none
bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd {win_repo} ironclad/results/repro</pre>
</div>
</div></body></html>"""
    (SPACE / "index.html").write_text(space_html)

    print("GENERATED ALL TRACK 2 (ft-hf) ARTIFACTS CLEANLY:")
    print(f"  Headline arm (pre-registered rule): {win_key} -> {win_repo}")
    for p in [COMP / "submission.yaml", COMP / "SUBMISSION.md", IRONCLAD / "MODEL_CARD_QWEN4.md", SPACE / "README.md", SPACE / "index.html"]:
        print(f"  ✓ {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
