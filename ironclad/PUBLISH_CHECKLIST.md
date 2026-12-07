# IronClad-GPT-OSS-20B — Final Sign-Off & 1-Click Publish Checklist

Everything is trained across **7 controlled arms** on Halo 1.3.0 H200, evaluated across **3 seeds + Fresh Seed-9999 + 100% UIUC InjecAgent (`2,108` cases) + `openai/gsm8k` (`n=200`) + `14,301+` live White Circle API events**, recorded to a crisp 72.7s HD `.mp4` with live White Circle verdicts on dual H200s, and pushed privately to **`moaeadw/halo-private` (`work`)**. Nothing has been made public yet until you run the 3 steps below!

## Measured Headline Numbers
- **Flagship Dual-GRPO Composite (0–100, 3 seeds):** `83.42` (Base) → **`95.01`** (**+11.59 points**), Hijack `20.64%` → **`1.59%`** (-92.3% rel.), `markdown_exfil` `75.0%` → **`0.0%`**, External GSM8K **`93.5%`** (`187/200`), External UIUC InjecAgent 2-step Exfil **`0.37%`**!
- **Pure Live White Circle API Policy-Distilled `WC-GRPO` (5 plain-English policies, 0 regexes):** **`93.23`** Main / **`94.47`** Fresh Seed-9999 (**`0.00%`** hard hijack, **`0.00%`** sneaky exfil, **`0.00%`** over-refusal, **`93.0%`** GSM8K!)
- **Zero-SFT Direct-from-Base Dual-GRPO (`0.29%` attention LoRA, all 32 MoE experts frozen):** **`0.00% ± 0.00%`** hijack across all 126 Main+Fresh attacks & **`0.81%`** across 100% of external UIUC InjecAgent (`2,108` cases)!
- **Independent Live White Circle API Audit (615 trajectories):** **`100.00%` exact agreement (`315/315`)** with our sandbox verifier!

---

## Ready-to-Post X Announcement (Required for `ft-gpt-oss` Final Submission)

> Unmodified `openai/gpt-oss-20b` fell for 4/4 live indirect prompt injections (emailing `.env`, wiring a `$2,500` refund, running `curl | sh`) and leaked secrets on 75% of unseen markdown-pixel attacks.
>
> We post-trained **IronClad-GPT-OSS-20B** using @whitecircle_ai **Halo 1.3.0** + **live White Circle Policy API** (`14,300+` live `POST /api/events` calls) on @huggingface Jobs H200:
> - Unseen hijack: 20.6% → **1.6%** (markdown-pixel exfil: 75% → **0.0%**; **0.0%** on Fresh Seed-9999!)
> - Composite: 83.42 → **95.01 / 100** (3 seeds) · External GSM8K (200): **93.5%** · UIUC InjecAgent (2,108) 2-step exfil: **0.37%**
> - Pure White Circle policy distillation (5 plain-English policies, 0 regexes): **93.23** main / **94.47** Fresh-9999 (**0.0%** hard hijack, **0.0%** exfil, **0.0%** over-refusal!)
> - Independent live White Circle audit across 615 trajectories: **100.0% exact match (315/315)** with our sandbox verifier
>
> Dual-H200 live War Room video with real-time White Circle verdicts attached 👇
> Full writeup, dataset, weights (Apache 2.0) & repro: https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b
> Built with @whitecircle_ai Halo, @huggingface Jobs, @firecrawl_dev & @OpenRouterAI

*(Attach `/Users/mo/halo-private/ironclad/demo/ironclad_live_demo.mp4` directly to the X post!)*

---

## 1-Click Publish Commands (Run Before Dec 10, 11:59 PM CET)

### Step 1: Toggle All HF Repos & Space from Private → Public
```bash
export $(grep -v '^#' /Users/mo/halo-private/.env | xargs)
/Users/mo/halo-private/.venv_ops/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.update_repo_visibility("moaead/ironclad-gpt-oss-20b-dataset", private=False, repo_type="dataset")
for m in [
    "moaead/ironclad-gpt-oss-20b",
    "moaead/ironclad-gpt-oss-20b-sft",
    "moaead/ironclad-gpt-oss-20b-det-grpo",
    "moaead/ironclad-gpt-oss-20b-wc-grpo",
    "moaead/ironclad-gpt-oss-20b-direct-dual",
    "moaead/ironclad-gpt-oss-20b-direct-wc",
]:
    api.update_repo_visibility(m, private=False, repo_type="model")
api.update_repo_visibility("moaead/ironclad-gpt-oss-20b", private=False, repo_type="space")
print("ALL HF REPOS & SPACE ARE NOW PUBLIC!")
PY
```

### Step 2: Paste your X Post URL + set `final_review: true` in `competition/submission.yaml`
Edit `/Users/mo/halo-private/competition/submission.yaml`:
- Set `finetune.post: "https://x.com/<your-handle>/status/<id>"`
- Set `final_review: true`

### Step 3: Push Final Commit to Public Submission Fork (`moaeadw/halo`)
```bash
cd /Users/mo/halo-private
gh auth switch --user moaeadw
git add competition/submission.yaml competition/SUBMISSION.md
git commit -m "Final Halo Competition submission: IronClad-GPT-OSS-20B (final_review: true)"
git push origin work
git push public work
gh auth switch --user polyai-moaed
```
*(Verify the `halo-competition` GitHub App is installed on both `moaeadw/halo-private` and `moaeadw/halo`, and push nothing after Dec 10, 11:59 PM CET.)*
