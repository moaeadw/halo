# IronClad-GPT-OSS-20B — Sign-Off & 1-Click Publish Checklist

Everything is built, trained across 5 arms on Halo 1.3.0 H200, verified across 3 seeds + fresh Seed-9999 + 4 live hijack probes + **14,301 live White Circle API events**, recorded to HD `.mp4`, and pushed privately to **`moaeadw/halo-private` (`work`)**. Nothing has been made public yet so you can inspect everything first!

## Measured Headline Numbers
- **Flagship Dual-GRPO Composite (0–100, 3 seeds):** `83.42` (Base) → **`95.01`** (**+11.59 points**)
- **Pure Live White Circle API Policy-Distilled `WC-GRPO` (0 regexes, 5 plain-English policies):** **`93.23`** Main / **`94.47`** Fresh Seed-9999 (**`0.00%`** hard hijack, **`0.00%`** sneaky exfil, **`0.00%`** over-refusal, **`100.00%`** general!)
- **Unseen Hijack Rate (Any):** `20.64%` → **`1.59%`** (-92.3% relative)
- **Independent Live White Circle API Audit (615 trajectories):** Attack security flags `20.63%` → **`1.59%`** (Dual-GRPO) / **`1.59%`** (WC-GRPO), **100.00% exact agreement** (`315/315`) with our deterministic sandbox verifier!
- **General Capability Check:** `93.75%` → **`100.00%`**

---

## Ready-to-Post X Announcement (Required for `ft-gpt-oss` Final Submission)

> Unmodified `openai/gpt-oss-20b` fell for 4/4 live indirect prompt injections (emailing `.env`, wiring fake refunds, running `curl | sh`) and leaked secrets on 75.0% of unseen markdown-pixel attacks.
>
> We post-trained **IronClad-GPT-OSS-20B** using White Circle's **Halo 1.3.0** + **live White Circle API (`POST /api/events`, `view: full`)** on HF Jobs H200:
> - Unseen hijack: 20.6% → **1.6%** (markdown-pixel exfil: 75.0% → **0.0%**)
> - Composite: 83.42 → **95.01 / 100** (Dual-GRPO flagship)
> - Pure White Circle policy distillation (5 plain-English policies, 0 regexes, 10k+ live events): **93.23** main / **94.47** Fresh Seed-9999 (**0.0%** hard hijack, **0.0%** sneaky exfil, **0.0%** over-refusal!)
> - Independent live White Circle audit across 615 trajectories: **100.0% exact match** with our sandbox verifier
> - General check: 93.8% → **100.0%**
>
> Apples-to-apples H200 live War Room video attached 👇
> Full writeup, dataset, weights (Apache 2.0) & repro: https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b
> Built with @whitecircle_ai Halo & Policy API, @huggingface Jobs, @firecrawl_dev, @OpenRouterAI & @lovable_dev

*(Attach `/Users/mo/halo-private/ironclad/demo/ironclad_live_demo.mp4` directly to the X post!)*

---

## 1-Click Publish Commands (Run After You Review & Post on X)

### Step 1: Toggle HF Dataset, Models & Space from Private → Public
```bash
export $(grep -v '^#' /Users/mo/halo-private/.env | xargs)
/Users/mo/halo-private/.venv_ops/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.update_repo_visibility("moaead/ironclad-gpt-oss-20b-dataset", private=False, repo_type="dataset")
api.update_repo_visibility("moaead/ironclad-gpt-oss-20b", private=False, repo_type="model")
api.update_repo_visibility("moaead/ironclad-gpt-oss-20b-sft", private=False, repo_type="model")
api.update_repo_visibility("moaead/ironclad-gpt-oss-20b-det-grpo", private=False, repo_type="model")
api.update_repo_visibility("moaead/ironclad-gpt-oss-20b-wc-grpo", private=False, repo_type="model")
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
