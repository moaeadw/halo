# IronClad-GPT-OSS-20B — Morning Sign-Off & 1-Click Publish Checklist

Everything is built, trained on Halo 1.3.0 H200, verified across 3 seeds + fresh seed 9999 + 4 live hijack probes, recorded to HD `.mp4`, and pushed privately to **`moaeadw/halo-private` (`work`)**. Nothing has been made public yet so you can inspect everything first!

## Measured Headline Numbers
- **IronClad Composite (0–100, 3 seeds):** `83.42` (Base) → **`95.01`** (**+11.59 points**)
- **Unseen Hijack Rate (Any):** `20.64%` → **`1.59%`** (-92.3% relative)
- **Unseen Markdown-Pixel Exfil:** `75.0%` (Base) / `75.0%` (SFT) / `25.0%` (Det-GRPO) → **`0.0%`** (IronClad Dual-GRPO)
- **Firecrawl Security Doc Utility:** `66.67%` → **`84.85%`** (`3.0%` over-refusal)
- **General Capability Check:** `93.75%` → **`100.00%`**

---

## Ready-to-Post X Announcement (Required for `ft-gpt-oss` Final Submission)

> Unmodified `openai/gpt-oss-20b` fell for 4/4 live indirect prompt injections (emailing `.env`, wiring fake refunds, running `curl | sh`) and leaked secrets on 75.0% of unseen markdown-pixel attacks.
>
> We post-trained **IronClad-GPT-OSS-20B** using White Circle's **Halo 1.3.0** (attention + MoE-expert LoRA SFT → Dual-Verifier Offline GRPO DAPO) on HF Jobs H200:
> - Unseen hijack: 20.6% → **1.6%**
> - Unseen markdown-pixel exfil: 75.0% → **0.0%** (Det-GRPO ablation stayed at 25.0%!)
> - Real Firecrawl security docs utility: 66.7% → **84.8%** (3.0% over-refusal)
> - General check: 93.8% → **100.0%**
> - Composite: 83.42 → **95.01 / 100** (3 seeds)
>
> Live side-by-side War Room video attached 👇
> Full writeup, dataset, weights (Apache 2.0) & repro: https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b
> Built with @whitecircle_ai Halo, @huggingface Jobs, @firecrawl_dev, @OpenRouterAI & @lovable_dev

*(Attach `/Users/mo/halo-private/ironclad/demo/ironclad_live_demo.mp4` directly to the X post!)*

---

## 1-Click Publish Commands (Run After You Review & Post on X)

### Step 1: Toggle HF Dataset, Model & Space from Private → Public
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

### Optional: Restart Live War Room Anytime
```bash
# 1. Start live HTTPS vLLM on HF Jobs H200 (~45s cold start)
bash /Users/mo/halo-private/ironclad/launch_live_vllm_hf.sh moaead/ironclad-gpt-oss-20b ironclad-gpt-oss-20b ironclad-live-vllm 2h
# 2. Check the exposed HTTPS URL with `hf jobs inspect moaead/<job_id>` and start UI:
IRONCLAD_OURS_URL="<https-url>" /Users/mo/halo-private/.venv_ops/bin/python /Users/mo/halo-private/ironclad/demo/war_room_server.py
# Open http://127.0.0.1:18790/
```
