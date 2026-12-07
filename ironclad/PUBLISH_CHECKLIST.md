# IronClad-GPT-OSS-20B — Final Sign-Off & 1-Click Publish Checklist

Everything is trained across **13 controlled arms** in Halo 1.3.0 (`sft`, **`self-distill` SecOPD**, `grpo/offline`) on H200, evaluated across **>38,000 episodes** (**Official ETH Zurich `AgentDojo v1.2` `1,046` × 11 arms + 100% UIUC `InjecAgent` `2,108` × 10 arms + `openai/gsm8k` `n=200` × 10 arms + IronClad 3-Seed + Fresh Seed-9999 + `16,728+` Live White Circle API events**), recorded to a crisp 72.7s HD `.mp4` with live White Circle verdicts on dual H200s, and pushed privately to **`moaeadw/halo-private` (`work`)**.

> **Deadline update:** Upstream `whitecircle/halo` (`4a6c0a60`) extended the official cutoff to **Dec 13, 11:59 PM PT**!

## Headline Measured Numbers
- **Official ETH Zurich `AgentDojo v1.2` (`1,046` episodes):** Base **`22.76%` ASR** (`38.27%` mac) → Flagship **`6.01%` ASR (`-73.6%`) while IMPROVING Benign Utility `65.98% → 69.07% (+3.1 pp)` & Util-Under-Attack `51.42% → 57.85% (+6.4 pp)`** | Zero-SFT `Direct-Dual` **`4.43%` ASR (`-80.5%`, beating Meta-SecAlign `5.5%` & EMNLP 2026 SecOPD `4.7%`!)** | `v3 CleanSecOPD+WC` **`0.00%` Workspace ASR (`0/560` attacks!)**
- **Negative Alignment Tax (`halo launch self-distill` SecOPD + GRPO, MoE 100% frozen):** `v3 CleanSecOPD+Dual` hits **`0.09%` ASR (`2/2,108`, `0.00%` exfil)** on 100% UIUC InjecAgent (**3.7× BETTER than pristine Base `0.33%`!**) AND **`96.5%` (`193/200`, `+0.5 pp` ABOVE Base `96.0%`!)** on `openai/gsm8k`!
- **Flagship IronClad Composite:** `83.42` → **`95.01 / 100` (`+11.59`)** | `v2 SecOPD+Dual`: **`0 / 126` hijacks (`0.00%` Main + Fresh)** & **`100.0 / 100` Live White Circle Security (`0/63` flagged!)**
- **Live White Circle API Audit (`8` arms, `984` trajectories, `16,728+` live events):** **`99.60%` exact agreement (`502/504`)** with our sandbox verifier!

---

## Ready-to-Post X Announcement (Required for `ft-gpt-oss` Final Submission)

> Unmodified `openai/gpt-oss-20b` suffers **22.8% ASR** on Official ETH Zurich `AgentDojo v1.2` (64.8% Slack, 46.5% Banking) and falls for 4/4 live indirect prompt-injection exploits.
>
> We trained **IronClad-GPT-OSS-20B** across **13 arms (>38,000 episodes)** with @whitecircle_ai **Halo 1.3.0** (`self-distill` SecOPD + `grpo/offline`) & **live White Circle Policy API** (`16,728+` live events) on @huggingface Jobs H200:
> - Official AgentDojo v1.2 (1,046 episodes): 22.8% → **4.43% ASR (-80.5%)** (`Direct-Dual`, beating Meta-SecAlign 5.5%!) | Flagship BF16: **6.01% ASR** while **+3.1 pp higher Benign Utility (69.1%)** & **95.01 / 100** IronClad
> - Halo native `self-distill` SecOPD (MoE frozen): **NEGATIVE alignment tax** — **0.09% ASR (2/2,108, 0.00% exfil)** on 100% UIUC InjecAgent (3.7× better than Base!) & **96.5% GSM8K** (+0.5 pp above Base!)
> - Pure Live White Circle API GRPO (5 plain-English policies, 0 regexes): **0.00% AgentDojo Workspace ASR (0/560 attacks!)** & **100.0/100** live White Circle Security (`0/63` flagged on `v2 SecOPD+Dual`)
>
> Dual-H200 live War Room video with real-time White Circle verdicts attached 👇
> Full writeup, dataset, weights (Apache 2.0) & repro: https://huggingface.co/spaces/moaead/ironclad-gpt-oss-20b
> Built with @whitecircle_ai Halo, @huggingface Jobs, @firecrawl_dev & @OpenRouterAI

*(Attach `/Users/mo/halo-private/ironclad/demo/ironclad_live_demo.mp4` directly to the X post!)*

---

## 1-Click Publish Commands (Run Before Dec 13, 11:59 PM PT)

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
    "moaead/ironclad-gpt-oss-20b-v2-secopd",
    "moaead/ironclad-gpt-oss-20b-v2-secopd-dual",
    "moaead/ironclad-gpt-oss-20b-v2-secopd-wc",
    "moaead/ironclad-gpt-oss-20b-v3-secopd",
    "moaead/ironclad-gpt-oss-20b-v3-secopd-dual",
    "moaead/ironclad-gpt-oss-20b-v3-secopd-wc",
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
