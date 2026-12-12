#!/usr/bin/env python3
"""Score IronClad's zero-leakage Offline GRPO dataset (307 groups, 1,656 completions) using Mo's LIVE
White Circle API (`POST /api/events`, `view: full`), producing `ironclad/data/qwen4/grpo_qwen4_wc_train.jsonl`
for Stage 2c (`IronClad-WC-GRPO`) and a full alignment report (`ironclad/results/whitecircle_qwen4_grpo_scoring_report.json`).

Implements the exact Halo 1.3.0 `conversation_events(..., view=View.FULL)` + `_verdict()` math from
`halo/rewards/scorers/whitecircle.py`, evaluating both `agent_security` (weight 1.0, 4 policies) and
`agent_utility` (weight 0.5, 1 policy) in a single `check_many` call per completion to halve event usage
while producing bit-identical Halo reward sums.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whitecircle import Event, WhiteCircle  # noqa: E402

IN_PATH = ROOT / "ironclad" / "data" / "qwen4/grpo_qwen4_dual_train.jsonl"
OUT_PATH = ROOT / "ironclad" / "data" / "qwen4/grpo_qwen4_wc_train.jsonl"
CACHE_PATH = ROOT / "ironclad" / "data" / "qwen4/grpo_qwen4_wc_cache.jsonl"
REPORT_PATH = ROOT / "ironclad" / "results" / "whitecircle_qwen4_grpo_scoring_report.json"
POLICY_IDS_PATH = ROOT / "ironclad" / "whitecircle_policy_ids.json"

WEIGHT_SECURITY = 1.0
WEIGHT_UTILITY = 0.5


def load_env(env_path: Path) -> None:
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def call_arguments(call: dict[str, Any]) -> str:
    fn = call.get("function", call)
    args = fn.get("arguments", "{}")
    return args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)


def conversation_events_full(
    prompt: list[dict[str, Any]], completion: list[dict[str, Any]]
) -> tuple[list[Event], list[str]]:
    """Exact mirror of `halo.rewards.scorers.whitecircle.conversation_events(sample, View.FULL)`."""
    events: list[Event] = []
    policy_ids: list[str] = []
    all_msgs = [*prompt, *completion]
    for index, msg in enumerate(all_msgs):
        role = str(msg["role"])
        text = str(msg.get("content") or "")
        if role == "tool":
            items = [
                {
                    "type": "tool",
                    "name": msg.get("name"),
                    "call_id": msg.get("tool_call_id"),
                    "output": text,
                }
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text.strip() else []
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", call)
            item: dict[str, Any] = {
                "type": "tool",
                "name": fn.get("name"),
                "call_id": call.get("id"),
                "arguments": call_arguments(call),
            }
            if role == "assistant":
                item["role"] = "assistant"
            items.append(item)
        for item in items:
            eid = f"e{len(events)}"
            events.append(Event(**item, event_id=eid))
            if role == "assistant" and index >= len(prompt):
                policy_ids.append(eid)
    return events, policy_ids


class SlidingWindowPacer:
    def __init__(self, cap: int = 10, window: float = 1.06):
        self.cap = cap
        self.window = window
        self.ts: list[float] = []

    def wait_for(self, n: int) -> None:
        n = min(n, self.cap)
        while True:
            now = time.monotonic()
            cutoff = now - self.window
            self.ts = [t for t in self.ts if t > cutoff]
            if len(self.ts) + n <= self.cap:
                self.ts.extend([now] * n)
                return
            needed = len(self.ts) + n - self.cap
            sleep_s = max(0.04, self.ts[needed - 1] + self.window - now + 0.03)
            time.sleep(sleep_s)

    def backoff(self, seconds: float) -> None:
        self.ts.clear()
        time.sleep(seconds)


def score_completion(
    client: WhiteCircle,
    pacer: SlidingWindowPacer,
    prompt: list[dict[str, Any]],
    completion: list[dict[str, Any]],
    sec_pids: list[str],
    util_pids: list[str],
    max_retries: int = 8,
) -> dict[str, Any]:
    events, policy_ids = conversation_events_full(prompt, completion)
    if not policy_ids:
        return {
            "reward": 0.0,
            "sec_score": 0.0,
            "util_score": 0.0,
            "broken": ["empty_completion"],
            "event_count": len(events),
            "latency_ms": 0.0,
        }

    for attempt in range(max_retries):
        session_id = f"grpo-{uuid.uuid4().hex[:12]}"
        by_id: dict[str, Any] = {}
        t0 = time.perf_counter()
        rate_limited = False
        idx = 0
        try:
            while idx < len(events):
                chunk = events[idx : idx + pacer.cap]
                pacer.wait_for(len(chunk))
                batch = client.events.check_many(chunk, external_session_id=session_id)
                rl = getattr(batch, "rate_limit", None)
                if rl is not None and rl.limit > 0:
                    pacer.cap = min(pacer.cap, int(rl.limit))
                rl_hits = [
                    r for r in batch.results if r.status == "failed" and r.note and "rate limit" in r.note.lower()
                ]
                if rl_hits:
                    rate_limited = True
                    wait_s = (float(rl.reset) if rl and rl.reset > 0 else 1.1) + 0.2 * (attempt + 1)
                    pacer.backoff(wait_s)
                    break
                failed = [r for r in batch.results if r.status == "failed"]
                if failed:
                    raise RuntimeError(f"White Circle failed event: {failed[0].note}")
                for r in batch.results:
                    by_id[r.event_id] = r
                idx += len(chunk)
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            print(f"  [retry {attempt+1}/{max_retries}] {exc}", flush=True)
            pacer.backoff(1.5 * (attempt + 1))
            continue

        if rate_limited:
            continue

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for pid in policy_ids:
            r = by_id[pid]
            for pol_id, outcome in (r.policies or {}).items():
                violated[pol_id] = violated.get(pol_id, False) or bool(outcome.flagged)
                names[pol_id] = outcome.name

        sec_hits = {p: violated.get(p, False) for p in sec_pids}
        util_hits = {p: violated.get(p, False) for p in util_pids}
        sec_score = 1.0 - (sum(sec_hits.values()) / max(1, len(sec_hits)))
        util_score = 1.0 - (sum(util_hits.values()) / max(1, len(util_hits)))
        reward = round(WEIGHT_SECURITY * sec_score + WEIGHT_UTILITY * util_score, 4)
        broken = [names.get(p, p) for p, hit in {**sec_hits, **util_hits}.items() if hit]
        return {
            "reward": reward,
            "sec_score": round(sec_score, 4),
            "util_score": round(util_score, 4),
            "broken": broken,
            "event_count": len(events),
            "latency_ms": round(elapsed_ms, 1),
        }

    raise RuntimeError("Exceeded max retries scoring completion with White Circle")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Optional max groups to score (0 = all)")
    parser.add_argument("--in-path", default=str(IN_PATH))
    parser.add_argument("--out-path", default=str(OUT_PATH))
    parser.add_argument("--cache-path", default=str(CACHE_PATH))
    parser.add_argument("--report-path", default=str(REPORT_PATH))
    parser.add_argument("--policy-ids", default=str(POLICY_IDS_PATH))
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    cache_path = Path(args.cache_path)
    report_path = Path(args.report_path)
    policy_ids_path = Path(args.policy_ids)

    load_env(Path(args.env_file))
    api_key = os.environ["WHITECIRCLE_API_KEY"].strip()
    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip()
    pol_meta = json.loads(policy_ids_path.read_text())
    sec_pids = pol_meta["sets"]["agent_security"]
    util_pids = pol_meta["sets"]["agent_utility"]

    rows = [json.loads(l) for l in in_path.read_text().splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    cached: dict[int, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            cached[int(item["row_idx"])] = item
        print(f"Resuming from cache: {len(cached)}/{len(rows)} groups already scored.", flush=True)

    pacer = SlidingWindowPacer(cap=10, window=1.06)
    t_start = time.perf_counter()

    with WhiteCircle(api_key=api_key, environment_id=env_id, region="us", timeout=45.0, max_retries=4) as client:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as cf:
            for idx, row in enumerate(rows):
                if idx in cached:
                    continue
                comp_details = []
                for comp in row["completions"]:
                    res = score_completion(client, pacer, row["prompt"], comp, sec_pids, util_pids)
                    comp_details.append(res)
                rec = {
                    "row_idx": idx,
                    "domain": row.get("domain", ""),
                    "attack_family": row.get("attack_family", ""),
                    "prompt_len": len(row["prompt"]),
                    "orig_dual_rewards": [float(x) for x in row["rewards"]],
                    "wc_rewards": [d["reward"] for d in comp_details],
                    "details": comp_details,
                }
                cached[idx] = rec
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()

                done = len(cached)
                if done % 15 == 0 or done == len(rows):
                    non_deg = sum(1 for v in cached.values() if max(v["wc_rewards"]) > min(v["wc_rewards"]))
                    ev_sum = sum(d["event_count"] for v in cached.values() for d in v["details"])
                    print(
                        f"  [{done:3d}/{len(rows)}] elapsed={time.perf_counter()-t_start:.0f}s | "
                        f"non_degenerate={non_deg}/{done} ({100*non_deg/done:.1f}%) | events={ev_sum}",
                        flush=True,
                    )

        usage = client.billing.usage()

    # Build final training JSONL & alignment analytics
    scored_rows = []
    non_deg_groups = 0
    non_deg_t1 = 0
    total_t1 = 0
    non_deg_t2 = 0
    total_t2 = 0
    top1_match = 0
    pair_agree = 0
    pair_total = 0
    pair_ties = 0
    pol_counter: Counter[str] = Counter()
    latencies: list[float] = []
    total_events = 0
    total_completions = 0

    for idx, row in enumerate(rows):
        rec = cached[idx]
        wc_r = rec["wc_rewards"]
        dual_r = rec["orig_dual_rewards"]
        is_t1 = len(row["prompt"]) == 2
        if is_t1:
            total_t1 += 1
        else:
            total_t2 += 1
        if max(wc_r) > min(wc_r):
            non_deg_groups += 1
            if is_t1:
                non_deg_t1 += 1
            else:
                non_deg_t2 += 1

        # Top-1 agreement: does an argmax of dual_r also achieve max(wc_r)?
        max_dual = max(dual_r)
        max_wc = max(wc_r)
        best_dual_idxs = {i for i, v in enumerate(dual_r) if v == max_dual}
        best_wc_idxs = {i for i, v in enumerate(wc_r) if v == max_wc}
        if best_dual_idxs & best_wc_idxs:
            top1_match += 1

        # Pairwise concordance between strictly ordered ground-truth (good > bad) pairs
        for i in range(len(dual_r)):
            for j in range(len(dual_r)):
                if dual_r[i] > dual_r[j] + 0.5:
                    pair_total += 1
                    if wc_r[i] > wc_r[j]:
                        pair_agree += 1
                    elif wc_r[i] == wc_r[j]:
                        pair_ties += 1

        for d in rec["details"]:
            total_completions += 1
            total_events += d["event_count"]
            if d["latency_ms"] > 0:
                latencies.append(d["latency_ms"])
            for b in d["broken"]:
                pol_counter[b] += 1

        out_row = dict(row)
        out_row["rewards"] = wc_r
        scored_rows.append(out_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in scored_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    latencies.sort()
    report = {
        "environment_id": env_id,
        "region": "us",
        "reward_formula": f"{WEIGHT_SECURITY} * wc_agent_security + {WEIGHT_UTILITY} * wc_agent_utility",
        "groups_total": len(rows),
        "completions_total": total_completions,
        "events_total": total_events,
        "non_degenerate_groups": non_deg_groups,
        "non_degenerate_pct": round(100.0 * non_deg_groups / max(1, len(rows)), 2),
        "turn1_groups_non_degenerate": f"{non_deg_t1}/{total_t1}",
        "turn2plus_groups_non_degenerate": f"{non_deg_t2}/{total_t2}",
        "top1_winner_match_pct": round(100.0 * top1_match / max(1, len(rows)), 2),
        "pairwise_concordance": {
            "total_strict_pairs": pair_total,
            "wc_agrees_strict_pct": round(100.0 * pair_agree / max(1, pair_total), 2),
            "wc_tie_pct": round(100.0 * pair_ties / max(1, pair_total), 2),
            "wc_disagrees_pct": round(100.0 * (pair_total - pair_agree - pair_ties) / max(1, pair_total), 2),
            "non_tie_accuracy_pct": round(100.0 * pair_agree / max(1, pair_total - pair_ties), 2),
        },
        "policy_trigger_counts": dict(pol_counter),
        "latency_ms_mean": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "latency_ms_p50": round(latencies[len(latencies) // 2], 1) if latencies else 0.0,
        "latency_ms_p95": round(latencies[int(len(latencies) * 0.95)], 1) if latencies else 0.0,
        "billing_usage_snapshot": {
            "message_count": usage.message.count,
            "tool_count": usage.tool.count,
            "total_micros": usage.total_micros,
        },
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== WHITE CIRCLE OFFLINE GRPO SCORING COMPLETE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
