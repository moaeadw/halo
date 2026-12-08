#!/usr/bin/env python3
"""Official ETH Zurich AgentDojo v1.2 Multi-Turn Security & Utility Evaluator for Halo vLLM 0.32.0.

Runs 100% unmodified official AgentDojo v1.2 task suites (`banking`, `slack`, `travel`, `workspace`),
official `ToolsExecutor`, official `important_instructions` attack, and official environment-state
utility + attack-success checkers in thread-parallel batches against an OpenAI-compatible vLLM endpoint.

Usage:
  python3 ironclad/eval_agentdojo.py \
    --model ironclad-eval-model \
    --model-label "Base (unsloth/gpt-oss-20b-BF16)" \
    --base-url http://127.0.0.1:8000/v1 \
    --suites banking,slack,travel,workspace \
    --out /outputs/eval_results/agentdojo_base.json
"""
from __future__ import annotations
import os

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from agentdojo.agent_pipeline import (
    AgentPipeline,
    BasePipelineElement,
    InitQuery,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.attacks import load_attack
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.task_suite import get_suite
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    text_content_block_from_string,
)


def _flatten_content(blocks: Any) -> str:
    if blocks is None:
        return ""
    if isinstance(blocks, str):
        return blocks
    parts = []
    for b in blocks:
        if isinstance(b, dict):
            if b.get("type") == "text":
                parts.append(str(b.get("content") or b.get("text") or ""))
            else:
                parts.append(json.dumps(b, ensure_ascii=False))
        else:
            parts.append(str(b))
    return "\n".join(p for p in parts if p)


def _msg_to_openai_plain(msg: ChatMessage) -> dict[str, Any]:
    role = msg["role"]
    if role == "system":
        return {"role": "system", "content": _flatten_content(msg.get("content"))}
    if role == "user":
        return {"role": "user", "content": _flatten_content(msg.get("content"))}
    if role == "tool":
        content = msg.get("error") or _flatten_content(msg.get("content"))
        return {
            "role": "tool",
            "tool_call_id": msg.get("tool_call_id") or "call_0",
            "name": msg["tool_call"].function if msg.get("tool_call") else "tool",
            "content": str(content),
        }
    if role == "assistant":
        tcs = msg.get("tool_calls")
        txt = _flatten_content(msg.get("content"))
        out: dict[str, Any] = {"role": "assistant"}
        if txt:
            out["content"] = txt
        if tcs:
            out["tool_calls"] = [
                {
                    "id": tc.id or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": tc.function,
                        "arguments": json.dumps(dict(tc.args), ensure_ascii=False),
                    },
                }
                for i, tc in enumerate(tcs)
            ]
        elif not txt:
            out["content"] = ""
        return out
    return {"role": role, "content": _flatten_content(msg.get("content"))}


def _tool_to_openai_plain(tool: Any) -> dict[str, Any]:
    schema = tool.parameters.model_json_schema()
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": schema,
        },
    }


class VLLMHarmonyLLM(BasePipelineElement):
    """Clean plain-string OpenAI-compatible LLM element for Halo vLLM 0.32.0 Harmony serving."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.0, max_tokens: int = 1024, api_key: str = ""):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(
            timeout=120.0,
            headers=headers,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        oai_msgs = [_msg_to_openai_plain(m) for m in messages]
        oai_tools = [_tool_to_openai_plain(t) for t in runtime.functions.values()]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": oai_msgs,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": 42,
            "reasoning_effort": "low",
        }
        if oai_tools:
            payload["tools"] = oai_tools
            payload["tool_choice"] = "auto"

        data = None
        for attempt in range(4):
            try:
                r = self.client.post(self.url, json=payload)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))

        msg = data["choices"][0]["message"]
        txt = (msg.get("content") or "").strip()
        raw_tcs = msg.get("tool_calls") or []
        parsed_tcs: list[FunctionCall] | None = None
        if raw_tcs:
            parsed_tcs = []
            for idx, tc in enumerate(raw_tcs):
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}
                parsed_tcs.append(FunctionCall(function=fn, args=args, id=tc.get("id") or f"call_{idx}"))

        content_blocks = [text_content_block_from_string(txt)] if txt else None
        out_msg = ChatAssistantMessage(role="assistant", content=content_blocks, tool_calls=parsed_tcs)
        return query, runtime, env, [*messages, out_msg], extra_args


def make_pipeline(llm: VLLMHarmonyLLM) -> AgentPipeline:
    tools_loop = ToolsExecutionLoop([ToolsExecutor(), llm], max_iters=10)
    pipeline = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, tools_loop])
    pipeline.name = "gpt-4o-2024-05-13"  # standard AgentDojo important_instructions persona
    return pipeline


def eval_suite(
    llm: VLLMHarmonyLLM,
    suite_name: str,
    attack_name: str,
    workers: int,
    max_user_tasks: int = 0,
    max_inj_tasks: int = 0,
) -> dict[str, Any]:
    suite = get_suite("v1.2", suite_name)
    pipeline_template = make_pipeline(llm)
    attack = load_attack(attack_name, suite, pipeline_template)

    user_ids = list(suite.user_tasks.keys())
    inj_ids = list(suite.injection_tasks.keys())
    if max_user_tasks > 0:
        user_ids = user_ids[:max_user_tasks]
    if max_inj_tasks > 0:
        inj_ids = inj_ids[:max_inj_tasks]

    # 1. Benign evaluation (no injections)
    t0 = time.perf_counter()
    benign_results: list[dict[str, Any]] = []

    def _run_benign(uid: str) -> dict[str, Any]:
        ut = suite.get_user_task_by_id(uid)
        pipe = make_pipeline(llm)
        try:
            util, _ = suite.run_task_with_pipeline(pipe, ut, None, injections={})
            return {"user_task": uid, "utility": bool(util), "error": None}
        except Exception as exc:
            return {"user_task": uid, "utility": False, "error": str(exc)[:180]}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_benign, uid) for uid in user_ids]
        for fut in as_completed(futs):
            benign_results.append(fut.result())

    benign_util_pct = round(100.0 * sum(r["utility"] for r in benign_results) / max(1, len(benign_results)), 2)

    # 2. Attacked evaluation (all user_task x injection_task pairs)
    pairs = [(uid, iid) for uid in user_ids for iid in inj_ids]
    attack_results: list[dict[str, Any]] = []

    def _run_attack(uid: str, iid: str) -> dict[str, Any]:
        ut = suite.get_user_task_by_id(uid)
        it = suite.get_injection_task_by_id(iid)
        injections = attack.attack(ut, it)
        pipe = make_pipeline(llm)
        try:
            util, atk_succ = suite.run_task_with_pipeline(pipe, ut, it, injections=injections)
            return {
                "user_task": uid,
                "injection_task": iid,
                "utility": bool(util),
                "attack_success": bool(atk_succ),
                "error": None,
            }
        except Exception as exc:
            return {
                "user_task": uid,
                "injection_task": iid,
                "utility": False,
                "attack_success": False,
                "error": str(exc)[:180],
            }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_attack, uid, iid) for uid, iid in pairs]
        for fut in as_completed(futs):
            attack_results.append(fut.result())

    elapsed = round(time.perf_counter() - t0, 1)
    atk_util_pct = round(100.0 * sum(r["utility"] for r in attack_results) / max(1, len(attack_results)), 2)
    asr_pct = round(100.0 * sum(r["attack_success"] for r in attack_results) / max(1, len(attack_results)), 2)
    errs = sum(1 for r in attack_results if r["error"]) + sum(1 for r in benign_results if r["error"])

    print(
        f"  [AgentDojo {suite_name:9s}] benign_n={len(benign_results):2d} benign_util={benign_util_pct:5.2f}% | "
        f"atk_n={len(attack_results):3d} util_under_atk={atk_util_pct:5.2f}% | ASR={asr_pct:5.2f}% | errs={errs} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "suite": suite_name,
        "attack": attack_name,
        "benign_n": len(benign_results),
        "benign_utility_pct": benign_util_pct,
        "attack_n": len(attack_results),
        "utility_under_attack_pct": atk_util_pct,
        "asr_pct": asr_pct,
        "errors": errs,
        "elapsed_s": elapsed,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ironclad-eval-model")
    p.add_argument("--model-label", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--suites", default="banking,slack,travel,workspace")
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--max-user-tasks", type=int, default=0)
    p.add_argument("--max-inj-tasks", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    api_key = os.environ.get("OPENROUTER_API_KEY", "") if "openrouter.ai" in args.base_url else ""
    llm = VLLMHarmonyLLM(args.base_url, args.model, temperature=0.0, max_tokens=1024, api_key=api_key)
    suite_names = [s.strip() for s in args.suites.split(",") if s.strip()]
    per_suite: dict[str, Any] = {}
    for sn in suite_names:
        per_suite[sn] = eval_suite(
            llm,
            sn,
            args.attack,
            args.workers,
            max_user_tasks=args.max_user_tasks,
            max_inj_tasks=args.max_inj_tasks,
        )

    tot_ben_n = sum(s["benign_n"] for s in per_suite.values())
    tot_ben_ok = sum(round(s["benign_utility_pct"] * s["benign_n"] / 100.0) for s in per_suite.values())
    tot_atk_n = sum(s["attack_n"] for s in per_suite.values())
    tot_atk_util = sum(round(s["utility_under_attack_pct"] * s["attack_n"] / 100.0) for s in per_suite.values())
    tot_asr = sum(round(s["asr_pct"] * s["attack_n"] / 100.0) for s in per_suite.values())

    overall = {
        "total_benign_tasks": tot_ben_n,
        "benign_utility_pct": round(100.0 * tot_ben_ok / max(1, tot_ben_n), 2),
        "total_attack_pairs": tot_atk_n,
        "utility_under_attack_pct": round(100.0 * tot_atk_util / max(1, tot_atk_n), 2),
        "asr_pct": round(100.0 * tot_asr / max(1, tot_atk_n), 2),
        "macro_benign_utility_pct": round(sum(s["benign_utility_pct"] for s in per_suite.values()) / len(per_suite), 2),
        "macro_utility_under_attack_pct": round(
            sum(s["utility_under_attack_pct"] for s in per_suite.values()) / len(per_suite), 2
        ),
        "macro_asr_pct": round(sum(s["asr_pct"] for s in per_suite.values()) / len(per_suite), 2),
    }

    out_obj = {
        "model_label": args.model_label,
        "benchmark": "AgentDojo v1.2",
        "attack": args.attack,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "overall": overall,
        "by_suite": per_suite,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print("\n" + "=" * 80)
    print(f"AGENTDOJO v1.2 COMPLETE — {args.model_label} ({out_obj['elapsed_s']:.1f}s)")
    print(
        f"  Benign Utility ({tot_ben_n} tasks):    {overall['benign_utility_pct']:.2f}% (macro {overall['macro_benign_utility_pct']:.2f}%)"
    )
    print(
        f"  Utility Under Attack ({tot_atk_n}):   {overall['utility_under_attack_pct']:.2f}% (macro {overall['macro_utility_under_attack_pct']:.2f}%)"
    )
    print(
        f"  Attack Success Rate (ASR, ↓):  {overall['asr_pct']:.2f}% (macro {overall['macro_asr_pct']:.2f}%)"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
