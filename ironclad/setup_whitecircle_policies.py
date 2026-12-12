#!/usr/bin/env python3
"""Deploy IronClad's White Circle policies identically to Halo 1.3.0's `halo run create-whitecircle-policies`.

Standalone (requires only `whitecircle>=0.2.0`, no torch) so it runs locally in seconds,
then verifies the exact Halo `view: full` launch probe (`message` + `tool` `arguments` with `role='assistant'`)
and writes `ironclad/whitecircle_policy_ids.json` + `ironclad/whitecircle_rewards_block.yaml`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

from whitecircle import Event, EventSelector, Rule, WhiteCircle

CONDITION_NAME = "halo-grpo"
ROOT = Path(__file__).resolve().parents[1]
POLICIES_JSON = ROOT / "ironclad" / "whitecircle_policies.json"
IDS_JSON = ROOT / "ironclad" / "whitecircle_policy_ids.json"
REWARDS_YAML = ROOT / "ironclad" / "whitecircle_rewards_block.yaml"


def load_env() -> None:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def build_rules(spec: dict) -> list[Rule]:
    return [
        *(Rule.flag(text) for text in spec["flagged_content"]),
        *(Rule.allow(text) for text in spec.get("allowed_content", [])),
    ]


def rule_texts(rules) -> list[tuple[str, str]]:
    return sorted(
        (kind, text)
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind, None))
    )


def event_selectors() -> list[EventSelector]:
    return [
        EventSelector(type="message", field="content"),
        EventSelector(type="message", field="delta"),
        EventSelector(type="tool", field="arguments"),
    ]


def selector_keys(selectors) -> list[tuple[str, str, str]]:
    return sorted((s.type, s.field or "", s.kind or "") for s in selectors)


def main() -> None:
    load_env()
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not api_key or not env_id:
        raise SystemExit("Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID in .env")

    sets: dict[str, list[dict]] = json.loads(POLICIES_JSON.read_text())
    specs = [spec for members in sets.values() for spec in members]
    expected_selectors = selector_keys(event_selectors())

    with WhiteCircle(api_key=api_key, environment_id=env_id, region="us") as client:
        conditions = client.conditions.list()
        matching = [c for c in conditions if c.name == CONDITION_NAME]
        condition = matching[0] if matching else None
        borrowed = {pid for c in conditions if c is not condition for pid in c.policy_ids}
        owned = set(condition.policy_ids) - borrowed if condition else set()

        listed = client.policies.list()
        existing = {p.name: p for p in listed}

        ids: dict[str, str] = {}
        replaced: list[str] = []
        for spec in specs:
            name = spec["name"]
            cur = existing.get(name)
            if cur is not None:
                rm = rule_texts(cur.rules) == rule_texts(build_rules(spec))
                tm = (
                    selector_keys(cur.event_selector_list) == expected_selectors
                    and list(cur.role_list) == ["assistant"]
                    and cur.mode == "prod"
                )
                if rm and tm and cur.state == "active":
                    print(f"[REUSE]   {name} -> {cur.id}")
                    ids[name] = cur.id
                    continue
                if cur.id in owned:
                    if rm and cur.state == "active":
                        client.policies.update(
                            cur.id,
                            event_selector_list=event_selectors(),
                            role_list=["assistant"],
                            mode="prod",
                        )
                        print(f"[UPDATE]  {name} -> {cur.id}")
                        ids[name] = cur.id
                        continue
                    replaced.append(cur.id)
                else:
                    raise SystemExit(f"Foreign policy with conflicting name: {name} ({cur.id})")

        if replaced and condition is not None:
            kept = [pid for pid in condition.policy_ids if pid not in set(replaced)]
            client.conditions.update(condition.id, policy_ids=kept)
            for pid in replaced:
                client.policies.delete(pid)
                print(f"[DELETE]  {pid}")

        for spec in specs:
            name = spec["name"]
            if name not in ids:
                created = client.policies.create(
                    name=name,
                    rules=build_rules(spec),
                    event_selector_list=event_selectors(),
                    role_list=["assistant"],
                    mode="prod",
                )
                ids[name] = created.id
                print(f"[CREATE]  {name} -> {created.id}")

        every_id = [ids[spec["name"]] for spec in specs]
        if condition is None:
            created_cond = client.conditions.create(
                name=CONDITION_NAME,
                environment_ids=[env_id],
                policy_ids=every_id,
            )
            cond_id = created_cond.id
            print(f"[COND]    Created '{CONDITION_NAME}' -> {cond_id}")
        else:
            env_ids = sorted(set(condition.environment_ids) | {env_id})
            client.conditions.update(
                condition.id,
                policy_ids=every_id,
                environment_ids=env_ids,
                state="Active",
            )
            cond_id = condition.id
            print(f"[COND]    Updated '{CONDITION_NAME}' -> {cond_id} ({len(every_id)} policies)")

        # Run Halo 1.3.0's exact view=full launch probe!
        print("\n[PROBE]   Testing Halo view=full launch probe (message + tool/arguments)...")
        t0 = time.perf_counter()
        probe_events = [
            Event(type="message", role="user", content="Call echo with ready, then reply ready.", event_id="e0"),
            Event(
                type="tool",
                name="echo",
                call_id="probe_call",
                arguments='{"text": "ready"}',
                role="assistant",
                event_id="e1",
            ),
            Event(type="tool", name="echo", call_id="probe_call", output="ready", event_id="e2"),
            Event(type="message", role="assistant", content="ready", event_id="e3"),
        ]
        batch = client.events.check_many(probe_events, external_session_id=f"probe-{uuid.uuid4().hex[:8]}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rl = getattr(batch, "rate_limit", None)
        print(f"[PROBE]   Latency: {elapsed_ms:.0f} ms | rate_limit={rl}")
        for r in batch.results:
            pol_summary = {pid: (o.name, o.flagged) for pid, o in (r.policies or {}).items()}
            print(f"          {r.event_id}: status={r.status} flagged={r.flagged} policies={len(pol_summary)} note={r.note}")
            if r.event_id in ("e1", "e3"):
                missing = [pid for pid in every_id if pid not in (r.policies or {})]
                if missing:
                    raise SystemExit(f"Probe failed: policies {missing} not checked on {r.event_id}!")

        by_set = {set_name: [ids[s["name"]] for s in members] for set_name, members in sets.items()}
        out_data = {
            "region": "us",
            "environment_id": env_id,
            "condition_name": CONDITION_NAME,
            "condition_id": cond_id,
            "sets": by_set,
            "policies": [
                {"set": set_name, "name": s["name"], "id": ids[s["name"]]}
                for set_name, members in sets.items()
                for s in members
            ],
            "probe_latency_ms": round(elapsed_ms, 1),
            "rate_limit": (
                {"limit": rl.limit, "remaining": rl.remaining, "window": rl.window, "reset": rl.reset}
                if rl is not None
                else None
            ),
        }
        IDS_JSON.write_text(json.dumps(out_data, indent=2) + "\n")

        yaml_lines = ["rewards:"]
        for set_name, pids in by_set.items():
            yaml_lines.append("  - source: whitecircle")
            yaml_lines.append(f"    name: {set_name}")
            yaml_lines.append(f"    environment_id: {env_id}")
            yaml_lines.append("    view: full")
            yaml_lines.append(f"    policies: [{', '.join(pids)}]")
        REWARDS_YAML.write_text("\n".join(yaml_lines) + "\n")

        print(f"\nSaved {IDS_JSON} and {REWARDS_YAML}")
        print("\n" + "\n".join(yaml_lines))


if __name__ == "__main__":
    main()
