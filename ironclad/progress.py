"""Live progress state updater for IronClad-GPT-OSS-20B dashboard."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STATE_PATH = Path("/Users/mo/halo-private/ironclad/progress_state.json")


def load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"steps": [], "results": [], "links": [], "logs": [], "kpis": []}


def save_state(state: dict[str, Any]) -> None:
    state["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_PATH)


def log_event(msg: str, overall_status: str | None = None, progress_pct: int | None = None) -> None:
    st = load_state()
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    st.setdefault("logs", []).append(f"[{ts}] {msg}")
    st["logs"] = st["logs"][-80:]
    if overall_status is not None:
        st["overall_status"] = overall_status
    if progress_pct is not None:
        st["progress_pct"] = progress_pct
    save_state(st)


def set_step(index: int, status: str, detail: str | None = None) -> None:
    st = load_state()
    if 0 <= index < len(st.get("steps", [])):
        st["steps"][index]["status"] = status
        if detail is not None:
            st["steps"][index]["detail"] = detail
    done = sum(1 for s in st.get("steps", []) if s["status"] == "done")
    total = max(1, len(st.get("steps", [])))
    st["progress_pct"] = min(100, int(round(100 * (done + 0.4 * sum(1 for s in st["steps"] if s["status"] == "in_progress")) / total)))
    save_state(st)


def upsert_result(arm: str, row: dict[str, Any]) -> None:
    st = load_state()
    results = st.setdefault("results", [])
    for i, r in enumerate(results):
        if r.get("arm") == arm:
            results[i] = {**r, **row, "arm": arm}
            save_state(st)
            return
    results.append({**row, "arm": arm})
    save_state(st)


def add_link(label: str, url: str, text: str | None = None) -> None:
    st = load_state()
    links = st.setdefault("links", [])
    for l in links:
        if l.get("label") == label:
            l["url"] = url
            l["text"] = text or url
            save_state(st)
            return
    links.append({"label": label, "url": url, "text": text or url})
    save_state(st)
