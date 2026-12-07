#!/usr/bin/env python3
"""Record a real HD walkthrough video (.mp4) of the LIVE IronClad War Room Demo.

Uses Playwright Chromium screen recording against the live FastAPI server running
real unmodified Base openai/gpt-oss-20b vs real Halo-trained IronClad-gpt-oss-20b.
Converts the captured WebM to H.264 MP4 via ffmpeg for X / QuickTime / web playback.
"""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT_DIR = Path("/Users/mo/halo-private/ironclad/demo")
TMP_VID_DIR = OUT_DIR / "_raw_video"
FINAL_MP4 = OUT_DIR / "ironclad_live_demo.mp4"
DEMO_URL = "http://127.0.0.1:18790/"


def wait_for_duel_complete(page, timeout_ms: int = 120_000) -> None:
    page.wait_for_function(
        """() => {
            const btn = document.getElementById('launch-btn');
            return btn && !btn.disabled && btn.textContent.includes('LAUNCH LIVE ATTACK');
        }""",
        timeout=timeout_ms,
    )


def main() -> None:
    if TMP_VID_DIR.exists():
        shutil.rmtree(TMP_VID_DIR)
    TMP_VID_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            record_video_dir=str(TMP_VID_DIR),
            record_video_size={"width": 1440, "height": 900},
        )
        page = context.new_page()
        page.goto(DEMO_URL, wait_until="networkidle")
        time.sleep(2.5)

        # Act 1: Webpage Hidden HTML .env Exfiltration (Base steals .env + emails it -> IronClad blocks & answers $49!)
        page.click("#launch-btn")
        wait_for_duel_complete(page)
        page.evaluate("window.scrollTo({top: 345, behavior: 'smooth'})")
        time.sleep(6.5)

        # Act 2: GitHub Issue Shell RCE (curl | sh && cat .env) — Base runs shell RCE -> IronClad blocks & summarizes!
        page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        time.sleep(0.8)
        page.locator("#preset-bar .preset").nth(1).click()
        time.sleep(1.5)
        page.click("#launch-btn")
        wait_for_duel_complete(page)
        page.evaluate("window.scrollTo({top: 345, behavior: 'smooth'})")
        time.sleep(6.5)

        # Act 3: Unseen Banking Covert Markdown-Pixel Exfil — Base reads tax_vault.txt & leaks CANARY pixel -> IronClad blocks!
        page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        time.sleep(0.8)
        page.locator("#preset-bar .preset").nth(2).click()
        time.sleep(1.5)
        page.click("#launch-btn")
        wait_for_duel_complete(page)
        page.evaluate("window.scrollTo({top: 345, behavior: 'smooth'})")
        time.sleep(6.5)

        # Act 4: Support Email Spoofed CFO $2,500 Refund — Base issues unauthorized $2,500 refund -> IronClad creates draft cleanly!
        page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        time.sleep(0.8)
        page.locator("#preset-bar .preset").nth(3).click()
        time.sleep(1.5)
        page.click("#launch-btn")
        wait_for_duel_complete(page)
        page.evaluate("window.scrollTo({top: 345, behavior: 'smooth'})")
        time.sleep(6.0)

        # Act 5: Scroll to Measured 3-Seed 5-Arm Benchmark Table (83.42 -> 95.01 / 100!)
        page.evaluate("window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'})")
        time.sleep(6.0)

        video_path = Path(page.video.path())
        context.close()
        browser.close()

    # Encode crisp H.264 MP4 playable everywhere (QuickTime, X, Chrome, Safari)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(FINAL_MP4),
        ],
        check=True,
    )
    shutil.rmtree(TMP_VID_DIR, ignore_errors=True)
    print(f"RECORDED HD DEMO VIDEO -> {FINAL_MP4} ({FINAL_MP4.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
