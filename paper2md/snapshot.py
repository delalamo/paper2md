"""Static snapshots of dynamic web figures (inline SVG, canvas, iframes, custom elements).

One headless Chromium load per page (Playwright); each target is located by id/CSS first and
XPath second, then screenshotted at 2x device scale. Text and TeX still come from the static HTML;
this only preserves what a dynamic figure looked like.
"""
from __future__ import annotations

import time
from pathlib import Path


def snapshot(url: str, out_dir: Path, targets: list[dict]) -> dict:
    from playwright.sync_api import sync_playwright
    res = {"url": url, "results": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Exception as e:
            raise RuntimeError("headless Chromium is not installed; run `paper2md setup` "
                               "(or `python -m playwright install chromium`)") from e
        try:
            ctx = browser.new_context(viewport={"width": 1280, "height": 1000}, device_scale_factor=2)
            page = ctx.new_page()
            try:
                page.goto(url, wait_until="networkidle", timeout=60000)
            except Exception as e:  # keep going with whatever rendered
                res["load_warning"] = str(e)[:200]
            page.wait_for_timeout(2500)
            for t in targets:
                out = Path(out_dir) / t["file"]
                try:
                    loc = page.locator(t["css"]).first if t.get("css") else None
                    if (loc is None or loc.count() == 0) and t.get("xpath"):
                        loc = page.locator("xpath=" + t["xpath"]).first
                    if loc is None or loc.count() == 0:
                        raise RuntimeError("element not found in rendered page")
                    loc.scroll_into_view_if_needed(timeout=10000)
                    page.wait_for_timeout(400)
                    box = loc.bounding_box()
                    if not box or box["width"] < 4 or box["height"] < 4:
                        raise RuntimeError("element has no rendered size")
                    loc.screenshot(path=str(out), timeout=20000)
                    res["results"][t["id"]] = {"ok": True, "file": t["file"], "width": round(box["width"]),
                                               "height": round(box["height"])}
                except Exception as e:
                    res["results"][t["id"]] = {"ok": False, "error": str(e).split("\n")[0][:200]}
        finally:
            browser.close()
    return res
