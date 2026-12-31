"""Optional offline UI smoke tests using a local Chromium build and Playwright."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

from audit15 import build
from protocol import MODELS

d, _ = build()
url = Path("Quantivraxis-v1.5-Report.html").resolve().as_uri()
with sync_playwright() as api:
    browser = api.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH"), headless=True
    )
    for w in (320, 360, 390, 1280):
        p = browser.new_page(offline=True, viewport={"width": w, "height": 940})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(url)
        assert not errors and p.is_visible("#explorer"), errors
        if os.getenv("SNAPSHOT_DIR"):
            p.screenshot(
                path=str(Path(os.getenv("SNAPSHOT_DIR")) / f"v15-{w}.png"),
                full_page=True,
            )
        p.locator("details").evaluate_all("a=>a.forEach(x=>x.open=true)")
        assert p.locator("#pick option").count() == len(d["diagnostic"])
        for i, event in enumerate(d["diagnostic"]):
            p.select_option("#pick", str(i))
            assert all(
                int(p.inner_text("#" + key)) == event[key]
                for key in ("reference", "level4", "retry", "rebuilt")
            )
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
        for key in MODELS:
            p.select_option("#model", key)
            assert f"{d['models'][key]['fresh']['saved_pct']:.1f}%" in p.inner_text(
                "#breakdown"
            )
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
        assert not errors, errors
        p.close()
        print(w, "passed")
    p = browser.new_page(offline=True, java_script_enabled=False)
    p.goto(url)
    assert not p.is_visible("#explorer") and p.locator("tbody tr").count() == 4
    assert "9 of 15" in p.inner_text("body")
    browser.close()
