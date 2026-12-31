"""Optional offline checks for Chromium and Playwright."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

from audit import build

data = build()
url = Path("Quantivraxis-v1.4-Report.html").resolve().as_uri()
with sync_playwright() as api:
    browser = api.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH"), headless=True
    )
    for w in (320, 360, 390, 1280):
        p = browser.new_page(offline=True, viewport={"width": w, "height": 990})
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(url)
        assert p.is_visible("#choose") and not errors, errors
        p.locator("details").evaluate_all("nodes=>nodes.forEach(n=>n.open=true)")
        if os.getenv("SNAPSHOT_DIR"):
            p.screenshot(path=str(Path(os.getenv("SNAPSHOT_DIR")) / f"v14-{w}.png"))
        assert p.locator("#event option").count() == len(data["cross"])
        for i, x in enumerate(
            sorted(data["cross"], key=lambda e: e["model"] != "qwen")
        ):
            p.select_option("#event", str(i))
            assert [
                t.splitlines()[0] for t in p.locator("#matrix td").all_inner_texts()
            ] == [str(x["cells"][k]["winner"]) for k in ("0/0", "0/4", "4/0", "4/4")]
        for k, m in data["models"].items():
            p.select_option("#model", k)
            for t, c in m["cases"].items():
                p.select_option("#task", t)
                assert p.locator(".diff").count() == len(c["diffs"]["native"]) + len(
                    c["diffs"]["level4"]
                )
                assert (
                    p.locator(".strip span").count() == 384
                    and p.inner_text("#output").strip()
                )
                assert p.evaluate("document.body.scrollWidth<=innerWidth"), w
        assert not errors, errors
        p.close()
        print(w, "passed")
    p = browser.new_page(offline=True, java_script_enabled=False)
    p.goto(url)
    assert "8580" in p.inner_text("#matrix") and not p.is_visible("#explore")
    browser.close()
