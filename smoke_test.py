import subprocess
import sys
import time
from playwright.sync_api import sync_playwright


def test_ui(tmp_path):
    proc = subprocess.Popen([sys.executable, "-m", "modellineage", "gui"], cwd=tmp_path)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            for _ in range(60):
                try:
                    page.goto("http://127.0.0.1:8765")
                    break
                except Exception:
                    time.sleep(0.5)
            page.locator("button").click()
            page.wait_for_selector("td", timeout=240000)
            page.wait_for_function("document.querySelector('img').naturalWidth > 0")
            assert page.locator("a").get_attribute("href") == "/report.json"
            browser.close()
    finally:
        proc.terminate()
        proc.wait()
