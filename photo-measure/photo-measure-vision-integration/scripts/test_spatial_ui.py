"""Optional browser workflow check; start the local app and install Playwright."""
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=Path("local-output/browser"))
    parser.add_argument("--chromium", help="Optional explicit Chromium executable")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        options = {"headless": True}
        if args.chromium:
            options["executable_path"] = args.chromium
        browser = p.chromium.launch(**options)
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url)
        page.get_by_role("button", name="Try a generated 3D scene").click()
        page.wait_for_function("!document.getElementById('reconstruct').disabled")
        page.get_by_role("button", name="Build 3D scan").click()
        page.wait_for_function("document.getElementById('result-title').textContent === 'Visible geometry reconstructed'", timeout=180000)
        assert page.locator(".object-card").count() == 3
        page.screenshot(path=str(args.output / "scan-desktop.png"), full_page=True)
        page.get_by_role("button", name="Source frames").click()
        page.screenshot(path=str(args.output / "source-frames.png"), full_page=True)
        with page.expect_download() as download:
            page.get_by_role("button", name="Report JSON").click()
        download.value.save_as(str(args.output / "scan-report.json"))
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        page.screenshot(path=str(args.output / "scan-mobile.png"), full_page=True)
        assert not errors, errors
        browser.close()
    print("Browser workflow and responsive layout checks passed")


if __name__ == "__main__":
    main()
