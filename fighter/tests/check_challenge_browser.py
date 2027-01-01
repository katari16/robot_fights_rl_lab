"""Exercise the local arena in Chromium with the real GPU queue and ONNX worker."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(url, output):
    output.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, args=["--no-sandbox", "--enable-unsafe-swiftshader"]
        )
        page = browser.new_page(
            viewport={"width": 1370, "height": 975}, accept_downloads=True
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda msg: (
                print(msg.text[:240], flush=True) if msg.type == "error" else None
            ),
        )
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_function(
            "document.querySelector('#loading').hidden", timeout=90000
        )
        page.fill("#username", "starter.mixed")
        page.set_input_files(
            "#file",
            {
                "name": "bad.onnx",
                "mimeType": "application/octet-stream",
                "buffer": b"not an ONNX file",
            },
        )
        page.click("#submit")
        page.wait_for_selector("#status.error")
        assert "ONNX" in page.inner_text("#status")
        print("Invalid upload rejected", flush=True)
        page.click('[data-style="jab"]')
        page.wait_for_function(
            "document.querySelector('#filename').textContent === 'jab.onnx'"
        )
        data = page.request.get(url + "mixed.onnx").body()
        page.fill("#username", "starter.mixed")
        page.set_input_files(
            "#file",
            {
                "name": "mixed.onnx",
                "mimeType": "application/octet-stream",
                "buffer": data,
            },
        )
        page.select_option("#mode", "practice")
        with page.expect_response("**/api/run") as accepted:
            page.click("#submit")
        job = accepted.value.json()
        assert job["status"] == "queued" and job["mode"] == "practice"
        print("Queued", job["id"], flush=True)
        page.wait_for_function(
            "id=>sessionStorage.getItem('g1-pending')===id", arg=job["id"]
        )
        page.reload(wait_until="domcontentloaded")
        print(
            "Reloaded",
            page.evaluate("sessionStorage.getItem('g1-pending')"),
            flush=True,
        )
        page.wait_for_function(
            "document.querySelector('#loading').hidden", timeout=90000
        )
        print("Status after reload", page.inner_text("#status"), flush=True)
        page.wait_for_function(
            "document.querySelector('#status').textContent.startsWith('Match complete')||document.querySelector('#status').classList.contains('error')",
            timeout=180000,
            polling=1000,
        )
        assert page.url.endswith("#" + job["id"]), page.inner_text("#status")
        assert page.locator("#bouts button").count() == 8
        with page.expect_download() as downloaded:
            page.click("#download")
        result = json.loads(downloaded.value.path().read_bytes())
        assert result["submission"]["id"] == job["id"]
        for i, b in enumerate(result["bouts"]):
            assert b["seat"] == i % 2 and len(b["qpos"]) == b["ticks"] + 1
            assert b["scores"][-1] == b["points"]
        assert result["physics"]["max_effort_ratio"] <= 1.00001
        print("Verified", result["submission"], flush=True)
        page.click("#history")
        page.wait_for_selector("#rows tr")
        page.wait_for_function(
            "document.querySelector('#rows').textContent.includes('Practice')"
        )
        page.click("#ranking")
        page.wait_for_function(
            "!document.querySelector('#rows').textContent.includes('Practice')"
        )
        if page.locator("#rows button").count():
            page.locator("#rows button").first.click()
            page.wait_for_function(
                "document.querySelector('#badge').textContent.includes('Ranked')"
            )
        page.click("#history")
        page.wait_for_function(
            "document.querySelector('#rows').textContent.includes('Practice')"
        )
        page.locator("#rows tr").filter(has_text="starter.mixed").filter(
            has_text="Practice"
        ).first.locator("button").click()
        page.wait_for_function(
            "document.querySelector('#badge').textContent.includes('Practice')"
        )
        page.select_option("#camera", "angle")
        page.select_option("#camera", "side")
        page.select_option("#speed", "2")
        page.select_option("#speed", "1")
        # Show a kick during the replay if this test match includes one.
        example = next(
            (
                (i, t)
                for i, b in enumerate(result["bouts"])
                for t, a in enumerate(b["actions"])
                if a[b["seat"]] == 18 and t + 30 < b["ticks"]
            ),
            (1, 20),
        )
        page.locator("#bouts button").nth(example[0]).click()
        page.locator("#seek").evaluate(
            "(e,t)=>{e.value=t;e.dispatchEvent(new Event('input'))}", example[1] + 28
        )
        page.wait_for_timeout(500)
        assert page.locator("#play").get_attribute("aria-label") == "Play replay"
        assert not errors, errors
        for label, width, height in (("desktop", 1370, 975), ("phone", 390, 880)):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(600)
            assert page.evaluate("document.documentElement.scrollWidth") <= width
            page.screenshot(
                path=str(output / (label + ".jpg")), quality=92, full_page=True
            )
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18774/")
    parser.add_argument(
        "--output", type=Path, default=Path("fighter/output/challenge/browser")
    )
    args = parser.parse_args()
    check(args.url, args.output)
