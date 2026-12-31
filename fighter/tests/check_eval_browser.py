"""Exercise the local evaluator with Chromium, the student and a packed GigaBrain."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(url, output):
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, args=["--no-sandbox", "--enable-unsafe-swiftshader"]
        )
        page = browser.new_page(
            viewport={"width": 1340, "height": 920}, accept_downloads=True
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda msg: (
                print(msg.text[:240], flush=True) if msg.type == "error" else None
            ),
        )

        # Exercise the empty state even if other runs have already been saved.
        def first_visit(route):
            response = route.fetch()
            route.fulfill(response=response, json={**response.json(), "history": []})

        page.route("**/api/info", first_visit, times=1)
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_function(
            "document.querySelector('#loading').hidden", timeout=90000
        )
        page.wait_for_timeout(800)
        page.screenshot(path=str(output / "initial.png"), full_page=True)
        assert page.is_visible("#empty")
        page.fill("#username", "rsl-check")
        page.set_input_files(
            "#file",
            {
                "name": "bad.onnx",
                "mimeType": "application/octet-stream",
                "buffer": b"not an onnx graph",
            },
        )
        page.click("#run")
        page.wait_for_selector("#message.error", timeout=20000)
        print("Rejected invalid upload", page.inner_text("#message"), flush=True)
        for name, skill in [("student", "guard"), ("gigabrain", "right_kick")]:
            sample = (
                Path("fighter/checkpoints/eval/student.onnx")
                if name == "student"
                else Path("fighter/output/eval/public/gigabrain.onnx")
            )
            page.set_input_files("#file", str(sample))
            page.click(f'[data-skill="{skill}"]')
            page.select_option("#direction", "right")
            page.locator("#force").evaluate(
                "(el) => {el.value=120;el.dispatchEvent(new Event('input'))}"
            )
            page.click("#run")
            page.wait_for_function(
                "document.querySelector('#message').textContent.startsWith('Completed') || document.querySelector('#message').classList.contains('error')",
                timeout=90000,
            )
            print(name, page.inner_text("#message"), flush=True)
            assert page.inner_text("#message").startswith("Completed")
            assert name in page.inner_text("#who")
            page.wait_for_function("Number(document.querySelector('#scrub').value)>2")
            page.locator("#scrub").evaluate(
                "(el) => {el.value=102;el.dispatchEvent(new Event('input'))}"
            )
            page.wait_for_timeout(600)
            page.screenshot(path=str(output / (name + ".png")), full_page=True)
            with page.expect_download() as download:
                page.click("#download")
            report = json.loads(download.value.path().read_text())
            trial = report["trials"][0]
            assert (
                trial["skill"] == skill
                and trial["force_n"] == 120
                and trial["direction"] == "right"
            )
            assert report["submission"]["username"] == "rsl-check"
            assert report["controller_calls"] == 2 * (len(trial["qpos"]) - 1)
            assert len(trial["qpos"][0]) == 72
            assert trial["clean"]["upright"]
            print(report["submission"]["id"], trial["pushed"]["passed"], flush=True)
        page.reload(wait_until="domcontentloaded")
        page.wait_for_selector("#report:visible")
        page.wait_for_function(
            "document.querySelector('#loading').hidden", timeout=90000
        )
        assert "gigabrain" in page.inner_text("#who")
        page.click("#reuse")
        assert page.input_value("#username") == "rsl-check"
        assert page.input_value("#force") == "120"
        assert page.input_value("#direction") == "right"
        assert page.locator("#username").evaluate("el=>el.readOnly")
        page.select_option("#repeats", "3")
        page.click("#run")
        page.wait_for_selector("#trial:visible", timeout=120000)
        assert page.locator("#trial option").count() == 3
        page.select_option("#camera", "angle")
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(900)
        page.screenshot(path=str(output / "phone.png"), full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.click("#student")
        page.wait_for_function(
            "document.querySelector('#uploadTitle').textContent === 'student.onnx'"
        )
        page.click('[data-skill="suite"]')
        assert not page.locator("#username").evaluate("el=>el.readOnly")
        page.click("#run")
        page.wait_for_function(
            "document.querySelector('#trial').options.length===10", timeout=120000
        )
        assert page.locator("#trial option").count() == 10
        page.select_option("#trial", "9")
        assert "Right kick" in page.inner_text("#details")
        assert "80 N backward" in page.inner_text("#details")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        print("Full suite and replay selector passed", flush=True)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18770/")
    p.add_argument("--output", type=Path, default=Path("fighter/output/eval-browser"))
    args = p.parse_args()
    check(args.url, args.output)
