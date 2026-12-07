"""Manual browser integration check. Requires Playwright and its Chromium install.

Run the demo with --livestream-guard --episode-seconds 90 for this software-rendered check.
The fake pad is always recorded as scripted_test, never as human training data.
"""

import argparse
import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright


async def check(url, report, executable=None):
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            executable_path=executable,
            args=["--no-sandbox", "--enable-unsafe-swiftshader"],
        )
        page = await browser.new_page(viewport={"width": 1100, "height": 760})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.add_init_script(
            """window.testPad={id:'Scripted browser fixture',mapping:'standard',connected:true,index:0,axes:[0,0,0,0],buttons:Array.from({length:17},()=>({pressed:false,value:0,touched:false}))};Object.defineProperty(navigator,'getGamepads',{value:()=>[window.testPad]});"""
        )

        async def label(route):
            msg = json.loads(route.request.post_data)
            if msg.get("source") in ("human_gamepad", "human_keyboard"):
                msg["source"] = "scripted_test"
            await route.continue_(post_data=json.dumps(msg))

        async def show_pad_source(route):
            response = await route.fetch()
            state = await response.json()
            if state.get("recording_source") == "scripted_test":
                state["recording_source"] = "human_gamepad"
            await route.fulfill(response=response, json=state)

        await page.route("**/command", label)
        await page.route("**/state", show_pad_source)
        await page.goto(url)
        await page.wait_for_function(
            "window.fighterDemo?.state?.qpos?.length===72", timeout=120000
        )
        await page.bring_to_front()
        set_pose_ms = await page.evaluate(
            """() => {const t=performance.now();for(let i=0;i<5;i++)fighterDemo.engine.setPose(fighterDemo.state.qpos);return (performance.now()-t)/5;}"""
        )
        print("Mean setPose ms:", set_pose_ms, flush=True)
        await page.click("#record-start")
        await page.wait_for_function(
            "window.fighterDemo?.state?.recording", timeout=10000
        )
        for button, skill in [
            (5, "guard_livestream"),
            (0, "left_punch"),
            (1, "right_punch"),
            (2, "right_kick"),
        ]:
            await page.wait_for_function(
                "fighterDemo.state.ready[0] && !!fighterDemo.state.recording",
                timeout=12000,
            )
            await page.evaluate(
                "(i)=>{testPad.buttons[i]={pressed:true,value:1,touched:true}}", button
            )
            await page.wait_for_function(
                "(s)=>fighterDemo.state.active[0]===s", arg=skill, timeout=10000
            )
            await page.evaluate(
                "(i)=>{testPad.buttons[i]={pressed:false,value:0,touched:false}}",
                button,
            )
            await page.wait_for_timeout(600)
        await page.wait_for_function("fighterDemo.state.ready[0]", timeout=12000)
        await page.screenshot(path=str(report.with_suffix(".png")), full_page=True)
        await page.evaluate(
            "testPad=null;window.dispatchEvent(new Event('gamepaddisconnected'))"
        )
        await page.wait_for_function("!fighterDemo.state.recording", timeout=5000)
        state = await page.evaluate("fighterDemo.state")
        await page.set_viewport_size({"width": 390, "height": 844})
        await page.wait_for_timeout(200)
        overflow = await page.evaluate(
            "document.documentElement.scrollWidth>innerWidth"
        )
        result = {
            "errors": errors,
            "mobile_overflow": overflow,
            "mean_set_pose_ms": set_pose_ms,
            "state": {
                k: state[k]
                for k in [
                    "backend",
                    "time",
                    "score",
                    "error",
                    "last_recording",
                    "last_recording_reason",
                    "recording",
                    "paused",
                ]
            },
        }
        report.write_text(json.dumps(result, indent=2) + "\n")
        await browser.close()
        assert not errors and not overflow, result
        assert state["last_recording_reason"] == "input_disconnected", result
        assert state["time"] > 10 and state["paused"], result
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18769/")
    p.add_argument("--report", type=Path, default=Path("/tmp/capture-browser.json"))
    p.add_argument("--executable")
    a = p.parse_args()
    print(json.dumps(asyncio.run(check(a.url, a.report, a.executable)), indent=2))
