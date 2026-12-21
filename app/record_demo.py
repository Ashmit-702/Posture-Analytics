"""Record a screen capture of the Sport Tracker app doing one analysis.

Usage: python app/record_demo.py <sport> <clip> <out_name> [page_path]
  page_path: '/' (default, index.html) or '/v2' (Motion Lab UI)
  e.g. python app/record_demo.py basketball samples/bb_44448.mp4 demo_basketball
Requires the server running: python app/server.py

Takes a screenshot every ~0.5 s while the page is in use, then stitches the frames
into app/demo/<out_name>.mp4 and .gif (Playwright's built-in video recorder needs an
ffmpeg build that is not installed on this machine).
"""
import shutil
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transcode import to_h264

ROOT = Path(__file__).resolve().parent.parent
DEMO = Path(__file__).resolve().parent / "demo"
CHROME = Path.home() / "AppData/Local/ms-playwright/chromium-1243/chrome-win64/chrome.exe"


def snap(page, frames_dir, n):
    page.screenshot(path=str(frames_dir / f"f{n:05d}.png"))
    return n + 1


def main(sport, clip, out_name, page_path="/"):
    clip_path = (ROOT / clip).resolve()
    frames_dir = DEMO / f"{out_name}_frames"
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)
    n = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(CHROME), headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        page.goto("http://127.0.0.1:8765" + page_path)
        page.wait_for_selector(".sport")
        for _ in range(3):
            n = snap(page, frames_dir, n)
            page.wait_for_timeout(400)
        page.click(f'.sport[data-k="{sport}"]')
        n = snap(page, frames_dir, n)
        page.set_input_files("#file", str(clip_path))
        for _ in range(2):
            n = snap(page, frames_dir, n)
            page.wait_for_timeout(400)
        page.click("#analyze")
        t0 = time.time()
        while True:
            status = page.text_content("#status")
            if status in ("done", "failed") or time.time() - t0 > 900:
                break
            n = snap(page, frames_dir, n)
            page.wait_for_timeout(500)
        for _ in range(4):
            page.wait_for_timeout(400)
            n = snap(page, frames_dir, n)
        if page.text_content("#status") == "done":
            # Wait until the annotated video has loaded so its frame shows in the player.
            page.wait_for_function("document.getElementById('video').readyState >= 2", timeout=60_000)
            page.locator("#resultCard").scroll_into_view_if_needed()
            for _ in range(6):
                page.wait_for_timeout(400)
                n = snap(page, frames_dir, n)
        browser.close()
    # ~2 frames per second on screen. Build the mp4 with OpenCV and the gif with Pillow.
    import cv2
    from PIL import Image

    files = sorted(frames_dir.glob("f*.png"))
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    mp4 = DEMO / f"{out_name}.mp4"
    gif = DEMO / f"{out_name}.gif"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 2, (w, h))
    for f in files:
        vw.write(cv2.imread(str(f)))
    vw.release()
    to_h264(mp4)  # browsers cannot play OpenCV's mp4v, so re-encode to H.264
    imgs = [Image.open(f).convert("RGB").resize((960, int(960 * h / w))) for f in files]
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=500, loop=0, optimize=True)
    print(f"frames: {n}  mp4: {mp4}  gif: {gif}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
