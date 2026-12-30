"""Records the page while a visitor uses it, and writes an animated GIF. Every frame is the real page at that moment.
Usage: python3 tools/record_gif.py <output.gif> <phrase> [attempts] [change|stay] [height] [seconds at most]   (needs ffmpeg, Playwright)"""
import base64, subprocess, sys, tempfile, time
from pathlib import Path
from playwright.sync_api import sync_playwright

out, phrase = sys.argv[1], sys.argv[2]
attempts, rule, height, most = (sys.argv[3:] + ["6", "change", "1100", "40"][len(sys.argv) - 3:])[:4]
PAGE = (Path(__file__).resolve().parent.parent / "web/dist/reverse-vector.html").as_uri()
WIDTH, FPS = 1440, 10

with sync_playwright() as p, tempfile.TemporaryDirectory() as t:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": WIDTH, "height": int(height)})
    pg.goto(PAGE + f"?attempts={attempts}&words={rule}"); ready = lambda: pg.wait_for_function("document.getElementById('status').textContent.startsWith('Ready')")
    ready(); pg.fill("#phrase", ""); frames = []
    cdp = pg.context.new_cdp_session(pg)
    def keep(e): frames.append((e["metadata"]["timestamp"], e["data"])); cdp.send("Page.screencastFrameAck", {"sessionId": e["sessionId"]})
    cdp.on("Page.screencastFrame", keep); cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95, "maxWidth": WIDTH, "maxHeight": int(height)})
    pg.click("#phrase"); pg.keyboard.type(phrase, delay=55); ready(); pg.wait_for_timeout(700); pg.click("#play")
    try: pg.wait_for_function("/^(Found|Not found)/.test(document.getElementById('status').textContent)", timeout=int(most) * 1000)
    except Exception: print("stopped before the end")
    pg.wait_for_timeout(1200); cdp.send("Page.stopScreencast"); end = time.time(); print(pg.inner_text("#status"), "|", pg.inner_text("#counter")); b.close()
    lines = []
    for i, (at, data) in enumerate(frames):
        f = Path(t) / f"{i:05}.jpg"; f.write_bytes(base64.b64decode(data))
        lines += [f"file '{f}'", f"duration {max(.001, (frames[i + 1][0] if i + 1 < len(frames) else at + 4) - at):.4f}"]
    lines.append(lines[-2]); (Path(t) / "list.txt").write_text("\n".join(lines))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{t}/list.txt", "-vf",
        f"fps={FPS},scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", out], check=True)
print(out, f"{Path(out).stat().st_size / 1e6:.1f} MB, {len(frames)} frames recorded, {frames[-1][0] - frames[0][0]:.1f} s")
