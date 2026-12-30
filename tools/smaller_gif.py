"""Makes a smaller copy of an animated GIF: fewer pixels and fewer frames, at the same speed. Substack refuses large GIFs.
Usage: python3 tools/smaller_gif.py <in.gif> <out.gif> <width> <seconds between frames>   (needs Pillow, ffmpeg)"""
import subprocess, sys, tempfile
from PIL import Image

source, out, width, step = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) * 1000
im = Image.open(source); starts, at = [], 0
for i in range(im.n_frames): im.seek(i); starts.append(at); at += im.info["duration"]
size = (width, round(im.size[1] * width / im.size[0]))
def picture(i): im.seek(i); return im.convert("RGB")
last = im.n_frames - 1; end = picture(last)
while last and picture(last - 1).tobytes() == end.tobytes(): last -= 1  # the last picture is one long frame
chosen = sorted({max(k for k in range(last + 1) if starts[k] <= t) for t in (n * step for n in range(int(starts[last] / step) + 1))} | {last})
frames = [picture(i).resize(size, Image.LANCZOS) for i in chosen]
with tempfile.TemporaryDirectory() as t:  # ffmpeg keeps the small areas of color, which Pillow's own palette turns gray
    for n, f in enumerate(frames[:: max(1, len(frames) // 12)] + [frames[-1]]): f.save(f"{t}/{n:03}.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{t}/%03d.png", "-vf", "palettegen=max_colors=128:reserve_transparent=0:stats_mode=full", f"{t}/palette.png"], check=True)
    colors = list(Image.open(f"{t}/palette.png").convert("RGB").get_flattened_data())[:128]
palette = Image.new("P", (1, 1)); palette.putpalette([x for c in colors for x in c] + list(colors[0]) * (256 - len(colors)))
small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
times = [starts[b] - starts[a] for a, b in zip(chosen, chosen[1:])] + [at - starts[last]]
small[0].save(out, save_all=True, append_images=small[1:], duration=times, loop=0, optimize=True)
im = Image.open(out); total = 0
for i in range(im.n_frames): im.seek(i); total += im.info["duration"]
print(out, im.size, im.n_frames, "frames", total / 1000, "s of", at / 1000, "s,", round(im.size[0] * im.size[1] * im.n_frames / 1e6), "million pixels")
