"""Turns ten single-line SVG fonts into pen paths for cpp/hand.cpp. Usage: python3 tools/export_hands.py <folder with EMS and Hershey> cpp/hands.inc
The browser measures the curves, then points that do not change the shape are left out. Units: 1000 for the height of the font."""
import sys, xml.etree.ElementTree as ET
from pathlib import Path
from playwright.sync_api import sync_playwright

HANDS = ["EMS/EMSAllure", "EMS/EMSCasualHand", "EMS/EMSQwandry", "EMS/EMSBird", "Hershey/HersheyScript1", "EMS/EMSInvite", "EMS/EMSElfin", "EMS/EMSDecorousScript", "EMS/EMSFelix", "EMS/EMSPepita"]
MEASURE = """d=>{const out=[];for(const part of d.split(/(?=M)/)){if(!part.trim())continue;const p=document.createElementNS('http://www.w3.org/2000/svg','path');p.setAttribute('d',part);
 const n=p.getTotalLength(),k=Math.max(1,Math.ceil(n/14)),a=[];for(let i=0;i<=k;i++){const q=p.getPointAtLength(n*i/k);a.push([q.x,q.y])}out.push(a)}return out}"""

def simple(p, tolerance=3.0):
    if len(p) < 3: return p
    (ax, ay), (bx, by) = p[0], p[-1]
    dx, dy = bx - ax, by - ay
    length = (dx * dx + dy * dy) ** .5
    far = [abs(dy * (x - ax) - dx * (y - ay)) / length if length > 1e-6 else ((x - ax) ** 2 + (y - ay) ** 2) ** .5 for x, y in p]
    i = max(range(len(p)), key=far.__getitem__)
    return [p[0], p[-1]] if far[i] <= tolerance else simple(p[:i + 1], tolerance)[:-1] + simple(p[i:], tolerance)

numbers, starts, names = [], [], []
with sync_playwright() as pw:
    page = pw.chromium.launch().new_page()
    for hand in HANDS:
        glyphs, wide, em = {}, 0, 1000
        for e in ET.parse(Path(sys.argv[1], hand + ".svg")).getroot().iter():
            tag = e.tag.split("}")[-1]
            if tag == "font": wide = float(e.get("horiz-adv-x"))
            if tag == "font-face": em = float(e.get("units-per-em"))
            if tag == "glyph" and len(e.get("unicode") or "") == 1: glyphs[e.get("unicode")] = (float(e.get("horiz-adv-x") or wide), e.get("d") or "")
        missing = [chr(c) for c in range(33, 127) if chr(c) not in glyphs]
        names.append(hand.split("/")[1]); starts.append(len(numbers)); s = 1000 / em
        top = max(y for part in page.evaluate(MEASURE, glyphs["x"][1]) for _, y in part) * s
        numbers += [round(top)]
        for c in range(32, 127):
            advance, d = glyphs.get(chr(c), (wide, ""))
            parts = [simple(p) for p in page.evaluate(MEASURE, d)] if d.strip() else []
            numbers += [round(advance * s), len(parts)]
            for p in parts: numbers += [len(p)] + [round(v * s) for x, y in p for v in (x, -y)]
        print(names[-1], "missing:", "".join(missing) or "none", "| height of x:", round(top))
lines = [",".join(map(str, numbers[i:i + 60])) for i in range(0, len(numbers), 60)]
Path(sys.argv[2]).write_text("// Written by tools/export_hands.py. Pen paths of ten single-line fonts, credits in docs/fonts/CREDITS.md. Down is positive.\n"
    f"static const char* const hand_names[] = {{{', '.join(chr(34) + n + chr(34) for n in names)}}};\nstatic const int hand_starts[] = {{{', '.join(map(str, starts))}}};\n"
    "// For each hand: height of the letter x. For each sign from 32 to 126: width, number of paths, then for each path the number of points and x, y.\nstatic const short hand_numbers[] = {\n" + ",\n".join(lines) + "};\n")
print(len(numbers), "numbers")
