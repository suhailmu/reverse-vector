# The terminal tool: its file can be read back, and it refuses settings outside the rules.
import csv, json, re, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
failed = 0
def check(ok, what):
    global failed
    if not ok: failed += 1; print("failed:", what)

with tempfile.TemporaryDirectory() as t:
    phrases, out = Path(t, "p.txt"), Path(t, "o.csv")
    phrases.write_text('say "hello, world" now\nrain\n')
    solve = lambda *a: subprocess.run([ROOT / "build/solve", ROOT / "models/tiny.rvm", phrases, *map(str, a), out], capture_output=True, text=True)
    good = solve(1, "change", 1)
    rows = list(csv.reader(open(out)))
    check(good.returncode == 0 and {len(r) for r in rows} == {12}, f"twelve columns in each row: {[len(r) for r in rows]}")
    check(rows[1][10] == 'say "hello, world" now' and rows[2][:2] == ["1", "1"], f"the phrase comes back as it was: {rows[1][10]!r}")
    for bad in ((0, "change", 1), (11, "change", 1), (1, "change", 0), (1, "change", 41), (1, "chance", 1)):
        r = solve(*bad); check(r.returncode == 1 and r.stderr, f"{bad} is refused with a message, exit code {r.returncode}")
# Every phrase that the page offers is found with the settings the page starts with.
page = (ROOT / "web/index.html").read_text()
start = {k: re.search(rf'id="{k}" type="range"[^>]*value="(\d+)"', page)[1] for k in ("count", "last")}
offered = [p[0] for p in json.loads(re.search(r"const EXAMPLES=(\[.*?\]);", page, re.S)[1])]
with tempfile.TemporaryDirectory() as t:
    phrases, out = Path(t, "p.txt"), Path(t, "o.csv"); phrases.write_text("\n".join(offered) + "\n")
    subprocess.run([ROOT / "build/solve", ROOT / "models/tiny.rvm", phrases, start["count"], "change", start["last"], out], capture_output=True, check=True)
    rows = list(csv.DictReader(open(out))); lost = [r["phrase"] for r in rows if r["exact"] != "1"]
    check(len(rows) == len(offered) and not lost, f"offered phrases that are not found: {lost}")
print(f"test_solve: 8 checks, {failed} failed"); sys.exit(failed > 0)
