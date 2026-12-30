# Uses the page like a visitor, at a wide and a narrow window and with reduced motion, side by side.
# Usage: python3 tests/page.py <folder for pictures>   (after: make page build/solve)
import csv, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "web/dist/reverse-vector.html").as_uri()
# Records every message to a worker, so that the test can see what the search receives.
SPY = """window.sent=[];window.made=new Set();const post=Worker.prototype.postMessage;Worker.prototype.postMessage=function(m,...a){made.add(this);if(m.do==="load"&&window.name==="broken")m={...m,model:new ArrayBuffer(8)};sent.push({...m,model:undefined,vectors:undefined,target:m.target&&[...m.target]});return post.call(this,m,...a)}"""
BLANK = "id=>{const c=document.getElementById(id),d=c.getContext('2d').getImageData(0,0,c.width,c.height).data,s=new Set();for(let i=0;i<d.length;i+=4)s.add(d[i]+','+d[i+1]+','+d[i+2]);return s.size}"

def in_terminal(phrase, attempts, rule, generations=25):
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "p.txt").write_text(phrase + "\n")
        subprocess.run([ROOT / "build/solve", ROOT / "models/tiny.rvm", f"{t}/p.txt", str(attempts), rule, str(generations), f"{t}/o.csv"], check=True, stderr=subprocess.DEVNULL)
        return next(csv.DictReader(open(f"{t}/o.csv")))

def visit(job):
    name, w, h, motion, steps = job; said = []
    check = lambda ok, what: said.append(("ok   " if ok else "FAIL ") + name + ": " + what)
    with sync_playwright() as p:
        b = p.chromium.launch(); cx = b.new_context(viewport={"width": w, "height": h}, reduced_motion=motion); pg = cx.new_page(); errors, asked = [], []
        pg.on("pageerror", lambda e: errors.append(str(e))); pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
        pg.on("request", lambda r: r.url.startswith(("file:", "blob:", "data:")) or asked.append(r.url)); pg.add_init_script(SPY)
        try: steps(pg, name, check, errors)
        except Exception as e:
            line = e.__traceback__
            while line.tb_next and "page.py" in line.tb_next.tb_frame.f_code.co_filename: line = line.tb_next
            check(False, f"stopped at line {line.tb_lineno}: {str(e).splitlines()[0]} | {pg.inner_text('#status')!r}, {pg.inner_text('#problem')!r}")
        check(not errors, f"no errors {errors}"); check(not asked, f"nothing is requested from the internet {asked}")
        b.close()
    return said

def found_in(path, low=1, high=99):
    rows = [r for r in csv.DictReader(open(ROOT / "results" / path)) if low <= int(r["words"]) <= high]
    return sum(r["found"] == "1" for r in rows), len(rows)

def steps(pg, name, check, errors):
    text = lambda s: pg.inner_text(s)
    put = lambda i, v: pg.evaluate("([i,v])=>{const e=document.getElementById(i);e.value=v;e.dispatchEvent(new Event('input'));e.dispatchEvent(new Event('change'))}", [i, v])
    ready = lambda: pg.wait_for_function("document.getElementById('status').textContent.startsWith('Ready')", timeout=30000)
    done = lambda t=60000: pg.wait_for_function("/^(Found|Not found)/.test(document.getElementById('status').textContent)", timeout=t)
    rows = lambda: pg.evaluate("[...document.querySelectorAll('#history tr')].map(r=>[...r.cells].map(c=>c.textContent))")
    pg.goto(PAGE); ready()
    check(pg.input_value("#phrase") == "ineluctable modality of the visible", f"the page starts with the line by Joyce: {pg.input_value('#phrase')!r}")
    check(pg.locator(".sheet").count() == 6 and pg.is_enabled("#play") and not pg.is_enabled("#again"), "ready, six empty sheets")
    check(pg.evaluate("document.documentElement.scrollWidth<=innerWidth"), "nothing is wider than the window")

    about = pg.inner_text("#about") if pg.locator("#about").count() else ""
    links = pg.evaluate("[...document.querySelectorAll('a[href^=http]')].map(a=>a.href)")
    check(all(any(part in l for l in links) for part in ("huggingface.co/sentence-transformers-testing/stsb-bert-tiny", "github.com/suhailmu/reverse-vector", "suhailmughal.com/p/what-is-an-embedding")), f"links to the model, the code and the article {links}")
    all_, short, middle, long_, stay = found_in("change_10.csv"), found_in("change_10.csv", 3, 5), found_in("change_10.csv", 6, 8), found_in("change_10.csv", 9, 12), found_in("stay_10.csv")
    said = (f"{all_[1]} phrases", f"{all_[0]} were found exactly", f"all {short[1]} with 3 to 5 words", f"{middle[0]} of {middle[1]} with 6 to 8 words", f"{long_[0]} of {long_[1]} with 9 to 12 words", f"{stay[0]} of {stay[1]}")
    check(short[0] == short[1] and all(x in about for x in said), f"the results on the page are those of the files: {said}")
    note = pg.locator("section:has(#bullseye) .note").inner_text()
    check(all(c in note for c in ("Green:", "Blue:", "Gray:")), f"the circle explains the three colors of its dots: {note[:70]!r}")
    by = pg.inner_text("#by") if pg.locator("#by").count() else ""
    check("Suhail Mughal" in by and all(any(x in l for l in links) for x in ("https://www.linkedin.com/in/suhail-mughal/", "https://suhailmughal.com")), f"the author, with website and LinkedIn: {by!r}")
    check("stsb-bert-tiny" in about and "30,522" in about and "27,480" in about, "the model is named and described")

    for bad, part in (("", "Write a phrase"), ("café 東京", "English letters"), ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty more", "limit is 20")):
        pg.fill("#phrase", bad); check(part in text("#problem") and not pg.is_enabled("#play"), f"message for {bad[:12]!r}: {text('#problem')!r}")
    pg.fill("#phrase", "Café — “Rain”"); check(text("#problem") == "" and pg.is_enabled("#play"), "accents, long dashes and curved quotes are read")
    offered = pg.evaluate("[...document.querySelectorAll('#examples option')].filter(o=>o.value).map(o=>[o.value,o.textContent])")
    for start, author in (("riverrun, past Eve", "James Joyce"), ("ineluctable modality", "James Joyce"), ("describe the tongue of the woodpecker", "Leonardo da Vinci"), ("hell is other people", "Jean-Paul Sartre"), ("four score and seven", "Abraham Lincoln")):
        check(any(v.startswith(start) and author in t for v, t in offered), f"offered with its author: {start!r} {author}")
    check(not any("husband" in t for _, t in offered) and 10 <= len(offered) <= 14, f"the list of phrases: {len(offered)}")
    check(all("no_cover=true" in l for l in links if "suhailmughal.com" in l), "links to the articles skip the subscribe screen")
    pg.select_option("#examples", "the patient has high blood pressure"); check(pg.input_value("#phrase") == "the patient has high blood pressure", "a phrase can be picked")

    pg.fill("#phrase", "My password is orange tiger"); pg.select_option("#speed", "fast"); ready()
    pg.click("#step"); pg.wait_for_function("document.getElementById('whenText').textContent.startsWith('1 ')&&!document.getElementById('step').disabled")
    check(len(rows()) == 1 and rows()[0][1] == "orange", f"one generation, one word: {rows()}")
    pg.click("#play"); pg.wait_for_function("+document.getElementById('whenText').textContent.split(' ')[0]>=2"); pg.click("#play")
    pg.wait_for_function("document.getElementById('hold').textContent==='Continue'&&!document.getElementById('step').disabled"); check(pg.get_attribute("#phrase", "readonly") is not None and not pg.is_enabled("#count") and pg.is_enabled("#speed"), "settings are locked during a run, the speed is not"); held = text("#whenText"); pg.wait_for_timeout(500)
    check(text("#whenText") == held, "Pause holds the search"); pg.click("#play"); done()
    line, real = next(r for r in rows() if "no closer" not in r[1]), in_terminal("my password is orange tiger", 6, "change")
    check(line[1] == "my password is orange tiger" and line[2] == "1.0000" and "Found by attempt" in text("#status"), f"found: {text('#status')}")
    check(text("#status").startswith(f"Found by attempt") and f" {real['attempt']}" in text("#status") and f"in generation {real['generation']}" in text("#status") and text("#counter").split()[0].replace(",", "") == real["tests"], f"same attempt, generation and number of tests as in the terminal ({text('#counter')}, {real['tests']})")
    check(not pg.is_visible("#play") and not pg.is_visible("#hold") and pg.is_enabled("#again"), "after the end only Start over is left")
    check("Found" in pg.locator(".sheet").nth(int(real["attempt"]) - 1).inner_text(), "the sheet says so")
    pg.wait_for_timeout(700); check(pg.evaluate(BLANK, "patternGap") < pg.evaluate(BLANK, "patternTarget") / 3, "the difference between the vectors is blank")
    pg.screenshot(path=f"{sys.argv[1]}/{name}_found.png", full_page=True)
    messages = pg.evaluate("JSON.stringify(sent)"); check("begin" in messages and "tiger" not in messages and "password" not in messages, "the workers never receive the phrase")
    put("when", 1); check(len(rows()) == 1 and text("#whenText").startswith("1 "), "the slider goes back in time"); put("when", int(real["generation"]))

    pg.locator(".sheet").nth(2).focus(); pg.keyboard.press("Enter"); check(text("#oneTitle") == "Attempt 3" and not pg.is_checked("#follow"), "the keyboard selects a sheet")
    pg.click("text=Show the numbers in both vectors"); check(pg.locator("#values tr").count() == 128, "all 128 numbers can be read")
    pg.click("#again"); ready(); check(len(rows()) == 0 and text("#whenText") == "0", "Start over empties the sheets")

    put("count", 10); check(pg.locator(".sheet").count() == 10, "ten attempts"); pg.check("[name=words][value=stay]"); pg.fill("#phrase", "we will announce the merger on friday"); put("last", 7); ready()
    pg.focus("#phrase"); pg.keyboard.press("Enter"); done()
    real = in_terminal("we will announce the merger on friday", 10, "stay", 7); lines = [r[1].split() for r in reversed(rows()) if "no closer" not in r[1]]
    inside = lambda a, b: all(any(x == y for y in it) for it in [iter(b)] for x in a)
    check(all(inside(a, b) and len(b) == len(a) + 1 for a, b in zip(lines, lines[1:])) and len(lines) > 3, f"words stay: {[' '.join(l) for l in lines]}")
    check(text("#counter").split()[0].replace(",", "") == real["tests"] and " ".join(lines[-1]) == real["guess"], "same result as in the terminal")
    check("Not found" in text("#status") if real["found"] == "0" else "Found" in text("#status"), text("#status"))
    check(pg.evaluate("document.documentElement.scrollWidth<=innerWidth"), "nothing is wider than the window at the end")
    pg.screenshot(path=f"{sys.argv[1]}/{name}_stay.png", full_page=True)

# What happens at the edges: a limit that is lowered during a pause, another attempt selected at the end, a worker that fails.
def edges(pg, name, check, errors):
    text = lambda s: pg.inner_text(s)
    put = lambda i, v: pg.evaluate("([i,v])=>{const e=document.getElementById(i);e.value=v;e.dispatchEvent(new Event('input'));e.dispatchEvent(new Event('change'))}", [i, v])
    status = lambda pattern, t=25000: pg.wait_for_function("p=>new RegExp(p).test(document.getElementById('status').textContent)", arg=pattern, timeout=t)
    rows = lambda: pg.evaluate("[...document.querySelectorAll('#history tr')].map(r=>[...r.cells].map(c=>c.textContent))")
    still = lambda g: pg.wait_for_function("g=>document.getElementById('whenText').textContent.startsWith(g+' ')&&!document.getElementById('step').disabled", arg=g)
    pg.goto(PAGE); status("^Ready", 30000)
    pg.select_option("#speed", "fast"); put("count", 3); pg.fill("#phrase", "we will announce the merger on friday"); status("^Ready")
    for g in range(1, 5): pg.click("#step"); still(g)
    put("last", 3); status("^Not found"); check(not pg.is_visible("#hold") and text("#whenText").startswith("4 "), f"a limit below the generations that ran ends the run: {text('#status')}")
    put("last", 6); pg.wait_for_function("!document.getElementById('hold').hidden"); check(pg.is_enabled("#hold"), "a higher limit lets it go on")

    # Follow is off and another attempt is selected: the final sentence still has to name the closest guess.
    pg.uncheck("#follow"); best = lambda: pg.evaluate("[...document.querySelectorAll('.sheet')].map((b,i)=>{b.click();const r=[...document.querySelectorAll('#history tr')].find(r=>!r.cells[1].textContent.startsWith('no closer'));return [+r.cells[2].textContent,r.cells[1].textContent]})")
    pg.click("#hold"); status("^(Not found|Found)"); guesses = best(); low = min(range(3), key=lambda i: guesses[i][0])
    check(len({g[0] for g in guesses}) > 1, f"the attempts end differently: {guesses}")
    pg.locator(".sheet").nth(low).click(); put("last", 7); pg.wait_for_function("!document.getElementById('hold').hidden"); pg.click("#hold"); status("^(Not found|Found)"); guesses = best()
    check(any(f'"{t}"' in text("#status") for n, t in guesses if n == max(guesses)[0]), f"the closest guess is named: {text('#status')}, {guesses}")

    pg.click("#again"); status("^Ready"); pg.check("[name=words][value=stay]"); pg.check("#follow"); pg.fill("#phrase", "the train leaves at seven"); put("last", 25); status("^Ready")
    pg.click("#play"); status("^(Not found|Found)"); check([int(r[0]) for r in rows()] == list(range(len(rows()), 0, -1)) and "no closer" in rows()[0][1], f"every generation is in the table: {rows()[:2]}")

    pg.click("#again"); status("^Ready"); pg.check("[name=words][value=change]"); pg.fill("#phrase", "rain"); status("^Ready"); pg.click("#play"); status("^Found")
    check("difference is below 0.000001" in text("#status") and "is the hidden phrase" in text("#status"), f"the end says what was compared: {text('#status')}")

    pg.click("#again"); status("^Ready"); pg.fill("#phrase", "we will announce the merger on friday"); status("^Ready"); pg.click("#play"); pg.wait_for_function("+document.getElementById('whenText').textContent.split(' ')[0]>=2")
    pg.evaluate("[...made][0].dispatchEvent(new ErrorEvent('error',{message:'out of memory'}))"); pg.wait_for_timeout(300)
    check("out of memory" in text("#problem") and "Reload" in text("#problem") and not pg.is_enabled("#hold") and not pg.is_enabled("#again"), f"a worker that fails stops the run with a message: {text('#problem')!r}")
    held = text("#counter"); pg.wait_for_timeout(600); check(text("#counter") == held and "stopped" in text("#status"), f"nothing runs on after the failure: {text('#status')}")

    check(not errors, f"no errors before the forced failure {errors}"); pg.evaluate("window.name='broken'"); pg.reload()
    try: pg.wait_for_function("document.getElementById('problem').textContent.startsWith('The page could not start')", timeout=8000); ok = True
    except Exception: ok = False
    seen = -1
    while seen != len(errors): seen = len(errors); pg.wait_for_timeout(1000)  # the workers fail one after another
    check(errors and all("Abort" in e for e in errors), "the forced failure leaves its own error only"); errors.clear()
    check(ok, f"a worker that cannot start is reported: {text('#status')!r} {text('#problem')!r}")

def links(pg, name, check, errors):
    # What stands after # stays in the browser. What stands after ? is sent to the website as a part of the address.
    for sign in "#?":
        pg.goto("about:blank"); pg.goto(PAGE + sign + "phrase=rain+again&attempts=2&words=stay&speed=fast&run")
        pg.wait_for_function("/^(Found|Not found)/.test(document.getElementById('status').textContent)||document.getElementById('problem').textContent", timeout=30000)
        seen = [pg.input_value("#phrase"), pg.input_value("#count"), pg.is_checked("[name=words][value=stay]"), pg.input_value("#speed")]
        check(seen == ["rain again", "2", True, "fast"], f"a link with {sign} fills in the settings and starts: {seen}, {pg.inner_text('#status')}")
    pg.goto("about:blank"); pg.goto(PAGE + "#about"); pg.wait_for_function("document.getElementById('status').textContent.startsWith('Ready')", timeout=30000)
    check(pg.input_value("#phrase") and not pg.inner_text("#problem"), "a link to the explanation still opens the normal page")
    said = " ".join(pg.inner_text("#about").split()); tiny, l3, l6 = (found_in(f"{f}change_1.csv")[0] for f in ("", "l3_", "l6_"))
    check(f"found {tiny} of 100 with this model, and {l3} and {l6} with two larger ones" in said, f"the results of the three models are those in the files: {tiny}, {l3}, {l6}"); check("What you type is not sent anywhere" in said, "the page says what is not sent")

with ThreadPoolExecutor(5) as pool:
    lines = [l for r in pool.map(visit, [("wide", 1440, 900, None, steps), ("phone", 390, 844, None, steps), ("calm", 1100, 800, "reduce", steps), ("edges", 1280, 900, None, edges), ("links", 1280, 900, None, links)]) for l in r]
print("\n".join(lines)); print(f"page: {len(lines)} checks, {sum(l.startswith('FAIL') for l in lines)} failed"); sys.exit(any(l.startswith("FAIL") for l in lines))
