"""Numbers for HYPOTHESES.md from results/*.csv. Usage: python3 tools/summary.py results/change_10.csv [more files]"""
import csv, sys

for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    found = [r for r in rows if r["found"] == "1"]
    missed = [r for r in rows if r["found"] == "0"]
    same_words = lambda r: sorted(r["phrase"].replace("'", " ' ").split()) == sorted(r["guess"].replace("'", " ' ").split())
    print(f"\n{path}: found {len(found)} of {len(rows)}")
    print("  found but not the phrase (false finds):", sum(r["exact"] == "0" for r in found), "| the phrase, but not marked as found:", sum(r["exact"] == "1" for r in missed))
    for low, high in ((3, 5), (6, 8), (9, 12)):
        group = [r for r in rows if low <= int(r["words"]) <= high]
        print(f"  {low} to {high} words: {sum(r['found'] == '1' for r in group)} of {len(group)}")
    if missed:
        print(f"  not found: {sum(int(r['tokens_in_guess']) for r in missed) / sum(int(r['different_tokens']) for r in missed):.0%} of their different words are in the closest guess, all words in another order: {sum(same_words(r) for r in missed)}, middle similarity {sorted(float(r['likeness']) for r in missed)[len(missed) // 2]:.4f}")
    if found:
        g, t = sorted(int(r["generation"]) for r in found), sorted(int(r["tests"]) for r in found)
        print(f"  when found: middle generation {g[len(g) // 2]}, middle number of tests {t[len(t) // 2]:,}, most tests {t[-1]:,}")
