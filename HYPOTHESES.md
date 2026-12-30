# Predictions and results

Written on 29 December 2026, before the search existed in C++. A throwaway probe in Python on 16 sentences came first: with 10 attempts, 15 of 16 were found when words could be changed, and 2 of 16 when words stay.
The probe had no word pieces, so "refund" could not be found. These 16 sentences are used up: they shaped the rules.

**Test set for the predictions:** 100 phrases of 3 to 12 words, written by Codex without knowing how the search does on any of them (`tests/phrases.txt`). Tiny model, 10 attempts, 25 generations at most, unless stated.
The limit was 40 at first. It was changed to 25, the standard of the page, because the first run took too long. That run was stopped before it wrote any result.

| | Prediction | Counts against it |
|---|---|---|
| H1 | Words can be changed: at least 70 of 100 phrases are found exactly | fewer than 70 |
| H2 | Words stay: fewer than 25 of 100 are found | 25 or more |
| H3 | Ten attempts find at least 1.5 times as many phrases as attempt 1 alone | less than 1.5 times |
| H4 | Longer phrases are found less often: 9 to 12 words at least 15 points below 3 to 5 words | a smaller gap |
| H5 | "Found" is never wrong: the found text is always the phrase, as the model reads it | one false find |
| H6 | When a phrase is not found, at least 60% of its different words are still in the closest guess | less than 60% |

## Tuning, before the held-out test

On 40 development phrases (`tests/dev_phrases.txt`, `tests/dev_phrases_2.txt`), 3 attempts, 24 generations at most, words can be changed:

| Shortlist + small words, drafts | Found | Tests |
|---|---|---|
| 20 + 30, 3 drafts (chosen) | 38 of 40 | 1.65 million |
| The same, and runs of 2 to 4 words can be moved together | 38 of 40 | 1.66 million |
| 10 + 20, 3 drafts | 36 of 40 | 1.09 million |
| 20 + 30, 6 drafts | 38 of 40 | 2.92 million |

On 24 of them with 14 generations at most, the first version (40 + all 105 small words) found 22 with 2.46 million tests, and 20 + 30 found the same 22 with 0.89 million.

## Results

Run on 29 December 2026, 25 generations at most. Three predictions held and three failed. The files are in `results/`, and `python3 tools/summary.py results/*.csv` prints the numbers.

| | Result | Held? |
|---|---|---|
| H1 | 67 of 100 phrases found, 70 were predicted | **No** |
| H2 | Words stay: 7 of 100 found | Yes |
| H3 | Ten attempts found 67, one attempt alone found 54: 1.24 times as many, 1.5 were predicted | **No** |
| H4 | 3 to 5 words: 25 of 25. 6 to 8 words: 36 of 45. 9 to 12 words: 6 of 30 | Yes |
| H5 | No false find in any of the three runs (128 finds) | Yes |
| H6 | In the 33 phrases that were not found, 38% of the different words are in the closest guess, 60% were predicted | **No** |

| Run | Found | 3 to 5 words | 6 to 8 words | 9 to 12 words | Tests when found (middle value) | Time on 14 cores |
|---|---|---|---|---|---|---|
| Words may change, 10 attempts | 67 | 25 of 25 | 36 of 45 | 6 of 30 | 97,554 | 949 s |
| Words may change, 1 attempt | 54 | 25 of 25 | 27 of 45 | 2 of 30 | 8,579 | 83 s |
| Words stay, 10 attempts | 7 | 6 of 25 | 1 of 45 | 0 of 30 | 4,486 | 125 s |

What to keep in mind:

- **The limit was lowered from 40 to 25 generations after a first run had started, because that run was too slow.** No result had been written or seen. A higher limit gives the search more chances, so it is not known whether H1 would have held with 40. It was not run again with 40.
- Between the two starts, two faults in the search were repaired, both found by Codex's tests and not by the held-out phrases: the order of equal words, and word pieces in a very small dictionary.
- A miss is not a near miss. The closest guesses of the phrases that were not found have a middle similarity of 0.98 and still share few words with the phrase. With this model, a high similarity does not mean the same words.
- When words stay, 17 of the 93 misses have all the right words in the wrong order.
- The 40 development phrases were easier (38 of 40 with 3 attempts), so numbers from them must not be quoted as the result.
- One model, 100 English phrases by one writer (Codex), 128 numbers at full precision. Rounded or noisy vectors were not tested.
