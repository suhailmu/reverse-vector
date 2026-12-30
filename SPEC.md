# Rules

A visitor writes or picks a phrase. A small embedding model turns it into a vector. The search receives the vector and the model, never the phrase, and tries to find the text by guessing.

## 1. The model

- **Standard model:** `stsb-bert-tiny` (2 layers, 4.4 million numbers in the model, vectors of 128 numbers). The same code also runs `paraphrase-MiniLM-L3-v2` and `all-MiniLM-L6-v2` (384 numbers).
- **Vector of a text:** mean of the last layer over all tokens, with the start and end token, then divided by its length. Every vector has length 1.
- **Likeness** of two vectors: the cosine similarity, here simply the sum of the products. 1 means the same direction.
- The model ignores capitals. "Text" below means the text as the model reads it: lower case, single spaces.
- The word vectors are stored with 8 bits for each number. The likeness to the PyTorch model has to stay above 0.9995 on the reference texts.

## 2. What the search may use

- The target vector, the model as a black box (text in, vector out), and the word list of the model.
- It does not look inside the model, uses no language model and no training, and never receives the phrase. `Attempt` takes a vector, so the compiler enforces this.
- **Usable tokens:** entries of the word list that are only a-z, only 0-9, or one ASCII punctuation mark, and pieces that continue a word (`##` and then only a-z and 0-9). Entries before number 999 of the list are placeholders and are not used.

## 3. The dictionary

Every usable token is read by the model once, on its own, as this single token. These vectors do not depend on the phrase. A piece keeps its `##` form here.

**Small words:** the first 100 usable words made of a-z in the order of the word list (it begins with the most frequent ones), and the marks `. , ? ! '`.

## 4. One attempt

- 1 to 10 attempts run side by side and do not exchange anything.
- **Generation 1:** attempt number i (from 0) writes the word with the i-th highest likeness to the target. Equal words keep the order of the word list. Pieces cannot be the first word.
- **Later generations.** The attempt has up to three drafts in mind, the best one is written down. For each draft, it lists the changes below, tests each new text once, and keeps the best three of the old drafts and
  all new texts. Ties are won by the older text: an old draft before a new text, and among new texts the one that was tested first. The order of the tests does not depend on the number of tests that are asked for at once.
- **Changes** to a draft of n tokens:
  - **add:** every word of the shortlist at each of the n + 1 places
  - **replace:** every word of the shortlist for that place, at each place
  - **remove:** each token, when n > 1
  - **move:** each token to each other place, and **swap:** each pair of tokens
- **Shortlist: 20 words plus 30 small words.** Reading all 27,000 tokens at every place would take too long, so words are ranked by an estimate first. With v the vector of the draft and w the dictionary vector of a word,
  the estimate for adding is the likeness of (n v + w) to the target, and for replacing token p with dictionary vector u it is the likeness of (n v - u + w). The shortlist has the 20 best tokens of the dictionary,
  and then the 30 best of the 105 small words that are not among those 20 already, or fewer: the 30 are chosen first, then the doubles are left out. Equal estimates keep the order of the word list.
  "Likeness" of a sum means that the sum is first brought to length 1. The estimate only decides what is tested. What is kept is decided by a real test.
- **Legal texts:** a text has at most 24 tokens, and reading it back must give the same tokens. So a piece can never start a text or follow a punctuation mark.
- No text is tested twice in one attempt.
- **Words stay** (setting): only "add" is allowed, and there is one draft in mind, the one that is written. Pieces are left out of the shortlist, because a piece changes the word in front of it. So every word that was
  written once is in all later lines, whole and in the same order. A phrase with a word that the model splits into pieces cannot be found with this setting.
- **End of an attempt:** the text is found, no new text entered the drafts, or the last generation (setting, 1 to 40) is reached. The page and `cpp/solve.cpp` count the generations and stop the other attempts. `Attempt` knows only itself.

## 5. Found

A text is found when each number of its vector differs from the target by less than 0.000001. This is checked for each test, so a match is found even when rounding gives another text the same or a higher similarity. All attempts then stop at the end of that generation, so several attempts can find it together. A phrase of more than 20 tokens is refused by the page. The page compares the text with the phrase only after the end, to show the result.

## 6. Drawing

- **Handwriting:** ten single-line fonts, one for each attempt. Each letter is a set of pen paths, drawn in the order of the pen.
  Size, slant and height of a letter vary a little. The variation depends only on the text, the hand and the seed.
- **Ink** is a guess that was kept. **Pencil** is a text that is being tested. The page can show only a part of the tests as text, but every test is a dot and is counted.
- **Bullseye:** one dot for each test. Its distance from the center is the angle between its vector and the target. Its direction comes from two fixed axes at right angles to the target, chosen by the seed. So the
  distance is exact, and the direction is a flat view of 128 dimensions.
- **Pattern:** one cell for each number of a vector, one color for negative and one for positive.

## 7. Same luck, same result

The search has no hidden randomness. Terminal and browser give the same texts and the same likeness to the last bit, for any number of workers.
