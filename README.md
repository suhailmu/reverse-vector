# Reverse Vector

**Try it: [suhailmu.github.io/reverse-vector](https://suhailmu.github.io/reverse-vector/)**

A small AI model turns a phrase into 128 numbers, called a vector or an embedding. This page shows, live, how a search tries to find the phrase again. It receives the numbers and may use the model, but never the phrase. It guesses and checks: it writes texts, has the model turn each one into a vector, and keeps the closest. The model is not run backward.

![The page during one run: six attempts write their guesses by hand until the hidden phrase is found](docs/images/run.gif)

Everything runs in the browser, in C++ compiled to WebAssembly. The page is one file of 7 MB that also opens from disk without the internet (`index.html` in this folder). What you type is not sent anywhere. A link can start a run: `#phrase=rain+again&attempts=10&words=stay&run`. Browsers do not send the part after `#` to the website.

The article that explains it: [What Is an Embedding?](https://www.suhailmughal.com/p/what-is-an-embedding?no_cover=true)

By **Suhail Mughal** · [suhailmughal.com](https://suhailmughal.com/?no_cover=true) · [LinkedIn](https://www.linkedin.com/in/suhail-mughal/)

## Build and Test

```
make models   # downloads the public models, writes models/*.rvm and the reference values (Python with torch and transformers)
make page     # builds web/dist/reverse-vector.html (Emscripten)
make -j6 test # C++ tests, then browser code against terminal code
make test-page # uses the page in Chromium (Python with Playwright)
build/solve models/tiny.rvm tests/phrases.txt 10 change 25 results/change_10.csv
```

## How Often It Works

The test used 100 phrases that were not used for tuning, with 25 generations at most; the limit was lowered from 40 after a first run had started and before any result was seen. With ten attempts, 67 of 100 were found exactly: all 25 with 3 to 5 words, 36 of 45 with 6 to 8 words, and 6 of 30 with 9 to 12 words. When a word could not be changed after it was written, 7 of 100 were found; that setting cannot write words that the model reads in pieces, and 34 of the phrases have one. With one attempt, the search found 54 with this model, and 98 and 63 with two larger models that are slower to search (`paraphrase-MiniLM-L3-v2` and `all-MiniLM-L6-v2`). Details and failed predictions are in `HYPOTHESES.md`.

## Folders

| Folder | What is in it |
|---|---|
| `cpp/` | `encoder` (tokenizer and BERT in C++), `search` (the search), `hand` (handwriting), `wasm_api` (for the browser), `solve` (many phrases in the terminal) |
| `web/index.html` | The page |
| `tests/` | `test_search_rules.cpp` and `phrases.txt` are by Codex, from the rules only |
| `SPEC.md`, `HYPOTHESES.md` | Exact rules. Predictions, written before the test, and results |
| `docs/` | Sources, font credits, pictures |

## Model, Fonts and License

- **Model:** [stsb-bert-tiny](https://huggingface.co/sentence-transformers-testing/stsb-bert-tiny-safetensors), 2 layers, 4.4 million parameters, 128 numbers for each text. Its page states no license. Its `config.json` names [bert-tiny](https://huggingface.co/prajjwal1/bert-tiny) (MIT License) as the model it came from, which was converted from the small [BERT](https://github.com/google-research/bert) versions that Google released in March 2020 (Apache 2.0 License). The page contains this model with its word vectors rounded to 8 bits and its other numbers to 16 bits. It is the work of its authors and is not covered by the license of this repository.
- **Handwriting:** ten single-line fonts, nine of them under the SIL Open Font License, and one Hershey font. The pen paths in `cpp/hands.inc` come from these fonts and stay under their licenses. See `docs/fonts/`.
- **Code:** MIT License, see `LICENSE`.
