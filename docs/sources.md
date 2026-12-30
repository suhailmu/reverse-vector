# Sources

Read on 29 December 2026 (abstracts and model pages only, not the full papers). The quotes are exact.

| Source | What it says |
|---|---|
| Morris, Kuleshov, Shmatikov, Rush, "Text Embeddings Reveal (Almost) As Much As Text", 2023, https://arxiv.org/abs/2310.06816 | "a multi-step method that iteratively corrects and re-embeds text is able to recover 92% of 32-token text inputs exactly." The method trains a model to decode embeddings. |
| Seputis, Li, Langerak, Mihailov, "Rethinking the Privacy of Text Embeddings: A Reproducibility Study ...", 2025, https://arxiv.org/abs/2507.07700 | "we identify key limitations, including its sensitivity to input sequence length." and "Gaussian noise and quantization techniques can mitigate the privacy risks posed by Vec2Text" |
| Kim, Kang, Lee, Baek, Kang, "Zero2Text: Zero-Training Cross-Domain Inversion Attacks on Textual Embeddings", 2026, https://arxiv.org/abs/2602.01757 | "a novel training-free framework based on recursive online alignment." It uses a large language model as a guide. |
| Model page, https://huggingface.co/sentence-transformers-testing/stsb-bert-tiny-safetensors | "It maps sentences & paragraphs to a 128 dimensional dense vector space". 4.39 million parameters. Training: 360 batches of 16 for each of 10 epochs, with `CosineSimilarityLoss`, which takes pairs of texts with a similarity score. The data are not named. **No license is stated.** (Training part read on 30 December 2026.) |
| Base model, https://huggingface.co/prajjwal1/bert-tiny | License: MIT. |

**What is not new:** recovering text from embeddings, and doing it by guessing, embedding and correcting. **What was not found** in two web searches: a version that runs live in a browser, with no training and no language model.
Jina has an online demo with a trained model (https://embedding-inversion-demo.jina.ai, seen only in the search results). Two searches are not enough for a claim of being first.
