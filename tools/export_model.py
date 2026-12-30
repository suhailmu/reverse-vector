"""Writes a small BERT embedding model as one binary file for cpp/encoder.cpp, and reference values from PyTorch for the tests.

Usage: python3 tools/export_model.py tiny|l3|l6
Output: models/<name>.rvm and tests/golden/<name>.txt
"""
import struct, sys
from pathlib import Path
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

REPO = {"tiny": "sentence-transformers-testing/stsb-bert-tiny-safetensors", "l3": "sentence-transformers/paraphrase-MiniLM-L3-v2", "l6": "sentence-transformers/all-MiniLM-L6-v2"}
POSITIONS = 64
TEXTS = ["the cat sat on the mat", "Meet me at the station at noon.", "can you send me the report before lunch?", "he was born in London in 1984", "rain", "a", "don't trust the man in the blue hat!",
         "electroencephalography costs $1,250.50", "she whispered: “go home” — and left…", "  two   spaces\tand a tab ", "zzqxj vkkw", "I think the new manager is stealing from the company, and nobody wants to say it."]

def main(name):
    root = Path(__file__).resolve().parent.parent
    path = snapshot_download(REPO[name], allow_patterns=["*.json", "vocab.txt", "model.safetensors", "1_Pooling/*"])
    tok, model = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).eval()
    c, w = model.config, {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    vocab = Path(path, "vocab.txt").read_text(encoding="utf-8").split("\n")[:c.vocab_size]
    assert len(vocab) == c.vocab_size and c.hidden_act == "gelu" and all("\n" not in v for v in vocab)
    out = bytearray(b"RVM1" + struct.pack("<6i", c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.intermediate_size, c.vocab_size, POSITIONS))
    pad = lambda: out.extend(b"\0" * (-len(out) % 4))
    words = "\n".join(vocab).encode()
    out += struct.pack("<i", len(words)) + words; pad()
    # Word vectors: 8 bits for each number and one scale for each word.
    e = w["embeddings.word_embeddings.weight"]; scale = np.maximum(np.abs(e).max(1), 1e-12) / 127
    out += scale.astype("<f4").tobytes() + np.rint(e / scale[:, None]).astype(np.int8).tobytes(); pad()
    half = lambda a: out.extend(np.ascontiguousarray(a).astype("<f2").tobytes())
    # The segment is always 0, so its vector is added to the positions here.
    half(w["embeddings.position_embeddings.weight"][:POSITIONS] + w["embeddings.token_type_embeddings.weight"][0])
    half(w["embeddings.LayerNorm.weight"]); half(w["embeddings.LayerNorm.bias"])
    for i in range(c.num_hidden_layers):
        p = f"encoder.layer.{i}."
        for part in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "attention.output.LayerNorm", "intermediate.dense", "output.dense", "output.LayerNorm"):
            m = w[p + part + ".weight"]
            half(m.T if m.ndim == 2 else m); half(w[p + part + ".bias"])   # matrices as input x output
    pad()
    (root / "models").mkdir(exist_ok=True); (root / "models" / f"{name}.rvm").write_bytes(out)
    lines = []
    with torch.no_grad():
        for t in TEXTS:
            x = tok(t, return_tensors="pt"); h = model(**x).last_hidden_state[0].mean(0); h = h / h.norm()
            lines += [t.replace("\t", "\\t"), " ".join(map(str, x["input_ids"][0].tolist()[1:-1])), " ".join(f"{v:.7f}" for v in h.tolist())]
    (root / "tests/golden" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(name, f"{len(out)/1e6:.1f} MB", f"{sum(p.numel() for n, p in model.named_parameters() if 'pooler' not in n)/1e6:.2f}M numbers in the model")

main(sys.argv[1])
