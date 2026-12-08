from collections import Counter
from pathlib import Path
import numpy as np
from datasets import load_from_disk

DATA = Path(__file__).resolve().parent.parent / "data" / "im2latex-100k"
SEQ_LEN = 152
PAD, START, END, UNK = range(4)

def load_data():
    return load_from_disk(str(DATA))

def build_vocab(formulas):
    counts = Counter(t for f in formulas for t in f.split())
    return ["<pad>", "<start>", "<end>", "<unk>"] + sorted(counts, key=lambda t: (-counts[t], t))

def to_images(split):
    return np.stack([np.asarray(row["image"].convert("L")) for row in split])[..., None]

def to_ids(formulas, vocab):
    index = {t: i for i, t in enumerate(vocab)}
    rows = [[START] + [index.get(t, UNK) for t in f.split()] + [END] for f in formulas]
    return np.array([r + [PAD] * (SEQ_LEN - len(r)) for r in rows], dtype="int32")