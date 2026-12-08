from collections import Counter
from pathlib import Path
import numpy as np
from datasets import load_from_disk

DATA = Path(__file__).resolve().parent.parent / "data" / "im2latex-100k"  # thu muc du lieu da tai
SEQ_LEN = 152  # 150 token (cong thuc dai nhat cua train) + <start> + <end>
PAD, START, END, UNK = range(4)  # id cua 4 token dac biet

def load_data():  # doc dataset gom train, val, test
    return load_from_disk(str(DATA))

def build_vocab(formulas):  # tu dien: 4 token dac biet + token cua train, xep theo tan suat giam dan
    counts = Counter(t for f in formulas for t in f.split())
    return ["<pad>", "<start>", "<end>", "<unk>"] + sorted(counts, key=lambda t: (-counts[t], t))

def to_images(split):  # anh RGB -> mang anh xam uint8 (N, 64, 320, 1)
    return np.stack([np.asarray(row["image"].convert("L")) for row in split])[..., None]

def to_ids(formulas, vocab):  # cong thuc -> day 152 so: <start> + id token + <end> + <pad>
    index = {t: i for i, t in enumerate(vocab)}
    rows = [[START] + [index.get(t, UNK) for t in f.split()] + [END] for f in formulas]
    return np.array([r + [PAD] * (SEQ_LEN - len(r)) for r in rows], dtype="int32")