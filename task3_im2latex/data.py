from pathlib import Path
import numpy as np
from datasets import load_from_disk

LOCAL_DATA = Path(__file__).resolve().parent.parent / "data" / "im2latex-100k"

IMG_H, IMG_W = 64, 320
SEQ_LEN = 152
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]
PAD, START, END, UNK = range(4)

def load_data():
    return load_from_disk(str(LOCAL_DATA))

def to_gray_array(data):
    X = np.empty((len(data), IMG_H, IMG_W, 1), dtype="uint8")
    for start in range(0, len(data), 1000):
        images = data[start:start + 1000]["image"]
        X[start:start + len(images), :, :, 0] = np.stack([np.asarray(im.convert("L")) for im in images])
    return X

def encode(formula, token_to_id):
    ids = [START] + [token_to_id.get(t, UNK) for t in formula.split()] + [END]
    return ids + [PAD] * (SEQ_LEN - len(ids))