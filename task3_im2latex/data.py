# Đọc dữ liệu và chuyển ảnh/công thức thành mảng dùng khi train, evaluate.
from pathlib import Path

import numpy as np

LOCAL_DATA = Path(__file__).resolve().parent.parent / "data" / "im2latex-100k"
IMG_H, IMG_W = 64, 320
MAX_TOKENS = 150
SEQ_LEN = MAX_TOKENS + 2
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]
PAD, START, END, UNK = range(4)


def load_data():
    from datasets import load_dataset, load_from_disk

    # Trên máy: đọc data/ đã tải sẵn (get_latex_dataset.py). Trên Kaggle: tải từ Hugging Face (cần bật Internet).
    if LOCAL_DATA.exists():
        return load_from_disk(str(LOCAL_DATA))
    return load_dataset("yuntian-deng/im2latex-100k")


def to_gray_array(data):
    # Ảnh RGB 320x64 -> mảng ảnh xám uint8 (N, 64, 320, 1). Việc chia 255 nằm trong mô hình.
    X = np.empty((len(data), IMG_H, IMG_W, 1), dtype="uint8")
    for start in range(0, len(data), 1000):
        images = data[start:start + 1000]["image"]
        X[start:start + len(images), :, :, 0] = np.stack([np.asarray(im.convert("L")) for im in images])
    return X


def encode(formula, token_to_id):
    ids = [START] + [token_to_id.get(t, UNK) for t in formula.split()] + [END]
    return ids + [PAD] * (SEQ_LEN - len(ids))
